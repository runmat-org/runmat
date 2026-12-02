//! exportONNXNetwork for networks that start with an imageInputLayer: series
//! and DAG networks of 2-D convolution, ReLU, max and average pooling,
//! depth concatenation, dropout and softmax, written as NCHW ONNX.
//!
//! Each node's output tensor carries its layer's name, so the graph input is
//! the input layer's name and the graph output is the name of the layer that
//! feeds the output layer (squeezenet: `data` and `prob`). A `zerocenter`
//! input becomes a `Sub` of the Mean right after the graph input
//! (`data_Sub`), which importONNXNetwork reads back as an Elementwise Affine
//! layer. A softmax of 1-by-1-by-C data that ends the network is written as
//! `Flatten` (`prob_flatten`) then `Softmax`, so the graph output is N-by-C;
//! importONNXNetwork reads the Flatten back as a flatten layer. The R2026a
//! round trip of squeezenet (68 layers) therefore imports 70 layers and 77
//! connections.

use runmat_builtins::DeepLearningLayerKind as K;

use super::graph::merge_export_dtype;
use super::*;
use crate::builtins::deep_learning::model::execution::host::{conv, pooling};

type Spatial = [usize; 2];

/// Layer names, each layer's data sources in input-port order, and a
/// topological order.
type Order = (Vec<String>, Vec<Vec<usize>>, Vec<usize>);

fn error(message: impl std::fmt::Display) -> crate::RuntimeError {
    deep_learning_error(EXPORT_ONNX, format!("exportONNXNetwork: {message}"))
}

fn unsupported(message: impl std::fmt::Display) -> crate::RuntimeError {
    unsupported_error(EXPORT_ONNX, format!("exportONNXNetwork: {message}"))
}

pub(super) fn starts_with_image_input(layers: &[Value]) -> bool {
    matches!(layers.first(), Some(Value::Object(first)) if first.class_name().is(K::ImageInput.class()))
}

fn kind(layer: &ObjectInstance) -> BuiltinResult<K> {
    K::from_identity(layer.class_name()).ok_or_else(|| {
        unsupported(format!(
            "layer type '{}' cannot be exported to ONNX",
            layer.class_name()
        ))
    })
}

/// Layers whose learnables the exporter reads; admission gathers them first.
pub(super) fn learnable_properties(layer: &ObjectInstance) -> &'static [&'static str] {
    match K::from_identity(layer.class_name()) {
        Some(K::Convolution2D) => &["Weights", "Bias"],
        Some(K::ImageInput) => &["Mean"],
        _ => &[],
    }
}

/// Structural admission before any learnable is gathered.
pub(super) fn preflight(network: &ObjectInstance, layers: &[Value]) -> BuiltinResult<()> {
    order(network, layers)?;
    for layer in layers {
        let Value::Object(layer) = layer else {
            return Err(error("network layers must be layer objects"));
        };
        match kind(layer)? {
            K::ImageInput
            | K::Convolution2D
            | K::Relu
            | K::MaxPooling2D
            | K::AveragePooling2D
            | K::DepthConcatenation
            | K::Dropout
            | K::Softmax
            | K::ClassificationOutput
            | K::RegressionOutput => {}
            _ => {
                return Err(unsupported(format!(
                    "layer type '{}' cannot be exported to ONNX",
                    layer.class_name()
                )))
            }
        }
    }
    Ok(())
}

/// Each layer's data sources in input-port order, and a topological order
/// that keeps the stored layer order where the graph allows it.
fn order(network: &ObjectInstance, layers: &[Value]) -> BuiltinResult<Order> {
    let names = super::layer_names(layers, EXPORT_ONNX)?;
    let (sources, destinations) =
        model::topology::connection_endpoints(network, layers, EXPORT_ONNX)?;
    let index = |endpoint: &str| {
        let layer = endpoint
            .split_once('/')
            .map_or(endpoint, |(layer, _)| layer);
        names
            .iter()
            .position(|name| name == layer)
            .ok_or_else(|| error(format!("connection endpoint '{endpoint}' names no layer")))
    };
    let mut inputs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); layers.len()];
    for (source, destination) in sources.iter().zip(&destinations) {
        let port = match destination.split_once('/') {
            None => 1,
            Some((_, port)) => port
                .strip_prefix("in")
                .and_then(|n| n.parse::<usize>().ok())
                .ok_or_else(|| unsupported(format!("input port '{destination}'")))?,
        };
        inputs[index(destination)?].push((port, index(source)?));
    }
    let inputs = inputs
        .into_iter()
        .map(|mut ports| {
            ports.sort_unstable();
            ports
                .into_iter()
                .map(|(_, source)| source)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut done = vec![false; layers.len()];
    let mut sorted = Vec::with_capacity(layers.len());
    while sorted.len() < layers.len() {
        let next = (0..layers.len())
            .find(|&i| !done[i] && inputs[i].iter().all(|&s| done[s]))
            .ok_or_else(|| error("the layer graph contains a cycle"))?;
        done[next] = true;
        sorted.push(next);
    }
    Ok((names, inputs, sorted))
}

fn storage(tensor: Tensor) -> BuiltinResult<NumericStorage> {
    tensor.into_numeric_storage().map_err(error)
}

/// Column-major MATLAB data gathered into row-major order of `dims`
/// (outermost first): `source(position)` maps a row-major position to the
/// column-major source index.
fn gather(
    tensor: Tensor,
    count: usize,
    source: impl Fn(usize) -> usize,
) -> BuiltinResult<NumericStorage> {
    let indices = (0..count).map(source).collect::<Vec<_>>();
    storage(tensor)?.reorder(&indices).map_err(error)
}

fn pair(name: &'static str, [a, b]: Spatial) -> Attribute {
    Attribute::Ints {
        name,
        values: vec![a as i64, b as i64],
    }
}

/// ONNX pads are [top, left, bottom, right]; RunMat keeps [top, bottom, left, right].
fn pads([top, bottom, left, right]: [usize; 4]) -> Attribute {
    Attribute::Ints {
        name: "pads",
        values: [top, left, bottom, right].map(|p| p as i64).to_vec(),
    }
}

pub(super) fn build(
    network: &ObjectInstance,
    layers: &[Value],
    options: &ExportOptions,
) -> BuiltinResult<ExportGraph> {
    let (names, inputs, sorted) = order(network, layers)?;
    let mut nodes = Vec::new();
    let mut initializers = Vec::new();
    let mut dtype = None;
    // The tensor each layer produces, and its [height width channels].
    let mut produced: Vec<Option<(String, [usize; 3])>> = vec![None; layers.len()];
    let mut graph_input = None;
    let mut graph_output = None;
    // Whether the graph output is a flattened N-by-C tensor.
    let mut flat_output = false;
    let feeds_only_outputs = |index: usize| {
        inputs
            .iter()
            .enumerate()
            .filter(|(_, sources)| sources.contains(&index))
            .all(|(consumer, _)| {
                matches!(&layers[consumer], Value::Object(layer)
                    if kind(layer).is_ok_and(|kind| kind.is_output()))
            })
    };
    for &index in &sorted {
        let Value::Object(layer) = &layers[index] else {
            return Err(error("network layers must be layer objects"));
        };
        let name = names[index].clone();
        let sources = inputs[index]
            .iter()
            .map(|&source| {
                produced[source]
                    .clone()
                    .ok_or_else(|| error(format!("layer '{name}' reads an output layer")))
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        let kind = kind(layer)?;
        if kind == K::ImageInput {
            if !sources.is_empty() || graph_input.is_some() {
                return Err(unsupported("the network must have one image input layer"));
            }
            let size = super::super::numeric_vector(
                layer
                    .property("InputSize")
                    .ok_or_else(|| error("image input has no InputSize"))?,
                EXPORT_ONNX,
                "InputSize",
            )?;
            let [h, w, c] = match size.as_slice() {
                [h, w] => [*h, *w, 1],
                [h, w, c] => [*h, *w, *c],
                _ => return Err(unsupported("image input must be 2-D")),
            };
            let tensor = options.input_name.clone().unwrap_or_else(|| name.clone());
            graph_input = Some((tensor.clone(), [h, w, c]));
            let normalization = match layer.property("Normalization") {
                Some(value) => scalar_text(value, EXPORT_ONNX)?,
                None => "none".into(),
            };
            let out = if normalization.eq_ignore_ascii_case("zerocenter") {
                let mean = model::tensor_property(layer, "Mean", EXPORT_ONNX)?;
                dtype = Some(merge_export_dtype(dtype, mean.numeric_dtype()));
                let full = mean.len() == h * w * c;
                if !full && mean.len() != c {
                    return Err(error("zerocenter Mean must be H-by-W-by-C or 1-by-1-by-C"));
                }
                let (dims, data) = if full {
                    // Row-major [1 C H W] from column-major H-by-W-by-C.
                    let data = gather(mean, h * w * c, |i| {
                        let (x, y, ch) = (i % w, (i / w) % h, i / (w * h));
                        y + h * (x + w * ch)
                    })?;
                    (vec![1, c as i64, h as i64, w as i64], data)
                } else {
                    (vec![1, c as i64, 1, 1], storage(mean)?)
                };
                let mean_name = format!("{name}_Mean");
                initializers.push(Initializer {
                    name: mean_name.clone(),
                    dims,
                    data,
                });
                let out = format!("{name}_Sub");
                nodes.push(Node {
                    name: out.clone(),
                    op_type: "Sub".into(),
                    inputs: vec![tensor, mean_name],
                    outputs: vec![out.clone()],
                    attributes: vec![],
                });
                out
            } else if normalization.eq_ignore_ascii_case("none") {
                tensor
            } else {
                return Err(unsupported(format!(
                    "image input Normalization '{normalization}' has no ONNX lowering; use 'zerocenter' or 'none'"
                )));
            };
            produced[index] = Some((out, [h, w, c]));
            continue;
        }
        if kind.is_output() {
            let [(tensor, geometry)] = sources.as_slice() else {
                return Err(error("an output layer takes one input"));
            };
            if graph_output.is_some() {
                return Err(unsupported("the network must have one output layer"));
            }
            graph_output = Some((tensor.clone(), *geometry));
            continue;
        }
        let Some(((first, [h, w, c]), rest)) = sources.split_first() else {
            return Err(error(format!("layer '{name}' has no input")));
        };
        if kind != K::DepthConcatenation && !rest.is_empty() {
            return Err(error(format!("layer '{name}' takes one input")));
        }
        let (h, w, c) = (*h, *w, *c);
        let mut node = |op: &str, inputs: Vec<String>, attributes: Vec<Attribute>| {
            nodes.push(Node {
                name: name.clone(),
                op_type: op.into(),
                inputs,
                outputs: vec![name.clone()],
                attributes,
            });
        };
        let geometry = match kind {
            K::Convolution2D => {
                let spec = conv::spatial::Spec::from_layer(layer, EXPORT_ONNX)?
                    .resolve([h, w])
                    .map_err(error)?;
                let weights = model::tensor_property(layer, "Weights", EXPORT_ONNX)?;
                let [kh, kw] = spec.kernel;
                let filters = spec.filters;
                if weights.len() != kh * kw * c * filters {
                    return Err(error(format!(
                        "convolution '{name}' Weights must be {kh}-by-{kw}-by-{c}-by-{filters}"
                    )));
                }
                dtype = Some(merge_export_dtype(dtype, weights.numeric_dtype()));
                // Row-major OIHW from column-major H-by-W-by-C-by-F.
                let data = gather(weights, kh * kw * c * filters, |i| {
                    let x = i % kw;
                    let y = (i / kw) % kh;
                    let ch = (i / (kw * kh)) % c;
                    let f = i / (kw * kh * c);
                    y + kh * (x + kw * (ch + c * f))
                })?;
                let weight_name = format!("{name}_W");
                initializers.push(Initializer {
                    name: weight_name.clone(),
                    dims: [filters, c, kh, kw].map(|n| n as i64).to_vec(),
                    data,
                });
                let mut operands = vec![first.clone(), weight_name];
                if spec.has_bias {
                    let bias = model::tensor_property(layer, "Bias", EXPORT_ONNX)?;
                    if bias.len() != filters {
                        return Err(error(format!(
                            "convolution '{name}' Bias must have {filters} elements"
                        )));
                    }
                    dtype = Some(merge_export_dtype(dtype, bias.numeric_dtype()));
                    let bias_name = format!("{name}_B");
                    initializers.push(Initializer {
                        name: bias_name.clone(),
                        dims: vec![filters as i64],
                        data: storage(bias)?,
                    });
                    operands.push(bias_name);
                }
                let [oh, ow] = spec.output_spatial([h, w]).map_err(error)?;
                node(
                    "Conv",
                    operands,
                    vec![
                        pair("kernel_shape", spec.kernel),
                        pair("strides", spec.stride),
                        pair("dilations", spec.dilation),
                        pads(spec.pad),
                        Attribute::Int {
                            name: "group",
                            value: 1,
                        },
                    ],
                );
                [oh, ow, filters]
            }
            K::MaxPooling2D | K::AveragePooling2D => {
                use pooling::spatial::{Reduction, WindowPolicy};
                let average = kind == K::AveragePooling2D;
                let reduction = if average {
                    Reduction::Average
                } else {
                    Reduction::Maximum
                };
                let spec = pooling::spatial::Spec::from_layer(layer, reduction, EXPORT_ONNX)?
                    .resolve([h, w])
                    .map_err(error)?;
                let [oh, ow] = spec.output_spatial([h, w]).map_err(error)?;
                if average && spec.kernel == [h, w] && spec.pad == [0; 4] {
                    node("GlobalAveragePool", vec![first.clone()], vec![]);
                } else {
                    let mut attributes = vec![
                        pair("kernel_shape", spec.kernel),
                        pair("strides", spec.stride),
                        pads(spec.pad),
                    ];
                    match spec.policy {
                        WindowPolicy::Full | WindowPolicy::FullExcludePadding => {}
                        // Caffe-rounded windows: ONNX ceil_mode drops a last
                        // window that starts in the end padding, as Caffe does.
                        WindowPolicy::CeilClipped if !average || spec.pad == [0; 4] => attributes
                            .push(Attribute::Int {
                                name: "ceil_mode",
                                value: 1,
                            }),
                        WindowPolicy::CeilClipped => {
                            return Err(unsupported(format!(
                            "padded Caffe-rounded average pooling '{name}' has no ONNX equivalent"
                        )))
                        }
                    }
                    if average {
                        attributes.push(Attribute::Int {
                            name: "count_include_pad",
                            value: i64::from(spec.policy == WindowPolicy::Full),
                        });
                    }
                    node(
                        if average { "AveragePool" } else { "MaxPool" },
                        vec![first.clone()],
                        attributes,
                    );
                }
                [oh, ow, c]
            }
            K::Relu => {
                node("Relu", vec![first.clone()], vec![]);
                [h, w, c]
            }
            K::Softmax if [h, w] == [1, 1] && feeds_only_outputs(index) => {
                let flat = format!("{name}_flatten");
                nodes.push(Node {
                    name: flat.clone(),
                    op_type: "Flatten".into(),
                    inputs: vec![first.clone()],
                    outputs: vec![flat.clone()],
                    attributes: vec![Attribute::Int {
                        name: "axis",
                        value: 1,
                    }],
                });
                nodes.push(Node {
                    name: name.clone(),
                    op_type: "Softmax".into(),
                    inputs: vec![flat],
                    outputs: vec![name.clone()],
                    attributes: vec![Attribute::Int {
                        name: "axis",
                        value: 1,
                    }],
                });
                flat_output = true;
                [h, w, c]
            }
            K::Softmax => {
                node(
                    "Softmax",
                    vec![first.clone()],
                    vec![Attribute::Int {
                        name: "axis",
                        value: 1,
                    }],
                );
                [h, w, c]
            }
            K::Dropout => {
                let ratio = layer
                    .property("Probability")
                    .map(|value| numeric_scalar(value, EXPORT_ONNX, "Probability"))
                    .transpose()?
                    .unwrap_or(0.5);
                let ratio_name = format!("{name}_ratio");
                initializers.push(Initializer {
                    name: ratio_name.clone(),
                    dims: vec![],
                    data: NumericStorage::F64(vec![ratio]),
                });
                node("Dropout", vec![first.clone(), ratio_name], vec![]);
                [h, w, c]
            }
            K::DepthConcatenation => {
                let mut channels = c;
                for (_, [oh, ow, oc]) in rest {
                    if [*oh, *ow] != [h, w] {
                        return Err(error(format!(
                            "depth concatenation '{name}' inputs must have the same height and width"
                        )));
                    }
                    channels += oc;
                }
                node(
                    "Concat",
                    sources.iter().map(|(tensor, _)| tensor.clone()).collect(),
                    vec![Attribute::Int {
                        name: "axis",
                        value: 1,
                    }],
                );
                [h, w, channels]
            }
            _ => {
                return Err(unsupported(format!(
                    "layer type '{}' cannot be exported to ONNX",
                    layer.class_name()
                )))
            }
        };
        produced[index] = Some((name.clone(), geometry));
    }
    let (input_name, [h, w, c]) =
        graph_input.ok_or_else(|| error("network must start with an image input layer"))?;
    let (mut output_tensor, [oh, ow, oc]) = match graph_output {
        Some(output) => output,
        None => {
            let last = *sorted.last().expect("nonempty layers");
            produced[last]
                .clone()
                .ok_or_else(|| error("the network produces no data"))?
        }
    };
    if let Some(requested) = &options.output_name {
        if *requested != output_tensor {
            nodes.push(Node {
                name: requested.clone(),
                op_type: "Identity".into(),
                inputs: vec![output_tensor],
                outputs: vec![requested.clone()],
                attributes: vec![],
            });
            output_tensor = requested.clone();
        }
    }
    let nchw = |[h, w, c]: [usize; 3]| vec![c as i64, h as i64, w as i64];
    Ok(ExportGraph {
        nodes,
        initializers,
        input: ValueInfo {
            name: input_name,
            batch_size: options.batch_size,
            dims: nchw([h, w, c]),
        },
        output: ValueInfo {
            name: output_tensor,
            batch_size: options.batch_size,
            dims: if flat_output {
                vec![oc as i64]
            } else {
                nchw([oh, ow, oc])
            },
        },
        dtype: dtype.unwrap_or(NumericDType::F32),
    })
}
