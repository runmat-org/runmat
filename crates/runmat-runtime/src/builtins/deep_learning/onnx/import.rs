//! Validate and translate a bounded ONNX graph into ordinary RunMat layers.

use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, Read},
    path::Path,
};

use runmat_builtins::{DeepLearningLayerKind as K, DeepLearningLayerOption as O};
use runmat_filesystem as fs;
use runmat_value::{NumericStorage, Tensor, Value};

use super::{read, scalar_text, BuiltinResult, ONNX_DOUBLE, ONNX_FLOAT};
use crate::{
    builtins::deep_learning::{deep_learning_error, graph, layer_object, model, unsupported_error},
    call::FunctionArgumentView,
    context::RuntimeContext,
    execution::RootedValue,
};

#[derive(Clone, Copy)]
pub(super) enum ResultKind {
    Layers,
    Network,
}

impl ResultKind {
    fn name(self) -> &'static str {
        match self {
            Self::Layers => "importONNXLayers",
            Self::Network => "importONNXNetwork",
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq)]
enum Target {
    #[default]
    Dag,
    Dl,
}

#[derive(Clone, Copy, PartialEq)]
enum OutputLayer {
    Classification,
    Regression,
    PixelClassification,
}

#[derive(Default)]
struct Options {
    target: Target,
    output: Option<OutputLayer>,
}

fn fail(function: &'static str, message: impl std::fmt::Display) -> crate::RuntimeError {
    deep_learning_error(function, format!("{function}: {message}"))
}

fn unsupported(function: &'static str, message: impl std::fmt::Display) -> crate::RuntimeError {
    unsupported_error(function, format!("{function}: {message}"))
}

fn decode_error(function: &'static str, error: read::ReadError) -> crate::RuntimeError {
    match error {
        read::ReadError::Invalid(message) => fail(function, message),
        read::ReadError::Unsupported(message) => unsupported(function, message),
    }
}

fn parse_options(
    mut args: FunctionArgumentView<'_>,
    function: &'static str,
) -> BuiltinResult<Options> {
    if !args.len().is_multiple_of(2) {
        return Err(fail(function, "name-value options must be paired"));
    }
    let mut options = Options::default();
    while let Some((key, tail)) = args.split_first() {
        let (value, tail) = tail.split_first().expect("paired options");
        args = tail;
        let key = scalar_text(key, function)?;
        match key.to_ascii_lowercase().as_str() {
            "targetnetwork" => {
                options.target = match scalar_text(value, function)?.to_ascii_lowercase().as_str() {
                    "dagnetwork" => Target::Dag,
                    "dlnetwork" => Target::Dl,
                    _ => {
                        return Err(fail(
                            function,
                            "TargetNetwork must be dagnetwork or dlnetwork",
                        ))
                    }
                };
            }
            "outputlayertype" => {
                options.output = Some(
                    match scalar_text(value, function)?.to_ascii_lowercase().as_str() {
                        "classification" => OutputLayer::Classification,
                        "regression" => OutputLayer::Regression,
                        "pixelclassification" => OutputLayer::PixelClassification,
                        _ => return Err(fail(function, "unknown OutputLayerType")),
                    },
                );
            }
            "inputdataformats" | "outputdataformats" => {
                let value = match value {
                    Value::Cell(cell) if cell.data().len() == 1 => &cell.data()[0],
                    value => value,
                };
                let format = match value {
                    Value::Tensor(tensor) if tensor.is_empty() => String::new(),
                    Value::CharArray(chars) if chars.shape().contains(&0) => String::new(),
                    value => scalar_text(value, function)?,
                };
                if !matches!(format.as_str(), "" | "BC") {
                    return Err(unsupported(
                        function,
                        format!("{key} supports a single BC format"),
                    ));
                }
            }
            "generatecustomlayers" => {
                super::logical_scalar(value, function, "GenerateCustomLayers")?;
            }
            "namespace" => {
                let name = scalar_text(value, function)?;
                if name.is_empty() {
                    return Err(fail(function, "Namespace must be nonempty"));
                }
                // All admitted operators map to existing layers; there are no
                // custom-operator files to publish in this namespace.
            }
            "foldconstants" => {
                if !matches!(
                    scalar_text(value, function)?.to_ascii_lowercase().as_str(),
                    "deep" | "shallow" | "none"
                ) {
                    return Err(fail(
                        function,
                        "FoldConstants must be deep, shallow, or none",
                    ));
                }
            }
            _ => return Err(unsupported(function, format!("unsupported option '{key}'"))),
        }
    }
    Ok(options)
}

pub(super) async fn from_file(
    runtime: Option<&RuntimeContext>,
    requested_outputs: Option<usize>,
    args: FunctionArgumentView<'_>,
    kind: ResultKind,
) -> BuiltinResult<RootedValue> {
    let function = kind.name();
    if requested_outputs.is_some_and(|count| count > 1) {
        return Err(fail(function, "at most one output is supported"));
    }
    let (file, rest) = args
        .split_first()
        .ok_or_else(|| fail(function, "an ONNX model file is required"))?;
    let file = scalar_text(file, function)?;
    if file.is_empty() || file.as_bytes().contains(&0) {
        return Err(fail(function, "invalid model filename"));
    }
    let options = parse_options(rest, function)?;
    if options.target == Target::Dag && options.output == Some(OutputLayer::PixelClassification) {
        return Err(unsupported(
            function,
            "pixel-classification networks are not supported",
        ));
    }
    cancellation(runtime, function)?;
    let bytes = read_file(Path::new(&file)).await.map_err(|error| {
        crate::build_runtime_error(format!(
            "{function}: failed to read model '{file}': {error}"
        ))
        .with_builtin(function)
        .with_identifier("RunMat:deepLearning:InvalidInput")
        .with_source(error)
        .build()
    })?;
    cancellation(runtime, function)?;
    let graph = read::model(&bytes).map_err(|error| decode_error(function, error))?;
    let plan = admit_graph(&graph, &options, function)?;
    cancellation(runtime, function)?;
    let result = publish(plan, kind, options.target, runtime, function)?;
    cancellation(runtime, function)?;
    Ok(result)
}

fn cancellation(runtime: Option<&RuntimeContext>, function: &'static str) -> BuiltinResult<()> {
    if let Some(runtime) = runtime.filter(|runtime| runtime.is_cancelled()) {
        return Err(
            crate::build_runtime_error(format!("{function}: import was cancelled"))
                .with_builtin(function)
                .with_identifier(format!("{}:Cancelled", runtime.error_namespace()))
                .build(),
        );
    }
    Ok(())
}

async fn read_file(path: &Path) -> io::Result<Vec<u8>> {
    let (provider, path) = fs::capture_provider_path(path)?;
    let lease = fs::capture_resource_lease(provider.clone());
    let check = || {
        if lease.as_ref().is_some_and(|lease| !lease.is_valid()) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "ONNX filesystem authority was revoked",
            ));
        }
        Ok(())
    };
    let validate = |meta: fs::FsMetadata| {
        if !meta.is_file() || meta.is_empty() || meta.len() > read::MODEL_BYTES as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ONNX input must be a nonempty ordinary file of at most 64 MiB",
            ));
        }
        Ok(meta.len())
    };
    check()?;
    let size = validate(provider.metadata(&path).await?)?;
    check()?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size as usize)
        .map_err(io::Error::other)?;
    if let Some(source) = provider.open_bounded_input(&path).await? {
        check()?;
        let lease = lease.as_ref().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                "bounded ONNX input has no captured filesystem authority",
            )
        })?;
        if source.resource_revision() != lease.contract().revision || source.opened_extent() != size
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ONNX input changed before opening",
            ));
        }
        source.take(size + 1).read_to_end(&mut bytes)?;
    } else {
        let file = fs::File::open_async_on(provider.as_ref(), &path).await?;
        check()?;
        if validate(file.metadata_async().await?)? != size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ONNX input changed before opening",
            ));
        }
        file.take(size + 1).read_to_end(&mut bytes)?;
    }
    check()?;
    if bytes.len() as u64 != size {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "ONNX input changed during read",
        ));
    }
    Ok(bytes)
}

enum Layer {
    Input(usize),
    Dense {
        weights: Tensor,
        bias: Tensor,
    },
    Normalization {
        scale: Tensor,
        offset: Tensor,
        epsilon: f64,
    },
    Relu,
    Elu(f64),
    Softmax,
    Output(OutputLayer),
}

struct NamedLayer {
    name: String,
    layer: Layer,
}

fn normalize_name(base: &str, fallback: &str, used: &mut BTreeSet<String>) -> String {
    let base = base.trim();
    let base = if base.is_empty() { fallback } else { base };
    let base = base.replace('/', "_");
    if used.insert(base.clone()) {
        return base;
    }
    for suffix in 2.. {
        let next = format!("{base}_{suffix}");
        if used.insert(next.clone()) {
            return next;
        }
    }
    unreachable!("layer count is bounded")
}

fn admit_graph(
    graph: &read::Graph<'_>,
    options: &Options,
    function: &'static str,
) -> BuiltinResult<Vec<NamedLayer>> {
    let mut graph_names = BTreeSet::new();
    let mut inputs = Vec::new();
    for input in &graph.inputs {
        if !graph_names.insert(input.name) {
            return Err(fail(function, "duplicate ONNX graph input"));
        }
        if let Some(initializer) = graph.initializers.get(input.name) {
            if !matches_storage(input.dtype, &initializer.data)
                || input.dims.len() != initializer.dims.len()
                || input
                    .dims
                    .iter()
                    .zip(&initializer.dims)
                    .any(|(expected, actual)| expected.is_some_and(|size| size != *actual))
            {
                return Err(fail(
                    function,
                    "ONNX initializer disagrees with its graph input type",
                ));
            }
        } else {
            inputs.push(input);
        }
    }
    let ([input], [output]) = (inputs.as_slice(), graph.outputs.as_slice()) else {
        return Err(unsupported(
            function,
            "the ONNX model must have one data input and one output",
        ));
    };
    let ([input_batch, Some(width)], [output_batch, output_width]) =
        (input.dims.as_slice(), output.dims.as_slice())
    else {
        return Err(unsupported(
            function,
            "expected rank-2 BC input and output with a known feature width",
        ));
    };
    let mut width = *width;
    if width == 0
        || width > 1_000_000
        || input_batch == &Some(0)
        || output_batch == &Some(0)
        || (input_batch.is_some() && output_batch.is_some() && input_batch != output_batch)
        || input.dtype != output.dtype
        || !matches!(input.dtype, 1 | 11)
    {
        return Err(fail(
            function,
            "incompatible ONNX feature tensor dimensions or element classes",
        ));
    }
    let mut used = BTreeSet::new();
    let mut layers = vec![NamedLayer {
        name: normalize_name(input.name, "input", &mut used),
        layer: Layer::Input(width),
    }];
    let mut data = input.name;
    let mut produced = BTreeSet::from([data]);
    let mut remaining_bytes = read::MODEL_BYTES;
    let mut follows_matmul = false;
    let mut tensors = Tensors {
        inline: &graph.initializers,
        constants: BTreeMap::new(),
    };
    for node in &graph.nodes {
        let [result] = node.outputs.as_slice() else {
            return Err(unsupported(
                function,
                format!("{} must have one nonempty output", node.op),
            ));
        };
        if result.is_empty() || !produced.insert(*result) || graph.initializers.contains_key(result)
        {
            return Err(fail(
                function,
                "ONNX graph must assign each tensor name exactly once",
            ));
        }
        if node.op == "Constant" {
            let Some(read::Attribute::Tensor(payload)) = node.attributes.get("value") else {
                return Err(unsupported(
                    function,
                    "Constant requires an inline FLOAT or DOUBLE tensor value",
                ));
            };
            if !node.inputs.is_empty() || node.attributes.len() != 1 {
                return Err(fail(
                    function,
                    "Constant requires no inputs and exactly one value attribute",
                ));
            }
            let tensor =
                read::constant_tensor(payload).map_err(|error| decode_error(function, error))?;
            tensors.constants.insert(*result, tensor);
            continue;
        }
        if node.op == "Add" {
            if !follows_matmul || graph.opset < 7 || !node.attributes.is_empty() {
                return Err(unsupported(
                    function,
                    "only a constant channel bias directly after MatMul is supported for Add",
                ));
            }
            let constant_name = match node.inputs.as_slice() {
                [left, right] if *left == data => *right,
                [left, right] if *right == data => *left,
                _ => {
                    return Err(unsupported(
                        function,
                        "Add must combine the MatMul output and an inline bias",
                    ))
                }
            };
            let constant = initializer(&tensors, node.op, constant_name, input.dtype, function)?;
            charge(&mut remaining_bytes, Some(width), input.dtype, function)?;
            let Some(Layer::Dense { bias, .. }) = layers.last_mut().map(|layer| &mut layer.layer)
            else {
                unreachable!("MatMul becomes a dense layer");
            };
            *bias = feature_vector(constant, width, function)?;
            follows_matmul = false;
            data = result;
            continue;
        }
        if node.inputs.first() != Some(&data) {
            return Err(unsupported(
                function,
                format!("{} does not consume the previous data tensor", node.op),
            ));
        }
        data = result;
        follows_matmul = node.op == "MatMul";
        let layer = match node.op {
            "Gemm" | "MatMul" => {
                let (weights, bias) = dense(
                    node,
                    &tensors,
                    width,
                    input.dtype,
                    &mut remaining_bytes,
                    function,
                )?;
                width = weights.shape()[0];
                Layer::Dense { weights, bias }
            }
            "LayerNormalization" => normalization(
                node,
                graph.opset,
                &tensors,
                width,
                input.dtype,
                &mut remaining_bytes,
                function,
            )?,
            "Relu" | "Elu" | "Softmax" | "Identity" => {
                if node.inputs.len() != 1 {
                    return Err(fail(
                        function,
                        format!("{} must have one data input", node.op),
                    ));
                }
                let mut attrs = node.attributes.clone();
                let layer = match node.op {
                    "Relu" => Layer::Relu,
                    "Elu" => Layer::Elu(float(&mut attrs, "alpha", 1.0, function)? as f64),
                    "Softmax" => {
                        let axis = integer(
                            &mut attrs,
                            "axis",
                            if graph.opset >= 13 { -1 } else { 1 },
                            function,
                        )?;
                        if !matches!(axis, -1 | 1) {
                            return Err(unsupported(
                                function,
                                "ONNX Softmax must operate along channels",
                            ));
                        }
                        Layer::Softmax
                    }
                    _ => {
                        no_attributes(attrs, node, function)?;
                        continue;
                    }
                };
                no_attributes(attrs, node, function)?;
                layer
            }
            _ => {
                return Err(unsupported(
                    function,
                    format!(
                        "ONNX operator '{}' cannot be converted to a built-in layer",
                        node.op
                    ),
                ))
            }
        };
        let name = normalize_name(node.name, result, &mut used);
        layers.push(NamedLayer { name, layer });
    }
    if data != output.name || output_width.is_some_and(|extent| extent != width) {
        return Err(fail(
            function,
            "ONNX graph output does not match the terminal tensor and feature width",
        ));
    }
    if options.target == Target::Dag {
        let inferred = if matches!(
            layers.last().map(|entry| &entry.layer),
            Some(Layer::Softmax)
        ) {
            OutputLayer::Classification
        } else {
            OutputLayer::Regression
        };
        let kind = options.output.unwrap_or(inferred);
        layers.push(NamedLayer {
            name: normalize_name(output.name, "output", &mut used),
            layer: Layer::Output(kind),
        });
    }
    Ok(layers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::executor::block_on;

    #[test]
    fn imports_matmul_with_broadcast_bias_and_channel_normalization() {
        let node = |name, op, inputs, output, attributes| read::Node {
            name,
            op,
            inputs,
            outputs: vec![output],
            attributes,
        };
        let data = |dims, data| read::Initializer {
            dims,
            data: NumericStorage::F32(data),
        };
        let info = |name| read::ValueInfo {
            name,
            dtype: 1,
            dims: vec![None, Some(2)],
        };
        let bias = [0x0a, 1, 2, 0x10, 1, 0x4a, 8, 0, 0, 128, 63, 0, 0, 0, 0];
        let mut graph = read::Graph {
            opset: 17,
            nodes: vec![
                node(
                    "multiply",
                    "MatMul",
                    vec!["x", "weights"],
                    "product",
                    BTreeMap::new(),
                ),
                node(
                    "constant",
                    "Constant",
                    vec![],
                    "bias",
                    BTreeMap::from([("value", read::Attribute::Tensor(&bias))]),
                ),
                node(
                    "add",
                    "Add",
                    vec!["bias", "product"],
                    "shifted",
                    BTreeMap::new(),
                ),
                node(
                    "normalize",
                    "LayerNormalization",
                    vec!["shifted", "scale"],
                    "y",
                    BTreeMap::from([("epsilon", read::Attribute::Number(1.75))]),
                ),
            ],
            initializers: BTreeMap::from([
                ("weights", data(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0])),
                ("scale", data(vec![1, 2], vec![2.0, 4.0])),
            ]),
            inputs: vec![info("x")],
            outputs: vec![info("y")],
        };
        let options = Options {
            target: Target::Dl,
            output: None,
        };
        let plan = admit_graph(&graph, &options, "test").unwrap();
        assert_eq!(plan.len(), 3, "MatMul and its bias become one dense layer");
        let network = publish(plan, ResultKind::Network, Target::Dl, None, "test").unwrap();
        let Value::Object(net) = network.value() else {
            panic!("a canonical network")
        };
        let result = block_on(model::predict_deep_learning_object(
            net.clone(),
            Value::Tensor(Tensor::from_f32(vec![2.0, 0.0], vec![1, 2]).unwrap()),
            vec![],
        ))
        .unwrap();
        let Value::Tensor(result) = &result[0] else {
            panic!("a numeric prediction")
        };
        assert_eq!(result.as_f32_slice().unwrap(), &[1.5, -3.0]);
        graph.nodes.swap(1, 2);
        let error = admit_graph(&graph, &options, "test")
            .err()
            .expect("forward references must fail");
        assert!(error.message().contains("constant initializer 'bias'"));
    }
}

fn matches_storage(dtype: u64, data: &NumericStorage) -> bool {
    matches!(
        (i32::try_from(dtype), data),
        (Ok(ONNX_FLOAT), NumericStorage::F32(_)) | (Ok(ONNX_DOUBLE), NumericStorage::F64(_))
    )
}

struct Tensors<'model, 'wire> {
    inline: &'model BTreeMap<&'wire str, read::Initializer>,
    constants: BTreeMap<&'wire str, read::Initializer>,
}

fn initializer<'a>(
    tensors: &'a Tensors<'_, '_>,
    operator: &str,
    name: &str,
    dtype: u64,
    function: &'static str,
) -> BuiltinResult<&'a read::Initializer> {
    let value = tensors
        .inline
        .get(name)
        .or_else(|| tensors.constants.get(name))
        .ok_or_else(|| {
            unsupported(
                function,
                format!("{operator} requires a constant initializer '{name}'"),
            )
        })?;
    if !matches_storage(dtype, &value.data) {
        return Err(fail(
            function,
            format!("{operator} initializer element class differs from the data"),
        ));
    }
    Ok(value)
}

fn feature_vector(
    value: &read::Initializer,
    width: usize,
    function: &'static str,
) -> BuiltinResult<Tensor> {
    let scalar = matches!(value.dims.as_slice(), [] | [1] | [1, 1]);
    if !scalar && !matches!(value.dims.as_slice(), [size] | [1, size] if *size == width) {
        return Err(unsupported(
            function,
            "the ONNX initializer must be scalar or one value per output channel",
        ));
    }
    let storage = match (&value.data, scalar) {
        (NumericStorage::F32(values), true) => NumericStorage::F32(vec![values[0]; width]),
        (NumericStorage::F64(values), true) => NumericStorage::F64(vec![values[0]; width]),
        (storage, false) => storage.clone(),
        _ => unreachable!("admitted dtype"),
    };
    Tensor::from_numeric_storage(storage, vec![width, 1]).map_err(|error| fail(function, error))
}

fn charge(
    remaining: &mut usize,
    elements: Option<usize>,
    dtype: u64,
    function: &'static str,
) -> BuiltinResult<()> {
    *remaining = elements
        .and_then(|elements| elements.checked_mul(if dtype == ONNX_FLOAT as u64 { 4 } else { 8 }))
        .and_then(|bytes| remaining.checked_sub(bytes))
        .ok_or_else(|| {
            fail(
                function,
                "materialized ONNX learnables exceed the reader limit",
            )
        })?;
    Ok(())
}

fn normalization(
    node: &read::Node<'_>,
    opset: i64,
    tensors: &Tensors<'_, '_>,
    width: usize,
    dtype: u64,
    remaining: &mut usize,
    function: &'static str,
) -> BuiltinResult<Layer> {
    if opset < 17 || dtype != ONNX_FLOAT as u64 || !matches!(node.inputs.len(), 2 | 3) {
        return Err(unsupported(function, "LayerNormalization requires opset 17 or later and FLOAT data with constant scale and optional bias"));
    }
    let mut attrs = node.attributes.clone();
    let axis = integer(&mut attrs, "axis", -1, function)?;
    let stash = integer(&mut attrs, "stash_type", 1, function)?;
    let epsilon = float(&mut attrs, "epsilon", 1e-5, function)?;
    no_attributes(attrs, node, function)?;
    if !matches!(axis, 1 | -1) || stash != 1 || epsilon <= 0.0 {
        return Err(unsupported(function, "LayerNormalization requires channel normalization, FLOAT statistics, and positive epsilon"));
    }
    charge(remaining, width.checked_mul(2), dtype, function)?;
    let scale = feature_vector(
        initializer(tensors, node.op, node.inputs[1], dtype, function)?,
        width,
        function,
    )?;
    let offset = match node.inputs.get(2).filter(|name| !name.is_empty()) {
        Some(name) => feature_vector(
            initializer(tensors, node.op, name, dtype, function)?,
            width,
            function,
        )?,
        None => {
            crate::builtins::common::tensor::zeros_with_dtype(&[width, 1], scale.numeric_dtype())
                .map_err(|error| fail(function, error))?
        }
    };
    Ok(Layer::Normalization {
        scale,
        offset,
        epsilon: f64::from(epsilon),
    })
}

fn integer(
    attrs: &mut BTreeMap<&str, read::Attribute<'_>>,
    name: &str,
    default: i64,
    function: &'static str,
) -> BuiltinResult<i64> {
    match attrs.remove(name) {
        None => Ok(default),
        Some(read::Attribute::Integer(value)) => Ok(value),
        _ => Err(fail(
            function,
            format!("{name} must be an ONNX integer attribute"),
        )),
    }
}

fn float(
    attrs: &mut BTreeMap<&str, read::Attribute<'_>>,
    name: &str,
    default: f32,
    function: &'static str,
) -> BuiltinResult<f32> {
    match attrs.remove(name) {
        None => Ok(default),
        Some(read::Attribute::Number(value)) if value.is_finite() => Ok(value),
        _ => Err(fail(
            function,
            format!("{name} must be a finite ONNX floating attribute"),
        )),
    }
}

fn no_attributes(
    attrs: BTreeMap<&str, read::Attribute<'_>>,
    node: &read::Node<'_>,
    function: &'static str,
) -> BuiltinResult<()> {
    if let Some(name) = attrs.keys().next() {
        return Err(unsupported(
            function,
            format!("unsupported {} attribute '{name}'", node.op),
        ));
    }
    Ok(())
}

fn dense(
    node: &read::Node<'_>,
    tensors: &Tensors<'_, '_>,
    input: usize,
    dtype: u64,
    remaining_bytes: &mut usize,
    function: &'static str,
) -> BuiltinResult<(Tensor, Tensor)> {
    if !(node.inputs.len() == 2 || node.op == "Gemm" && node.inputs.len() == 3) {
        return Err(fail(function, format!("invalid {} input count", node.op)));
    }
    let mut attrs = node.attributes.clone();
    let transposed = if node.op == "Gemm" {
        if integer(&mut attrs, "transA", 0, function)? != 0
            || float(&mut attrs, "alpha", 1.0, function)? != 1.0
            || float(&mut attrs, "beta", 1.0, function)? != 1.0
        {
            return Err(unsupported(
                function,
                "Gemm requires transA=0 and unit alpha and beta",
            ));
        }
        match integer(&mut attrs, "transB", 0, function)? {
            0 => false,
            1 => true,
            _ => return Err(fail(function, "Gemm transB must be 0 or 1")),
        }
    } else {
        false
    };
    no_attributes(attrs, node, function)?;
    let weights = initializer(tensors, node.op, node.inputs[1], dtype, function)?;
    let [rows, columns] = weights.dims.as_slice() else {
        return Err(fail(function, "ONNX dense weights must be a matrix"));
    };
    let output = if transposed && *columns == input {
        *rows
    } else if !transposed && *rows == input {
        *columns
    } else {
        return Err(fail(
            function,
            "ONNX dense weight geometry does not match the input",
        ));
    };
    if output == 0 || output > 1_000_000 {
        return Err(fail(
            function,
            "ONNX dense output width exceeds the reader limit",
        ));
    }
    charge(
        remaining_bytes,
        output.checked_mul(input + 1),
        dtype,
        function,
    )?;
    let indices = || {
        (0..input).flat_map(|column| {
            (0..output).map(move |row| {
                if transposed {
                    row * input + column
                } else {
                    column * output + row
                }
            })
        })
    };
    let storage = match &weights.data {
        NumericStorage::F32(values) => NumericStorage::F32(indices().map(|i| values[i]).collect()),
        NumericStorage::F64(values) => NumericStorage::F64(indices().map(|i| values[i]).collect()),
        _ => unreachable!("admitted dtype"),
    };
    let weights = Tensor::from_numeric_storage(storage, vec![output, input])
        .map_err(|error| fail(function, error))?;
    let bias = match node.inputs.get(2).filter(|name| !name.is_empty()) {
        Some(name) => feature_vector(
            initializer(tensors, node.op, name, dtype, function)?,
            output,
            function,
        )?,
        None => {
            crate::builtins::common::tensor::zeros_with_dtype(&[output, 1], weights.numeric_dtype())
                .map_err(|error| fail(function, error))?
        }
    };
    Ok((weights, bias))
}

fn publish(
    plan: Vec<NamedLayer>,
    kind: ResultKind,
    target: Target,
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<RootedValue> {
    let layers = plan
        .into_iter()
        .map(|NamedLayer { name, layer }| {
            let (kind, label, properties) = match layer {
                Layer::Input(width) => (
                    K::FeatureInput,
                    "Feature Input",
                    vec![("InputSize", Value::Num(width as f64))],
                ),
                Layer::Dense { weights, bias } => (
                    K::FullyConnected,
                    "Fully Connected",
                    vec![
                        ("OutputSize", Value::Num(weights.shape()[0] as f64)),
                        ("Weights", Value::Tensor(weights)),
                        ("Bias", Value::Tensor(bias)),
                    ],
                ),
                Layer::Normalization {
                    scale,
                    offset,
                    epsilon,
                } => (
                    K::LayerNormalization,
                    "Layer Normalization",
                    vec![
                        ("Scale", Value::Tensor(scale)),
                        ("Offset", Value::Tensor(offset)),
                        ("Epsilon", Value::Num(epsilon)),
                        (
                            "OperationDimension",
                            Value::string(
                                runmat_builtins::DeepLearningNormalizationAxes::ChannelOnly
                                    .canonical_name(),
                            ),
                        ),
                    ],
                ),
                Layer::Relu => (K::Relu, "ReLU", vec![]),
                Layer::Elu(alpha) => (K::Elu, "ELU", vec![("Alpha", Value::Num(alpha))]),
                Layer::Softmax => (K::Softmax, "Softmax", vec![]),
                Layer::Output(OutputLayer::Classification) => (
                    K::ClassificationOutput,
                    "Classification Output",
                    vec![("Classes", Value::string("auto"))],
                ),
                Layer::Output(OutputLayer::Regression) => {
                    (K::RegressionOutput, "Regression Output", vec![])
                }
                Layer::Output(OutputLayer::PixelClassification) => {
                    unreachable!("preflight rejects pixel-classification")
                }
            };
            layer_object(
                kind.class(),
                label,
                properties,
                BTreeMap::from([(O::Name, Value::string(name))]),
                function,
            )
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let connections = model::topology::sequential_connections(&layers, function)?;
    let cells =
        crate::execution::structure::cell::from_values(runtime, &[layers.len(), 1], &layers)?;
    cells.with_owned(|cells| {
        let Value::Cell(layers): Value = cells else {
            unreachable!("layers must be a cell array")
        };
        let value = match kind {
            ResultKind::Layers => graph::layer_graph_from_cell(layers, connections, function)?,
            ResultKind::Network => model::network_object_from_layer_graph(
                match target {
                    Target::Dag => model::DAG_NETWORK_CLASS,
                    Target::Dl => model::DLNETWORK_CLASS,
                },
                layers,
                Some(connections),
                BTreeMap::new(),
                function,
            )?,
        };
        RootedValue::new(value).map_err(|error| error.into_runtime_error())
    })
}
