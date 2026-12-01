//! Validate and translate a bounded ONNX graph into ordinary RunMat layers.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use runmat_builtins::{DeepLearningLayerKind as K, DeepLearningLayerOption as O};
use runmat_value::{NumericStorage, Tensor, Value};

use super::{read, scalar_text, BuiltinResult, ONNX_DOUBLE, ONNX_FLOAT};
use crate::{
    builtins::deep_learning::{
        deep_learning_error, graph, layer_object,
        layers::{image_input, spatial as spatial_layers},
        model::{
            self,
            execution::host::{conv, pooling, spatial::image_feature_count},
            input_spec::ImageInputSize,
        },
        unsupported_error,
    },
    call::FunctionArgumentView,
    context::RuntimeContext,
    execution::RootedValue,
};

mod sequence;
mod spatial;
#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "import/spatial_fixture.rs"]
mod spatial_fixture;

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Bc,
    Bcss,
    /// Time, batch, channel: an ONNX `[T N C]` sequence.
    Tbc,
}

#[derive(Default)]
struct Options<'a> {
    target: Target,
    output: Option<OutputLayer>,
    input_format: Option<Format>,
    output_format: Option<Format>,
    image_input_size: Option<ImageInputSize>,
    classes: Option<&'a Value>,
    namespace: Option<String>,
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

fn parse_options<'a>(
    mut args: FunctionArgumentView<'a>,
    kind: ResultKind,
) -> BuiltinResult<Options<'a>> {
    let function = kind.name();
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
            "classes" => {
                if matches!(kind, ResultKind::Layers) {
                    return Err(unsupported(
                        function,
                        "Classes is an importONNXNetwork option",
                    ));
                }
                if options.classes.replace(value).is_some() {
                    return Err(fail(function, "duplicate Classes option"));
                }
            }
            "imageinputsize" => {
                let normalized;
                let value = match value {
                    Value::Tensor(tensor) if matches!(tensor.shape(), [2 | 3, 1] | [2 | 3]) => {
                        normalized = Value::Tensor(
                            tensor
                                .clone()
                                .reshape(vec![1, tensor.len()])
                                .map_err(|error| fail(function, error))?,
                        );
                        &normalized
                    }
                    other => other,
                };
                let size = ImageInputSize::parse(value, function)
                    .map_err(|error| {
                        fail(
                            function,
                            format!("invalid ImageInputSize: {}", error.message()),
                        )
                    })?
                    .0;
                if options.image_input_size.replace(size).is_some() {
                    return Err(fail(function, "duplicate ImageInputSize option"));
                }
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
                let format = match format.as_str() {
                    "" => None,
                    "BC" => Some(Format::Bc),
                    "BCSS" => Some(Format::Bcss),
                    "TBC" => Some(Format::Tbc),
                    _ => {
                        return Err(unsupported(
                            function,
                            format!("{key} supports a single BC, BCSS or TBC format"),
                        ))
                    }
                };
                if key.eq_ignore_ascii_case("InputDataFormats") {
                    options.input_format = format;
                } else {
                    options.output_format = format;
                }
            }
            "generatecustomlayers" => {
                super::logical_scalar(value, function, "GenerateCustomLayers")?;
            }
            "namespace" => {
                let name = scalar_text(value, function)?;
                if name.is_empty()
                    || !name.split('.').all(|part| {
                        part.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
                            && part.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                    })
                {
                    return Err(fail(
                        function,
                        "Namespace must be a valid namespace name, such as myLayers or my.layers",
                    ));
                }
                // Generated custom layers (Flatten feeding Softmax in a
                // sequence model) are written to +Namespace.
                options.namespace = Some(name);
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
    let options = parse_options(rest, kind)?;
    if options.target == Target::Dag && options.output == Some(OutputLayer::PixelClassification) {
        return Err(unsupported(
            function,
            "pixel-classification networks are not supported",
        ));
    }
    cancellation(runtime, function)?;
    let bytes = model::file_input::read_model_file(Path::new(&file), read::MODEL_BYTES, "ONNX")
        .await
        .map_err(|error| {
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
    let plan = admit_graph(&graph, &options, kind, function)?;
    cancellation(runtime, function)?;
    let model_file = Path::new(&file)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| file.clone());
    let namespace = options
        .namespace
        .clone()
        .unwrap_or_else(|| default_namespace(&model_file));
    let prebuilt = prebuilt_layers(runtime, &plan, &namespace, &model_file, function).await?;
    cancellation(runtime, function)?;
    for layer in &plan {
        if let Layer::Placeholder(output) = &layer.layer {
            crate::warnings::emit(crate::warnings::WarningRequest {
                builtin: function,
                identifier: "RunMat:importONNXLayers:PlaceholderLayers",
                message: &sequence::unknown_output_warning(output),
                show_identifier: false,
            })?;
        }
    }
    let result = publish(plan, prebuilt, kind, options.target, runtime, function)?;
    cancellation(runtime, function)?;
    Ok(result)
}

/// The default Namespace: the model file name without its extension, made
/// a valid name ('lstmNet.onnx' gives lstmNet).
fn default_namespace(model_file: &str) -> String {
    let stem = Path::new(model_file)
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut name: String = stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    if !name.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        name.insert(0, 'x');
    }
    name
}

/// Builds the layers that come from a constructor call rather than a plain
/// layer object: lstmLayer (through its builtin, so the object has every
/// constructor default) and the generated custom layer classes, which are
/// written to `+namespace` first. Keyed by layer name.
async fn prebuilt_layers(
    runtime: Option<&RuntimeContext>,
    plan: &[NamedLayer],
    namespace: &str,
    model_file: &str,
    function: &'static str,
) -> BuiltinResult<BTreeMap<String, Value>> {
    let mut built = BTreeMap::new();
    let mut generated = Vec::new();
    for named in plan {
        match &named.layer {
            Layer::Lstm(lstm) => {
                let text = |text: &str| Value::string(text);
                let args = [
                    Value::Num(lstm.hidden as f64),
                    text("Name"),
                    text(&named.name),
                    text("OutputMode"),
                    text("last"),
                    text("InputWeights"),
                    Value::Tensor(lstm.input_weights.clone()),
                    text("RecurrentWeights"),
                    Value::Tensor(lstm.recurrent_weights.clone()),
                    text("Bias"),
                    Value::Tensor(lstm.bias.clone()),
                ];
                let result = match runtime {
                    Some(runtime) => {
                        crate::call_feval_async_with_outputs_in_context(
                            runtime,
                            text("lstmLayer"),
                            &args,
                            1,
                        )
                        .await
                    }
                    None => crate::call_feval_async_with_outputs(text("lstmLayer"), &args, 1).await,
                }?;
                built.insert(
                    named.name.clone(),
                    match result.value() {
                        Value::OutputList(values) if values.len() == 1 => values[0].clone(),
                        other => other.clone(),
                    },
                );
            }
            Layer::Generated(class) => generated.push(model::generated_layers::GeneratedLayer {
                name: named.name.clone(),
                class: class.clone(),
                source: sequence::flatten_to_softmax_source(class, namespace, model_file),
            }),
            _ => {}
        }
    }
    let objects =
        model::generated_layers::write_and_construct(runtime, namespace, &generated, function)
            .await?;
    for (layer, object) in generated.into_iter().zip(objects) {
        built.insert(layer.name, object);
    }
    Ok(built)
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

#[derive(Clone, Copy)]
enum Geometry {
    Feature(usize),
    Image([usize; 3]), // Height, width, channels.
    /// Channels of an ONNX `[T N C]` sequence.
    Sequence(usize),
}

impl Geometry {
    fn from_input(
        dims: &[Option<usize>],
        supplied: Option<&ImageInputSize>,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        match dims {
            [Some(width)] if (1..=1_000_000).contains(width) => Ok(Self::Feature(*width)),
            [Some(_)] => Err(fail(
                function,
                "ONNX input feature width exceeds the reader limit",
            )),
            [channels, height, width] => {
                let height = height.or(supplied.map(|size| size.height));
                let width = width.or(supplied.map(|size| size.width));
                let channels = channels.or(supplied.map(|size| size.channels));
                let (Some(height), Some(width), Some(channels)) = (height, width, channels) else {
                    return Err(unsupported(
                        function,
                        "specify ImageInputSize for unspecified BCSS image dimensions",
                    ));
                };
                Self::image([height, width, channels], function)
            }
            _ => Err(unsupported(
                function,
                "expected rank-2 BC or rank-4 BCSS with known nonempty input dimensions",
            )),
        }
    }

    fn image(size: [usize; 3], function: &'static str) -> BuiltinResult<Self> {
        // Keep the logical extent representable independently of later
        // invocation-specific batching and exact host allocation admission.
        if size.iter().any(|n| !(1..=1_000_000).contains(n))
            || size
                .into_iter()
                .try_fold(1usize, usize::checked_mul)
                .is_none_or(|n| n > isize::MAX as usize / 8)
        {
            return Err(fail(
                function,
                "ONNX image dimensions exceed the reader limit",
            ));
        }
        Ok(Self::Image(size))
    }

    fn feature(self, operator: &str, function: &'static str) -> BuiltinResult<usize> {
        match self {
            Self::Feature(width) => Ok(width),
            Self::Image(_) | Self::Sequence(_) => Err(unsupported(
                function,
                format!("{operator} requires a rank-2 BC tensor"),
            )),
        }
    }

    fn format(self) -> Format {
        match self {
            Self::Feature(_) => Format::Bc,
            Self::Image(_) => Format::Bcss,
            Self::Sequence(_) => Format::Tbc,
        }
    }

    fn check_format(
        self,
        format: Option<Format>,
        option: &str,
        function: &'static str,
    ) -> BuiltinResult<()> {
        if format.is_some_and(|format| format != self.format()) {
            return Err(fail(
                function,
                format!("{option} differs from the admitted ONNX tensor axes"),
            ));
        }
        Ok(())
    }

    fn matches_output(self, declared: &[Option<usize>]) -> bool {
        let expected = match self {
            Self::Feature(width) => [width, 0, 0],
            Self::Image([height, width, channels]) => [channels, height, width],
            Self::Sequence(_) => return false,
        };
        let expected = &expected[..if self.format() == Format::Bc { 1 } else { 3 }];
        declared.len() == expected.len()
            && declared
                .iter()
                .zip(expected)
                .all(|(declared, expected)| declared.is_none_or(|declared| declared == *expected))
    }
}

enum Layer {
    Input(Geometry),
    Convolution {
        spec: conv::spatial::Spec,
        channels: usize,
        weights: Tensor,
        bias: Option<Tensor>,
    },
    Pooling(pooling::spatial::Spec),
    FlattenImage,
    Dense {
        weights: Tensor,
        bias: Tensor,
    },
    Normalization {
        scale: Tensor,
        offset: Tensor,
        epsilon: f64,
    },
    BatchNormalization {
        /// Scale, Offset, TrainedMean, TrainedVariance.
        channels: [Tensor; 4],
        epsilon: f64,
    },
    Relu,
    Elu(f64),
    Softmax,
    Dropout(f64),
    /// Element-wise sum of N data tensors (ONNX Add, Sum).
    Addition(usize),
    /// Channel concatenation of N data tensors (ONNX Concat).
    Concatenation(usize),
    Classification(Value),
    Regression,
    /// A recurrent MatMul: a fully connected layer without bias.
    RecurrentDense(Tensor),
    /// The Add after a recurrent MatMul: offset per channel.
    ElementwiseAffine(Tensor),
    Lstm(sequence::Lstm),
    /// A generated custom layer class (without namespace), built before
    /// publication.
    Generated(String),
    /// An output layer the importer cannot create: findPlaceholderLayers
    /// lists it and assembleNetwork refuses it. Holds the ONNX graph
    /// output name.
    Placeholder(String),
}

struct NamedLayer {
    name: String,
    layer: Layer,
    /// The layers that feed this layer, in input order.
    inputs: Vec<String>,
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
    options: &Options<'_>,
    result: ResultKind,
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
    // ONNX sequence models take `[T N C]`; the batch is the second axis.
    let sequence_input = matches!(input.dims.as_slice(), [_, _, Some(_)])
        && !matches!(options.input_format, Some(Format::Bcss));
    let input_dims = if sequence_input {
        &input.dims[1..]
    } else {
        input.dims.as_slice()
    };
    let ([input_batch, input_shape @ ..], [output_batch, output_shape @ ..]) =
        (input_dims, output.dims.as_slice())
    else {
        return Err(unsupported(
            function,
            "expected ranked ONNX input and output",
        ));
    };
    if input_batch == &Some(0)
        || output_batch == &Some(0)
        || (input_batch.is_some() && output_batch.is_some() && input_batch != output_batch)
        || input.dtype != output.dtype
        || !matches!(input.dtype, 1 | 11)
    {
        return Err(fail(
            function,
            "incompatible ONNX batch dimensions or element classes",
        ));
    }
    let geometry = match input_shape {
        [Some(channels)] if sequence_input && (1..=1_000_000).contains(channels) => {
            Geometry::Sequence(*channels)
        }
        _ if sequence_input => {
            return Err(fail(
                function,
                "ONNX sequence input channels exceed the reader limit",
            ))
        }
        _ => Geometry::from_input(input_shape, options.image_input_size.as_ref(), function)?,
    };
    geometry.check_format(options.input_format, "InputDataFormats", function)?;
    let mut used = BTreeSet::new();
    let input_layer = normalize_name(input.name, "input", &mut used);
    let mut layers = vec![NamedLayer {
        name: input_layer.clone(),
        layer: Layer::Input(geometry),
        inputs: Vec::new(),
    }];
    // The layer that produces each data tensor, and the tensor's geometry.
    // A tensor may feed several layers (a branch); Add, Concat and Sum join
    // branches.
    let mut sources: BTreeMap<&str, (String, Geometry)> =
        BTreeMap::from([(input.name, (input_layer, geometry))]);
    let mut produced = BTreeSet::from([input.name]);
    let mut remaining_bytes = read::MODEL_BYTES;
    // The output tensor of the last MatMul, while it is the newest layer.
    let mut matmul_output: Option<&str> = None;
    let mut tensors = Tensors {
        inline: &graph.initializers,
        constants: BTreeMap::new(),
    };
    // Outputs of Softmax nodes fused into a generated Flatten→Softmax layer.
    let mut fused = BTreeSet::new();
    for (index, node) in graph.nodes.iter().enumerate() {
        if node.op == "LSTM" {
            let Some((source, Geometry::Sequence(channels))) = node
                .inputs
                .first()
                .and_then(|name| sources.get(name))
                .cloned()
            else {
                return Err(unsupported(
                    function,
                    "LSTM requires the ONNX sequence input of the graph",
                ));
            };
            let (lstm, hidden_state) = sequence::lstm(
                node,
                &tensors,
                channels,
                input.dtype,
                &mut remaining_bytes,
                function,
            )?;
            if !produced.insert(hidden_state) || graph.initializers.contains_key(hidden_state) {
                return Err(fail(
                    function,
                    "ONNX graph must assign each tensor name exactly once",
                ));
            }
            let name = normalize_name(node.name, hidden_state, &mut used);
            sources.insert(hidden_state, (name.clone(), Geometry::Feature(lstm.hidden)));
            layers.push(NamedLayer {
                name,
                layer: Layer::Lstm(lstm),
                inputs: vec![source],
            });
            matmul_output = None;
            continue;
        }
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
        if fused.contains(result) {
            continue;
        }
        if node.op == "Flatten" && sequence_input {
            // In a sequence model, Flatten feeding Softmax becomes one
            // generated custom layer (R2026a: Flatten_To_SoftmaxLayer1005).
            let Some((source, Geometry::Feature(width))) = node
                .inputs
                .first()
                .and_then(|name| sources.get(name))
                .cloned()
            else {
                return Err(unsupported(
                    function,
                    "Flatten in a sequence model requires feature data",
                ));
            };
            let mut attrs = node.attributes.clone();
            if node.inputs.len() != 1 || integer(&mut attrs, "axis", 1, function)? != 1 {
                return Err(unsupported(
                    function,
                    "only Flatten along the batch boundary (axis=1) is supported",
                ));
            }
            no_attributes(attrs, node, function)?;
            let consumers = graph.nodes[index + 1..]
                .iter()
                .filter(|other| other.inputs.contains(result))
                .collect::<Vec<_>>();
            let [softmax] = consumers.as_slice() else {
                return Err(unsupported(
                    function,
                    "Flatten in a sequence model must feed exactly one Softmax",
                ));
            };
            let [softmax_output] = softmax.outputs.as_slice() else {
                return Err(fail(function, "Softmax must have one output"));
            };
            let mut softmax_attrs = softmax.attributes.clone();
            let axis = integer(
                &mut softmax_attrs,
                "axis",
                if graph.opset >= 13 { -1 } else { 1 },
                function,
            )?;
            if softmax.op != "Softmax" || softmax.inputs.len() != 1 || !matches!(axis, -1 | 1) {
                return Err(unsupported(
                    function,
                    "Flatten in a sequence model must feed a channel Softmax",
                ));
            }
            no_attributes(softmax_attrs, softmax, function)?;
            let class = sequence::flatten_to_softmax_class(graph.nodes.len());
            let name = normalize_name(&class, &class, &mut used);
            fused.insert(*softmax_output);
            sources.insert(*result, (name.clone(), Geometry::Feature(width)));
            sources.insert(*softmax_output, (name.clone(), Geometry::Feature(width)));
            layers.push(NamedLayer {
                name,
                layer: Layer::Generated(class),
                inputs: vec![source],
            });
            matmul_output = None;
            continue;
        }
        let data_inputs = node
            .inputs
            .iter()
            .filter_map(|name| sources.get(name).map(|source| (*name, source.clone())))
            .collect::<Vec<_>>();
        if matches!(node.op, "Add" | "Sum" | "Concat")
            && data_inputs.len() >= 2
            && data_inputs.len() == node.inputs.len()
        {
            let name = normalize_name(node.name, result, &mut used);
            let (layer, joined) = join(node, graph.opset, &data_inputs, function)?;
            sources.insert(*result, (name.clone(), joined));
            layers.push(NamedLayer {
                name,
                layer,
                inputs: data_inputs
                    .into_iter()
                    .map(|(_, (layer, _))| layer)
                    .collect(),
            });
            matmul_output = None;
            continue;
        }
        if node.op == "Add" {
            if graph.opset < 7 || !node.attributes.is_empty() {
                return Err(unsupported(
                    function,
                    "only a constant channel bias directly after MatMul is supported for Add",
                ));
            }
            let (data, constant_name) = match node.inputs.as_slice() {
                [left, right] if Some(*left) == matmul_output => (*left, *right),
                [left, right] if Some(*right) == matmul_output => (*right, *left),
                _ => return Err(unsupported(
                    function,
                    "Add must combine two data tensors, or the MatMul output and an inline bias",
                )),
            };
            let source = sources[data].clone();
            let geometry = source.1;
            let constant = initializer(&tensors, node.op, constant_name, input.dtype, function)?;
            let width = geometry.feature(node.op, function)?;
            charge(&mut remaining_bytes, Some(width), input.dtype, function)?;
            if sequence_input {
                // R2026a keeps the recurrent bias Add as its own
                // Elementwise Affine layer ('fc_Add').
                let name = normalize_name(node.name, result, &mut used);
                layers.push(NamedLayer {
                    name: name.clone(),
                    layer: Layer::ElementwiseAffine(feature_vector(constant, width, function)?),
                    inputs: vec![source.0],
                });
                matmul_output = None;
                sources.insert(*result, (name, geometry));
                continue;
            }
            let Some(Layer::Dense { bias, .. }) = layers.last_mut().map(|layer| &mut layer.layer)
            else {
                unreachable!("MatMul becomes a dense layer");
            };
            *bias = feature_vector(constant, width, function)?;
            matmul_output = None;
            sources.insert(*result, source);
            continue;
        }
        let Some((source, mut geometry)) = node
            .inputs
            .first()
            .and_then(|name| sources.get(name))
            .cloned()
        else {
            return Err(unsupported(
                function,
                format!("{} does not consume a data tensor of the graph", node.op),
            ));
        };
        if node.inputs[1..]
            .iter()
            .any(|name| sources.contains_key(name))
        {
            return Err(unsupported(
                function,
                format!("{} takes one data tensor", node.op),
            ));
        }
        matmul_output = (node.op == "MatMul").then_some(*result);
        let layer = match node.op {
            "Gemm" | "MatMul" => {
                let (weights, bias) = dense(
                    node,
                    &tensors,
                    geometry.feature(node.op, function)?,
                    input.dtype,
                    &mut remaining_bytes,
                    function,
                )?;
                geometry = Geometry::Feature(weights.shape()[0]);
                if sequence_input && node.op == "MatMul" {
                    Layer::RecurrentDense(weights)
                } else {
                    Layer::Dense { weights, bias }
                }
            }
            "Flatten" => {
                if node.inputs.len() != 1 {
                    return Err(fail(function, "Flatten requires one data input"));
                }
                let Geometry::Image([height, width, channels]) = geometry else {
                    return Err(unsupported(
                        function,
                        "Flatten requires a rank-four BCSS image",
                    ));
                };
                let mut attrs = node.attributes.clone();
                let axis = integer(&mut attrs, "axis", 1, function)?;
                if axis != 1 && !(graph.opset >= 11 && axis == -3) {
                    return Err(unsupported(
                        function,
                        "only Flatten along the batch boundary (axis=1) is supported",
                    ));
                }
                no_attributes(attrs, node, function)?;
                let features = image_feature_count([height, width], channels)
                    .filter(|features| *features <= 1_000_000)
                    .ok_or_else(|| {
                        fail(function, "Flatten feature width exceeds the reader limit")
                    })?;
                geometry = Geometry::Feature(features);
                Layer::FlattenImage
            }
            "Conv" | "MaxPool" | "AveragePool" | "GlobalMaxPool" | "GlobalAveragePool" => {
                let (layer, output) = spatial::admit(
                    node,
                    graph.opset,
                    &tensors,
                    geometry,
                    input.dtype,
                    &mut remaining_bytes,
                    function,
                )?;
                geometry = output;
                layer
            }
            "BatchNormalization" => batch_normalization(
                node,
                &tensors,
                geometry,
                input.dtype,
                &mut remaining_bytes,
                function,
            )?,
            "LayerNormalization" => normalization(
                node,
                graph.opset,
                &tensors,
                geometry.feature(node.op, function)?,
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
                        let channel_softmax = match geometry {
                            Geometry::Feature(_) => matches!(axis, -1 | 1),
                            Geometry::Image(_) => graph.opset >= 13 && matches!(axis, -3 | 1),
                            Geometry::Sequence(_) => false,
                        };
                        if !channel_softmax {
                            return Err(unsupported(
                                function,
                                "ONNX Softmax must operate along channels",
                            ));
                        }
                        Layer::Softmax
                    }
                    _ => {
                        no_attributes(attrs, node, function)?;
                        sources.insert(*result, (source, geometry));
                        continue;
                    }
                };
                no_attributes(attrs, node, function)?;
                layer
            }
            "Dropout" => dropout(node, graph.opset, &tensors, function)?,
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
        sources.insert(*result, (name.clone(), geometry));
        layers.push(NamedLayer {
            name,
            layer,
            inputs: vec![source],
        });
    }
    let Some((terminal, geometry)) = sources.get(output.name).cloned() else {
        return Err(fail(
            function,
            "ONNX graph output does not match the terminal tensor and dimensions",
        ));
    };
    geometry.check_format(options.output_format, "OutputDataFormats", function)?;
    if !geometry.matches_output(output_shape) {
        return Err(fail(
            function,
            "ONNX graph output does not match the terminal tensor and dimensions",
        ));
    }
    // Every layer feeds another layer or the graph output: an unused branch
    // has no network output to publish.
    let consumed = layers
        .iter()
        .flat_map(|layer| layer.inputs.iter())
        .collect::<BTreeSet<_>>();
    if let Some(unused) = layers
        .iter()
        .find(|layer| layer.name != terminal && !consumed.contains(&layer.name))
    {
        return Err(unsupported(
            function,
            format!(
                "layer '{}' feeds neither another layer nor the graph output",
                unused.name
            ),
        ));
    }
    // A sequence model's output format is unknown unless the caller states
    // it: importONNXLayers then ends in a placeholder output layer.
    if options.target == Target::Dag
        && sequence_input
        && options.output.is_none()
        && options.output_format.is_none()
    {
        if matches!(result, ResultKind::Network) {
            return Err(unsupported(
                function,
                format!(
                    "cannot create an output layer for the ONNX network output '{}' because its data format is unknown; pass OutputDataFormats or OutputLayerType",
                    output.name
                ),
            ));
        }
        layers.push(NamedLayer {
            name: normalize_name(&format!("OutputLayer_{}", output.name), "output", &mut used),
            layer: Layer::Placeholder(output.name.to_owned()),
            inputs: vec![terminal],
        });
        return Ok(layers);
    }
    if options.target == Target::Dag {
        let Geometry::Feature(width) = geometry else {
            return Err(unsupported(function,
                "BCSS output requires TargetNetwork='dlnetwork'; legacy pixel output layers are unsupported"));
        };
        // BC describes a classification output in the documented import
        // mapping. An explicit output layer type takes precedence over this
        // default; an ONNX tensor operator does not specify a MATLAB layer.
        let layer = match options.output.unwrap_or(OutputLayer::Classification) {
            OutputLayer::Classification => match result {
                ResultKind::Layers => Layer::Classification(Value::string("auto")),
                ResultKind::Network => {
                    if width > 4_096 {
                        return Err(unsupported(
                            function,
                            "legacy classification supports at most 4096 output channels",
                        ));
                    }
                    Layer::Classification(model::imported_classes(
                        options.classes,
                        width,
                        function,
                    )?)
                }
            },
            OutputLayer::Regression => {
                if options.classes.is_some() {
                    return Err(unsupported(
                        function,
                        "Classes requires a classification output",
                    ));
                }
                Layer::Regression
            }
            OutputLayer::PixelClassification => {
                return Err(unsupported(
                    function,
                    "pixel-classification networks are not supported",
                ));
            }
        };
        // R2026a importONNXNetwork names the appended output layer after the
        // ONNX graph output: 'ClassificationLayer_softmax1002',
        // 'RegressionLayer_fc_1_Flatten'.
        let prefix = match layer {
            Layer::Regression => "RegressionLayer_",
            _ => "ClassificationLayer_",
        };
        layers.push(NamedLayer {
            name: normalize_name(&format!("{prefix}{}", output.name), "output", &mut used),
            layer,
            inputs: vec![terminal],
        });
    }
    Ok(layers)
}

/// A layer that joins the data tensors `inputs`: Add and Sum become an
/// addition layer of tensors with equal sizes; Concat along the channel
/// axis becomes a depth concatenation layer.
fn join(
    node: &read::Node<'_>,
    opset: i64,
    inputs: &[(&str, (String, Geometry))],
    function: &'static str,
) -> BuiltinResult<(Layer, Geometry)> {
    let geometries = inputs.iter().map(|(_, (_, geometry))| *geometry);
    let first = inputs[0].1 .1;
    let mut attrs = node.attributes.clone();
    if node.op != "Concat" {
        no_attributes(attrs, node, function)?;
        if geometries
            .clone()
            .any(|geometry| !same_geometry(geometry, first))
        {
            return Err(unsupported(
                function,
                format!("{} inputs must have equal sizes", node.op),
            ));
        }
        return Ok((Layer::Addition(inputs.len()), first));
    }
    let axis = integer(&mut attrs, "axis", i64::MIN, function)?;
    no_attributes(attrs, node, function)?;
    let negative_channel = match first {
        Geometry::Feature(_) => -1,
        Geometry::Image(_) => -3,
        Geometry::Sequence(_) => {
            return Err(unsupported(
                function,
                "Concat of sequence data is not supported",
            ))
        }
    };
    if axis != 1 && !(opset >= 11 && axis == negative_channel) {
        return Err(unsupported(
            function,
            "only Concat along the channel axis is supported",
        ));
    }
    let joined = match first {
        Geometry::Feature(_) => {
            let mut width = 0usize;
            for geometry in geometries {
                let Geometry::Feature(next) = geometry else {
                    return Err(unsupported(function, "Concat inputs must have equal ranks"));
                };
                width = width
                    .checked_add(next)
                    .ok_or_else(|| fail(function, "Concat width overflows"))?;
            }
            Geometry::Feature(width)
        }
        Geometry::Sequence(_) => unreachable!("Concat of sequence data is refused above"),
        Geometry::Image([height, width, _]) => {
            let mut channels = 0usize;
            for geometry in geometries {
                match geometry {
                    Geometry::Image([h, w, c]) if h == height && w == width => {
                        channels = channels
                            .checked_add(c)
                            .ok_or_else(|| fail(function, "Concat channels overflow"))?;
                    }
                    _ => {
                        return Err(unsupported(
                            function,
                            "Concat inputs must have equal spatial sizes",
                        ))
                    }
                }
            }
            Geometry::Image([height, width, channels])
        }
    };
    Ok((Layer::Concatenation(inputs.len()), joined))
}

fn same_geometry(left: Geometry, right: Geometry) -> bool {
    match (left, right) {
        (Geometry::Feature(a), Geometry::Feature(b)) => a == b,
        (Geometry::Image(a), Geometry::Image(b)) => a == b,
        _ => false,
    }
}

/// ONNX Dropout becomes a dropout layer, which is the identity at
/// inference. Opset 12 and later give the ratio as an optional constant
/// input; earlier opsets as the `ratio` attribute. The default is 0.5.
fn dropout(
    node: &read::Node<'_>,
    opset: i64,
    tensors: &Tensors<'_, '_>,
    function: &'static str,
) -> BuiltinResult<Layer> {
    let mut attrs = node.attributes.clone();
    let mut ratio = if opset < 12 {
        attrs.remove("is_test");
        f64::from(float(&mut attrs, "ratio", 0.5, function)?)
    } else {
        attrs.remove("seed");
        0.5
    };
    no_attributes(attrs, node, function)?;
    if let Some(name) = node.inputs.get(1).filter(|name| !name.is_empty()) {
        let value = tensors
            .inline
            .get(name)
            .or_else(|| tensors.constants.get(name))
            .ok_or_else(|| unsupported(function, "Dropout ratio must be a constant initializer"))?;
        ratio = match &value.data {
            NumericStorage::F32(values) if values.len() == 1 => f64::from(values[0]),
            NumericStorage::F64(values) if values.len() == 1 => values[0],
            _ => {
                return Err(fail(
                    function,
                    "Dropout ratio must be a FLOAT or DOUBLE scalar",
                ))
            }
        };
    }
    if node.inputs.len() > 3 {
        return Err(fail(function, "Dropout takes at most three inputs"));
    }
    if !(0.0..1.0).contains(&ratio) {
        return Err(fail(function, "Dropout ratio must be in [0, 1)"));
    }
    Ok(Layer::Dropout(ratio))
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

/// ONNX BatchNormalization in inference mode becomes a
/// batchNormalizationLayer with Scale, Offset, TrainedMean and
/// TrainedVariance shaped 1-by-1-by-C for images and C-by-1 for features.
fn batch_normalization(
    node: &read::Node<'_>,
    tensors: &Tensors<'_, '_>,
    geometry: Geometry,
    dtype: u64,
    remaining: &mut usize,
    function: &'static str,
) -> BuiltinResult<Layer> {
    if dtype != ONNX_FLOAT as u64 || node.inputs.len() != 5 || node.outputs.len() != 1 {
        return Err(unsupported(
            function,
            "BatchNormalization requires FLOAT data, constant scale, bias, mean and variance, and one output",
        ));
    }
    let mut attrs = node.attributes.clone();
    let epsilon = float(&mut attrs, "epsilon", 1e-5, function)?;
    let _momentum = float(&mut attrs, "momentum", 0.9, function)?;
    let training = integer(&mut attrs, "training_mode", 0, function)?;
    let spatial = integer(&mut attrs, "spatial", 1, function)?;
    no_attributes(attrs, node, function)?;
    if training != 0 || spatial != 1 || epsilon <= 0.0 {
        return Err(unsupported(
            function,
            "BatchNormalization requires inference mode, per-channel statistics, and positive epsilon",
        ));
    }
    let (width, shape) = match geometry {
        Geometry::Feature(width) => (width, vec![width, 1]),
        Geometry::Image([_, _, channels]) => (channels, vec![1, 1, channels]),
        Geometry::Sequence(_) => {
            return Err(unsupported(
                function,
                "BatchNormalization of sequence data is not supported",
            ))
        }
    };
    charge(remaining, width.checked_mul(4), dtype, function)?;
    let mut channels = Vec::with_capacity(4);
    for name in &node.inputs[1..] {
        let vector = feature_vector(
            initializer(tensors, node.op, name, dtype, function)?,
            width,
            function,
        )?;
        channels.push(
            vector
                .reshape(shape.clone())
                .map_err(|error| fail(function, error))?,
        );
    }
    let channels: [Tensor; 4] = channels
        .try_into()
        .unwrap_or_else(|_| unreachable!("four per-channel inputs"));
    Ok(Layer::BatchNormalization {
        channels,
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
    mut prebuilt: BTreeMap<String, Value>,
    kind: ResultKind,
    target: Target,
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<RootedValue> {
    let mut sources = Vec::new();
    let mut destinations = Vec::new();
    for named in &plan {
        let numbered = matches!(named.layer, Layer::Addition(_) | Layer::Concatenation(_));
        for (index, source) in named.inputs.iter().enumerate() {
            sources.push(source.clone());
            destinations.push(if numbered {
                format!("{}/in{}", named.name, index + 1)
            } else {
                named.name.clone()
            });
        }
    }
    let layers = plan
        .into_iter()
        .map(|NamedLayer { name, layer, .. }| {
            let description = |text: String| {
                BTreeMap::from([
                    (O::Name, Value::string(name.clone())),
                    (O::Description, Value::string(text)),
                ])
            };
            let (kind, label, properties) = match layer {
                Layer::Lstm(_) | Layer::Generated(_) => {
                    return prebuilt
                        .remove(&name)
                        .ok_or_else(|| fail(function, "a constructed layer is missing"));
                }
                Layer::Input(Geometry::Sequence(channels)) => {
                    return layer_object(
                        K::SequenceInput.class(),
                        "Sequence Input",
                        vec![("InputSize", Value::Num(channels as f64))],
                        description(format!("Sequence input with {channels} dimensions")),
                        function,
                    );
                }
                Layer::RecurrentDense(weights) => {
                    let outputs = weights.shape()[0];
                    let bias = crate::builtins::common::tensor::zeros_with_dtype(
                        &[outputs, 1],
                        weights.numeric_dtype(),
                    )
                    .map_err(|error| fail(function, error))?;
                    return layer_object(
                        K::FullyConnected.class(),
                        "Fully Connected",
                        vec![
                            ("OutputSize", Value::Num(outputs as f64)),
                            ("Weights", Value::Tensor(weights)),
                            ("Bias", Value::Tensor(bias)),
                        ],
                        description(format!("{outputs} fully connected layer")),
                        function,
                    );
                }
                Layer::ElementwiseAffine(offset) => {
                    return layer_object(
                        K::OnnxElementwiseAffine.class(),
                        "Elementwise Affine",
                        vec![
                            ("Scale", Value::Num(1.0)),
                            ("Offset", Value::Tensor(offset)),
                        ],
                        description(
                            "Applies an elementwise scaling followed by an addition to the input."
                                .to_owned(),
                        ),
                        function,
                    );
                }
                Layer::Placeholder(output) => {
                    let cell = |names: &[&str]| -> BuiltinResult<Value> {
                        let values = names.iter().map(|name| Value::string(*name)).collect();
                        runmat_value::CellArray::new(values, 1, names.len())
                            .map(Value::Cell)
                            .map_err(|error| fail(function, error))
                    };
                    let node = runmat_value::StructValue::from_fields_unbounded(vec![
                        ("input".to_owned(), cell(&[output.as_str()])?),
                        ("output".to_owned(), cell(&[])?),
                        ("name".to_owned(), Value::string(name.clone())),
                        ("op_type".to_owned(), Value::string("added_outputLayer")),
                    ]);
                    let empty = Tensor::new(Vec::new(), vec![0, 0])
                        .map_err(|error| fail(function, error))?;
                    return layer_object(
                        K::OnnxPlaceholder.class(),
                        "PLACEHOLDER LAYER",
                        vec![
                            ("ONNXNode", Value::Struct(node)),
                            ("Weights", Value::Tensor(empty)),
                        ],
                        description("Placeholder for 'added_outputLayer' ONNX operator".to_owned()),
                        function,
                    );
                }
                Layer::Input(Geometry::Feature(width)) => (
                    K::FeatureInput,
                    "Feature Input",
                    vec![("InputSize", Value::Num(width as f64))],
                ),
                Layer::Input(Geometry::Image([height, width, channels])) => {
                    return image_input::from_image_size(
                        &ImageInputSize {
                            height,
                            width,
                            channels,
                        },
                        vec![height as f64, width as f64, channels as f64],
                        BTreeMap::from([
                            (O::Name, Value::string(name)),
                            (O::Normalization, Value::string("none")),
                        ]),
                        function,
                    );
                }
                Layer::Convolution {
                    spec,
                    channels,
                    weights,
                    bias,
                } => {
                    return spatial_layers::convolution_2d(
                        spec,
                        channels,
                        &name,
                        Value::Tensor(weights),
                        bias.map(Value::Tensor),
                        function,
                    );
                }
                Layer::Pooling(spec) => return spatial_layers::pooling_2d(spec, &name, function),
                Layer::FlattenImage => (K::OnnxFlatten, "Flatten", vec![]),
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
                Layer::BatchNormalization {
                    channels: [scale, offset, mean, variance],
                    epsilon,
                } => {
                    let count = scale.shape().iter().product::<usize>();
                    (
                        K::BatchNormalization,
                        "Batch Normalization",
                        vec![
                            ("NumChannels", Value::Num(count as f64)),
                            ("TrainedMean", Value::Tensor(mean)),
                            ("TrainedVariance", Value::Tensor(variance)),
                            ("MeanDecay", Value::Num(0.1)),
                            ("VarianceDecay", Value::Num(0.1)),
                            ("Epsilon", Value::Num(epsilon)),
                            ("Offset", Value::Tensor(offset)),
                            ("Scale", Value::Tensor(scale)),
                        ],
                    )
                }
                Layer::Relu => (K::Relu, "ReLU", vec![]),
                Layer::Elu(alpha) => (K::Elu, "ELU", vec![("Alpha", Value::Num(alpha))]),
                Layer::Softmax => (K::Softmax, "Softmax", vec![]),
                Layer::Dropout(probability) => (
                    K::Dropout,
                    "Dropout",
                    vec![("Probability", Value::Num(probability))],
                ),
                Layer::Addition(count) => {
                    return graph::addition_layer(
                        count,
                        &name,
                        model::execution::host::network::AdditionAccumulator::FirstInput,
                        function,
                    );
                }
                Layer::Concatenation(count) => {
                    let properties = graph::addition_ports(count, function)?
                        .into_iter()
                        .collect::<Vec<_>>();
                    return layer_object(
                        K::DepthConcatenation.class(),
                        "Depth concatenation",
                        properties,
                        BTreeMap::from([(O::Name, Value::string(name))]),
                        function,
                    );
                }
                Layer::Classification(classes) => (
                    K::ClassificationOutput,
                    "Classification Output",
                    vec![("Classes", classes)],
                ),
                Layer::Regression => (K::RegressionOutput, "Regression Output", vec![]),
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
    let connections = model::topology::connection_rows(sources, destinations, function)?;
    if matches!(kind, ResultKind::Layers) {
        let value = graph::layer_graph_from_layers(runtime, &layers, Some(&connections), function)?;
        return RootedValue::new(value).map_err(|error| error.into_runtime_error());
    }
    let cells =
        crate::execution::structure::cell::from_values(runtime, &[layers.len(), 1], &layers)?;
    cells.with_owned(|cells| {
        let Value::Cell(layers): Value = cells else {
            unreachable!("layers must be a cell array")
        };
        let value = model::network_object_from_layer_graph(
            match target {
                Target::Dag => model::DAG_NETWORK_CLASS,
                Target::Dl => model::DLNETWORK_CLASS,
            },
            layers,
            Some(connections),
            BTreeMap::new(),
            function,
        )?;
        RootedValue::new(value).map_err(|error| error.into_runtime_error())
    })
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
            ..Options::default()
        };
        let plan = admit_graph(&graph, &options, ResultKind::Network, "test").unwrap();
        assert_eq!(plan.len(), 3, "MatMul and its bias become one dense layer");
        let network = publish(
            plan,
            BTreeMap::new(),
            ResultKind::Network,
            Target::Dl,
            None,
            "test",
        )
        .unwrap();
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
        let actual = result.as_f32_slice().expect("single-precision prediction");
        let expected = [1.5_f32, -3.0];
        assert_eq!(actual.len(), expected.len());
        // [3, 0] has mean 1.5 and population variance 2.25. Adding epsilon
        // gives variance 4 before reciprocal sqrt. Backend f32 approximations
        // can differ in the last bits; the graph must still match the oracle.
        for (&got, want) in actual.iter().zip(expected) {
            assert!(
                (got - want).abs() <= f32::EPSILON * want.abs(),
                "expected {want}, got {got}"
            );
        }
        graph.nodes.swap(1, 2);
        let error = admit_graph(&graph, &options, ResultKind::Network, "test")
            .err()
            .expect("forward references must fail");
        assert!(error.message().contains("constant initializer 'bias'"));
    }
}
