//! Admit legacy Keras architecture and lower to canonical RunMat layers.
use std::collections::{BTreeMap, BTreeSet};

use runmat_builtins::{DeepLearningLayerKind as K, DeepLearningLayerOption as O};
use runmat_value::{Tensor, Value};
use serde_json::{Map, Value as Json};

use super::super::{
    execution::host::network::AdditionAccumulator, layer_collection, parameters, ports, topology,
};
use super::spatial::{self, Slot};
use super::{
    invalid, unsupported, BuiltinResult, ImageInputSize, Options, Output, RootedValue,
    RuntimeContext, FUNCTION,
};
use crate::builtins::deep_learning::{
    graph::{addition_layer, layer_graph_from_layers},
    layer_helpers::character_row,
    layer_object,
    layers::{fully_connected_object_with_bias, image_input},
};

const MAX_LAYERS: usize = 1024;
const MAX_DIMENSION: usize = 16_777_216;
const MAX_PARAMETERS: usize = 16_777_216;
type Fields = Map<String, Json>;
/// Bound learnables per source layer, in the order of its parameter slots,
/// already in canonical column-major layout.
pub(super) type Weights = BTreeMap<String, Vec<Tensor>>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Geometry {
    Feature(usize),
    Image([usize; 3]),
}

#[derive(Clone, Copy)]
enum Activation {
    Linear,
    Relu,
    Elu(f64),
    Softmax,
}

enum Op {
    Input(Geometry),
    Dense {
        inputs: usize,
        units: usize,
        weights: &'static str,
        bias: Option<&'static str>,
    },
    FlattenImage,
    Activation(Activation),
    Dropout(f64),
    Add(usize),
    Spatial(spatial::SpatialOp),
    Output(Output),
}

struct Node {
    name: String,
    op: Op,
}

pub(super) struct Plan {
    nodes: Vec<Node>,
    edges: Option<(Vec<String>, Vec<String>)>,
    source_names: BTreeSet<String>,
    output_features: Option<usize>,
    /// The Keras name of the terminal layer; MATLAB names an appended output
    /// layer after it (for example `ClassificationLayer_dense_1`).
    last_source: String,
}

fn object<'a>(value: &'a Json, field: &str) -> BuiltinResult<&'a Fields> {
    value
        .as_object()
        .ok_or_else(|| invalid(format!("{field} must be a JSON object")))
}

fn array<'a>(value: &'a Json, field: &str) -> BuiltinResult<&'a [Json]> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| invalid(format!("{field} must be a JSON array")))
}

fn field<'a>(fields: &'a Fields, key: &str) -> BuiltinResult<&'a Json> {
    fields
        .get(key)
        .ok_or_else(|| invalid(format!("missing {key}")))
}

fn text<'a>(value: &'a Json, key: &str) -> BuiltinResult<&'a str> {
    value
        .as_str()
        .ok_or_else(|| invalid(format!("{key} must be text")))
}

fn allow(fields: &Fields, keys: &[&str], where_: &str) -> BuiltinResult<()> {
    if let Some(key) = fields.keys().find(|key| !keys.contains(&key.as_str())) {
        return Err(unsupported(format!(
            "{where_} option '{key}' is outside this profile"
        )));
    }
    Ok(())
}

fn name(fields: &Fields) -> BuiltinResult<&str> {
    let name = text(field(fields, "name")?, "name")?;
    if name.is_empty() || name.len() > 128 || name.chars().any(|ch| ch == '/' || ch.is_control()) {
        return Err(invalid(
            "layer names must be nonempty, bounded, and cannot contain '/'",
        ));
    }
    Ok(name)
}

fn dimension(value: &Json, field: &str) -> BuiltinResult<usize> {
    value
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| (1..=MAX_DIMENSION).contains(value))
        .ok_or_else(|| {
            invalid(format!(
                "{field} must be a positive integer of at most {MAX_DIMENSION}"
            ))
        })
}

fn version(value: &Json) -> BuiltinResult<()> {
    let exact = text(value, "keras_version")?;
    let mut parts = exact.strip_suffix("-tf").unwrap_or(exact).split('.');
    let version = (parts.next(), parts.next(), parts.next(), parts.next());
    let admitted = match version {
        (Some("2"), Some(minor), Some(patch), None) => {
            let (minor, patch) = (minor.parse::<u32>().ok(), patch.parse::<u32>().ok());
            matches!((minor, patch), (Some(2 | 3), Some(_)) | (Some(4), Some(0)))
        }
        _ => false,
    };
    if admitted {
        Ok(())
    } else {
        Err(unsupported(format!(
            "Keras version '{exact}' is outside legacy 2.2–2.4.0 JSON"
        )))
    }
}

fn input_geometry(
    shape: Option<&Json>,
    supplied: Option<ImageInputSize>,
) -> BuiltinResult<Geometry> {
    let supplied = supplied.map(|size| [size.height, size.width, size.channels]);
    let Some(shape) = shape.filter(|value| !value.is_null()) else {
        return supplied.map(Geometry::Image).ok_or_else(|| {
            unsupported("unknown input shape; an image can be specified with ImageInputSize")
        });
    };
    let dims = array(shape, "batch_input_shape")?;
    if dims.first() != Some(&Json::Null) {
        return Err(unsupported(
            "only an unspecified batch dimension is supported",
        ));
    }
    match &dims[1..] {
        [features] => Ok(Geometry::Feature(dimension(
            features,
            "input feature count",
        )?)),
        [height, width, channels] => {
            let mut known = [0; 3];
            for (index, value) in [height, width, channels].into_iter().enumerate() {
                known[index] = if value.is_null() {
                    supplied.ok_or_else(|| {
                        unsupported("dynamic image dimensions require ImageInputSize")
                    })?[index]
                } else {
                    dimension(value, "image dimension")?
                };
            }
            if [height, width, channels]
                .iter()
                .any(|value| value.is_null())
                && supplied.is_some_and(|extent| extent != known)
            {
                return Err(invalid(
                    "ImageInputSize conflicts with declared image dimensions",
                ));
            }
            image_feature_count(known)?;
            Ok(Geometry::Image(known))
        }
        _ => Err(unsupported(
            "expected a feature vector or channels-last 2-D image",
        )),
    }
}

fn image_feature_count(extents: [usize; 3]) -> BuiltinResult<usize> {
    extents
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .filter(|elements| (1..=MAX_DIMENSION).contains(elements))
        .ok_or_else(|| invalid("image geometry exceeds the admitted element limit"))
}

fn port(value: &Json, inbound: bool) -> BuiltinResult<&str> {
    let coordinates = array(value, "tensor endpoint")?;
    let (name, node, tensor) = match coordinates {
        [name, node, tensor] => (name, node, tensor),
        [name, node, tensor, args] if inbound && args.as_object().is_some_and(Fields::is_empty) => {
            (name, node, tensor)
        }
        _ => {
            return Err(unsupported(
                "node arguments and nonstandard tensor endpoints are unsupported",
            ))
        }
    };
    if node.as_u64() != Some(0) || tensor.as_u64() != Some(0) {
        return Err(unsupported(
            "shared calls and additional tensor ports are unsupported",
        ));
    }
    text(name, "tensor producer")
}

fn endpoint<'a>(fields: &'a Fields, key: &str) -> BuiltinResult<&'a str> {
    let [value] = array(field(fields, key)?, key)? else {
        return Err(unsupported(
            "Model requires exactly one input and one output",
        ));
    };
    port(value, false)
}

fn input_calls(layer: &Fields) -> BuiltinResult<Vec<&str>> {
    let [call] = array(field(layer, "inbound_nodes")?, "inbound_nodes")? else {
        return Err(unsupported(
            "each non-input Model layer must be called exactly once",
        ));
    };
    let values = array(call, "inbound call")?;
    if !(1..=32).contains(&values.len()) {
        return Err(unsupported(
            "a Model call requires one through 32 tensor inputs",
        ));
    }
    values.iter().map(|value| port(value, true)).collect()
}

fn initializer(value: Option<&Json>, default: &'static str) -> BuiltinResult<&'static str> {
    let Some(value) = value else {
        return Ok(default);
    };
    let class = if let Some(text) = value.as_str() {
        text
    } else {
        let value = object(value, "initializer")?;
        allow(value, &["class_name", "config"], "initializer")?;
        let class = text(field(value, "class_name")?, "initializer class")?;
        let config = object(field(value, "config")?, "initializer config")?;
        match class {
            "VarianceScaling" => {
                allow(
                    config,
                    &["scale", "mode", "distribution", "seed"],
                    "VarianceScaling",
                )?;
                if field(config, "scale")?.as_f64() == Some(1.0)
                    && field(config, "mode")?.as_str() == Some("fan_avg")
                    && field(config, "distribution")?.as_str() == Some("uniform")
                    && config.get("seed").is_none_or(Json::is_null)
                {
                    return Ok("glorot");
                }
                return Err(unsupported(
                    "custom VarianceScaling initializers are unsupported",
                ));
            }
            "GlorotUniform" => {
                allow(config, &["seed"], "GlorotUniform")?;
                if config.get("seed").is_some_and(|value| !value.is_null()) {
                    return Err(unsupported("seeded Keras initializers are unsupported"));
                }
            }
            _ if !config.is_empty() => {
                return Err(unsupported("custom Keras initializers are unsupported"))
            }
            _ => {}
        }
        class
    };
    match class {
        "glorot_uniform" | "GlorotUniform" => Ok("glorot"),
        "zeros" | "Zeros" => Ok("zeros"),
        "ones" | "Ones" => Ok("ones"),
        _ => Err(unsupported(format!("initializer '{class}' is unsupported"))),
    }
}

impl Activation {
    /// The suffix MATLAB gives a layer split from an inline activation.
    fn suffix(self) -> &'static str {
        match self {
            Activation::Linear => "linear",
            Activation::Relu => "relu",
            Activation::Elu(_) => "elu",
            Activation::Softmax => "softmax",
        }
    }
}

fn activation(value: &str) -> BuiltinResult<Activation> {
    match value {
        "linear" => Ok(Activation::Linear),
        "relu" => Ok(Activation::Relu),
        "elu" => Ok(Activation::Elu(1.0)),
        "softmax" => Ok(Activation::Softmax),
        _ => Err(unsupported(format!("activation '{value}' is unsupported"))),
    }
}

const COMMON: &[&str] = &["name", "trainable", "dtype", "batch_input_shape"];

fn layer_fields(config: &Fields, keys: &[&str], class: &str) -> BuiltinResult<()> {
    if let Some(key) = config
        .keys()
        .find(|key| !COMMON.contains(&key.as_str()) && !keys.contains(&key.as_str()))
    {
        return Err(unsupported(format!(
            "{class} option '{key}' is unsupported"
        )));
    }
    if config.get("dtype").is_some_and(|value| {
        !value.is_null() && !matches!(value.as_str(), Some("float32" | "float64"))
    }) {
        return Err(unsupported(
            "only real float32 or float64 Keras layer metadata is supported",
        ));
    }
    if config
        .get("trainable")
        .is_some_and(|value| value.as_bool().is_none())
    {
        return Err(invalid("trainable must be logical"));
    }
    Ok(())
}

fn none_present(config: &Fields, fields: &[&str]) -> bool {
    fields
        .iter()
        .all(|key| config.get(*key).is_none_or(Json::is_null))
}

fn numeric(config: &Fields, key: &str, default: f64) -> BuiltinResult<f64> {
    config.get(key).map_or(Ok(default), |value| {
        value
            .as_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| invalid(format!("{key} must be finite numeric data")))
    })
}

fn layer_record(layer: &Json, model: bool) -> BuiltinResult<(&Fields, &Fields)> {
    let layer = object(layer, "layer")?;
    allow(
        layer,
        if model {
            &["class_name", "config", "name", "inbound_nodes"]
        } else {
            &["class_name", "config"]
        },
        "layer envelope",
    )?;
    Ok((layer, object(field(layer, "config")?, "layer config")?))
}

fn model_trainability(config: &Fields) -> BuiltinResult<()> {
    if config
        .get("trainable")
        .is_some_and(|value| value.as_bool() != Some(true))
    {
        return Err(unsupported("frozen model configuration is unsupported"));
    }
    Ok(())
}

fn charge(parameter_count: &mut usize, count: usize, class: &str) -> BuiltinResult<()> {
    *parameter_count = parameter_count
        .checked_add(count)
        .filter(|&total| total <= MAX_PARAMETERS)
        .ok_or_else(|| {
            invalid(format!(
                "{class} learnables exceed the admitted element limit"
            ))
        })?;
    Ok(())
}

fn inline_activation(config: &Fields) -> BuiltinResult<Option<Activation>> {
    let activation = match config.get("activation") {
        Some(value) => activation(text(value, "activation")?)?,
        None => Activation::Linear,
    };
    Ok((!matches!(activation, Activation::Linear)).then_some(activation))
}

const CONV_REGULARIZERS: &[&str] = &[
    "kernel_regularizer",
    "bias_regularizer",
    "activity_regularizer",
    "kernel_constraint",
    "bias_constraint",
];

fn translate(
    class: &str,
    config: &Fields,
    geometries: &[Geometry],
    branched: bool,
    parameter_count: &mut usize,
) -> BuiltinResult<(Op, Option<Activation>, Geometry)> {
    let geometry = geometries[0];
    let inputs = geometries.len();
    let admit = |keys| layer_fields(config, keys, class);
    let unchanged = |op| Ok((op, None, geometry));
    let image = |class: &str| match geometry {
        Geometry::Image(extents) => Ok(extents),
        Geometry::Feature(_) => Err(unsupported(format!("{class} requires a 2-D image input"))),
    };
    match class {
        "Dense" => {
            const REGULARIZERS: &[&str] = &[
                "kernel_regularizer",
                "bias_regularizer",
                "activity_regularizer",
                "kernel_constraint",
                "bias_constraint",
            ];
            admit(&[
                "units",
                "activation",
                "use_bias",
                "kernel_initializer",
                "bias_initializer",
                "kernel_regularizer",
                "bias_regularizer",
                "activity_regularizer",
                "kernel_constraint",
                "bias_constraint",
            ])?;
            if !none_present(config, REGULARIZERS)
                || config.get("trainable").and_then(Json::as_bool) == Some(false)
            {
                return Err(unsupported(
                    "frozen, regularized or constrained Dense is unsupported",
                ));
            }
            let has_bias = match config.get("use_bias") {
                Some(value) => value
                    .as_bool()
                    .ok_or_else(|| invalid("Dense use_bias must be logical"))?,
                None => true,
            };
            let Geometry::Feature(width) = geometry else {
                return Err(unsupported(
                    "Dense requires a vector feature input in this profile",
                ));
            };
            let units = dimension(field(config, "units")?, "Dense units")?;
            *parameter_count = width
                .checked_add(usize::from(has_bias))
                .and_then(|extent| extent.checked_mul(units))
                .and_then(|count| count.checked_add(*parameter_count))
                .filter(|&count| count <= MAX_PARAMETERS)
                .ok_or_else(|| invalid("Dense learnables exceed the admitted element limit"))?;
            let weights = initializer(config.get("kernel_initializer"), "glorot")?;
            let bias = has_bias
                .then(|| initializer(config.get("bias_initializer"), "zeros"))
                .transpose()?;
            if bias.is_some_and(|bias| !matches!(bias, "zeros" | "ones")) {
                return Err(unsupported(
                    "Dense Bias supports only zero or one initializers",
                ));
            }
            let activation = match config.get("activation") {
                Some(value) => activation(text(value, "activation")?)?,
                None => Activation::Linear,
            };
            Ok((
                Op::Dense {
                    inputs: width,
                    units,
                    weights,
                    bias,
                },
                (!matches!(activation, Activation::Linear)).then_some(activation),
                Geometry::Feature(units),
            ))
        }
        "Flatten" => {
            admit(&["data_format"])?;
            // The admitted image geometry describes NHWC. Both legacy Keras
            // producers serialize their resolved data format. Do not guess
            // it from shape or a local Keras configuration.
            if config.get("data_format").and_then(Json::as_str) != Some("channels_last") {
                return Err(unsupported("Flatten requires channels_last data_format"));
            }
            let Geometry::Image(extents) = geometry else {
                return Err(unsupported("Flatten requires a 2-D image input"));
            };
            let width = image_feature_count(extents)?;
            Ok((Op::FlattenImage, None, Geometry::Feature(width)))
        }
        "Activation" => {
            admit(&["activation"])?;
            let op = activation(text(field(config, "activation")?, "activation")?)?;
            if matches!(op, Activation::Softmax) && !matches!(geometry, Geometry::Feature(_)) {
                return Err(unsupported("spatial Keras Softmax is unsupported"));
            }
            unchanged(Op::Activation(op))
        }
        "ReLU" => {
            admit(&["max_value", "negative_slope", "threshold"])?;
            if !none_present(config, &["max_value"])
                || numeric(config, "negative_slope", 0.0)? != 0.0
                || numeric(config, "threshold", 0.0)? != 0.0
            {
                return Err(unsupported(
                    "clipped, leaky or thresholded ReLU is unsupported",
                ));
            }
            unchanged(Op::Activation(Activation::Relu))
        }
        "ELU" => {
            admit(&["alpha"])?;
            let alpha = numeric(config, "alpha", 1.0)?;
            if alpha <= 0.0 {
                return Err(unsupported("ELU requires positive alpha"));
            }
            unchanged(Op::Activation(Activation::Elu(alpha)))
        }
        "Softmax" => {
            admit(&["axis"])?;
            if !matches!(geometry, Geometry::Feature(_))
                || config
                    .get("axis")
                    .is_some_and(|value| !matches!(value.as_i64(), Some(-1 | 1)))
            {
                return Err(unsupported("Softmax must reduce the feature axis"));
            }
            unchanged(Op::Activation(Activation::Softmax))
        }
        "Dropout" if !branched => {
            admit(&["rate", "noise_shape", "seed"])?;
            let rate = numeric(config, "rate", -1.0)?;
            if !(0.0..1.0).contains(&rate) || !none_present(config, &["noise_shape", "seed"]) {
                return Err(unsupported(
                    "Dropout requires 0 <= rate < 1 and default noise shape and seed",
                ));
            }
            unchanged(Op::Dropout(rate))
        }
        "Add" if inputs >= 2 => {
            admit(&[])?;
            unchanged(Op::Add(inputs))
        }
        "Conv2D" => {
            admit(&[
                "filters",
                "kernel_size",
                "strides",
                "padding",
                "data_format",
                "dilation_rate",
                "groups",
                "activation",
                "use_bias",
                "kernel_initializer",
                "bias_initializer",
                "kernel_regularizer",
                "bias_regularizer",
                "activity_regularizer",
                "kernel_constraint",
                "bias_constraint",
            ])?;
            if !none_present(config, CONV_REGULARIZERS) {
                return Err(unsupported(
                    "regularized or constrained Conv2D is unsupported",
                ));
            }
            let has_bias = match config.get("use_bias") {
                Some(value) => value
                    .as_bool()
                    .ok_or_else(|| invalid("Conv2D use_bias must be logical"))?,
                None => true,
            };
            let weights = initializer(config.get("kernel_initializer"), "glorot")?;
            let bias = has_bias
                .then(|| initializer(config.get("bias_initializer"), "zeros"))
                .transpose()?;
            let (op, output, count) =
                spatial::conv2d(config, image("Conv2D")?, has_bias, weights, bias)?;
            charge(parameter_count, count, class)?;
            Ok((
                Op::Spatial(op),
                inline_activation(config)?,
                Geometry::Image(output),
            ))
        }
        "MaxPooling2D" | "AveragePooling2D" => {
            admit(&["pool_size", "strides", "padding", "data_format"])?;
            let (op, output) =
                spatial::pooling(config, image(class)?, class == "AveragePooling2D")?;
            Ok((Op::Spatial(op), None, Geometry::Image(output)))
        }
        "BatchNormalization" => {
            admit(&[
                "axis",
                "momentum",
                "epsilon",
                "center",
                "scale",
                "beta_initializer",
                "gamma_initializer",
                "moving_mean_initializer",
                "moving_variance_initializer",
                "beta_regularizer",
                "gamma_regularizer",
                "beta_constraint",
                "gamma_constraint",
            ])?;
            if !none_present(
                config,
                &[
                    "beta_regularizer",
                    "gamma_regularizer",
                    "beta_constraint",
                    "gamma_constraint",
                ],
            ) {
                return Err(unsupported(
                    "regularized or constrained BatchNormalization is unsupported",
                ));
            }
            let (channels, is_image) = match geometry {
                Geometry::Image([_, _, channels]) => (channels, true),
                Geometry::Feature(width) => (width, false),
            };
            charge(parameter_count, channels.saturating_mul(4), class)?;
            unchanged(Op::Spatial(spatial::batch_norm(
                config, channels, is_image,
            )?))
        }
        "PReLU" => {
            admit(&[
                "alpha_initializer",
                "alpha_regularizer",
                "alpha_constraint",
                "shared_axes",
            ])?;
            if !none_present(config, &["alpha_regularizer", "alpha_constraint"]) {
                return Err(unsupported(
                    "regularized or constrained PReLU is unsupported",
                ));
            }
            let (channels, is_image) = match geometry {
                Geometry::Image([_, _, channels]) => (channels, true),
                Geometry::Feature(width) => (width, false),
            };
            charge(parameter_count, channels, class)?;
            unchanged(Op::Spatial(spatial::prelu(config, channels, is_image)?))
        }
        "Concatenate" if inputs >= 2 => {
            admit(&["axis"])?;
            let axis = config.get("axis").map_or(Some(-1), Json::as_i64);
            let output = match geometry {
                Geometry::Feature(_) if matches!(axis, Some(-1 | 1)) => {
                    let mut width = 0usize;
                    for candidate in geometries {
                        let Geometry::Feature(w) = candidate else {
                            return Err(unsupported("Concatenate inputs must share a geometry"));
                        };
                        width = width
                            .checked_add(*w)
                            .ok_or_else(|| invalid("Concatenate width overflows"))?;
                    }
                    Geometry::Feature(width)
                }
                Geometry::Image([height, width, _]) if matches!(axis, Some(-1 | 3)) => {
                    let mut channels = 0usize;
                    for candidate in geometries {
                        let Geometry::Image([h, w, c]) = candidate else {
                            return Err(unsupported("Concatenate inputs must share a geometry"));
                        };
                        if (*h, *w) != (height, width) {
                            return Err(unsupported(
                                "Concatenate image inputs must share height and width",
                            ));
                        }
                        channels = channels
                            .checked_add(*c)
                            .ok_or_else(|| invalid("Concatenate channels overflow"))?;
                    }
                    Geometry::Image([height, width, channels])
                }
                _ => return Err(unsupported("Concatenate must join the channel (last) axis")),
            };
            Ok((
                Op::Spatial(spatial::SpatialOp::Concat(inputs)),
                None,
                output,
            ))
        }
        _ => Err(unsupported(format!(
            "Keras layer '{class}' is unsupported in this profile"
        ))),
    }
}

pub(super) fn admit(document: Json, options: Options) -> BuiltinResult<Plan> {
    let document = object(&document, "model")?;
    if let Some(value) = document.get("keras_version") {
        version(value)?;
    } else {
        return Err(unsupported(
            "untagged or modern Keras JSON is not a versioned legacy model",
        ));
    }
    allow(
        document,
        &["class_name", "config", "keras_version", "backend"],
        "model envelope",
    )?;
    if field(document, "backend")?.as_str() != Some("tensorflow") {
        return Err(unsupported(
            "the Keras model must use the TensorFlow backend",
        ));
    }
    let model = match text(field(document, "class_name")?, "model class")? {
        "Sequential" => false,
        "Model" => true,
        class => {
            return Err(unsupported(format!(
                "Keras model type '{class}' is unsupported"
            )))
        }
    };
    let config = field(document, "config")?;
    let (layers, build_shape, declared) = match config {
        Json::Array(layers) if !model => (layers.as_slice(), None, None),
        Json::Object(config) if model => {
            allow(
                config,
                &[
                    "name",
                    "layers",
                    "input_layers",
                    "output_layers",
                    "trainable",
                ],
                "Model",
            )?;
            model_trainability(config)?;
            (
                array(field(config, "layers")?, "layers")?,
                None,
                Some((
                    endpoint(config, "input_layers")?,
                    endpoint(config, "output_layers")?,
                )),
            )
        }
        Json::Object(config) => {
            allow(
                config,
                &["name", "layers", "build_input_shape", "trainable"],
                "Sequential",
            )?;
            model_trainability(config)?;
            (
                array(field(config, "layers")?, "layers")?,
                config.get("build_input_shape"),
                None,
            )
        }
        _ => return Err(invalid("invalid Keras model config")),
    };
    if layers.is_empty() || layers.len() > MAX_LAYERS {
        return Err(invalid(format!(
            "model requires one through {MAX_LAYERS} layers"
        )));
    }
    let mut used_names = BTreeSet::new();
    for source in layers {
        let (layer, config) = layer_record(source, model)?;
        let layer_name = name(config)?;
        if !used_names.insert(layer_name.to_owned()) {
            return Err(invalid(format!("duplicate layer name '{layer_name}'")));
        }
        if model && text(field(layer, "name")?, "graph layer name")? != layer_name {
            return Err(invalid("graph layer name differs from its config"));
        }
    }
    let (first, first_config) = layer_record(&layers[0], model)?;
    let explicit_input = field(first, "class_name")?.as_str() == Some("InputLayer");
    if model && !explicit_input {
        return Err(unsupported("Model requires one explicit first InputLayer"));
    }
    if explicit_input {
        layer_fields(first_config, &["sparse", "ragged"], "InputLayer")?;
        if ["sparse", "ragged"].into_iter().any(|option| {
            first_config
                .get(option)
                .is_some_and(|value| value.as_bool() != Some(false))
        }) {
            return Err(unsupported(
                "sparse and ragged InputLayer forms are unsupported",
            ));
        }
        if model && !array(field(first, "inbound_nodes")?, "InputLayer inbound_nodes")?.is_empty() {
            return Err(invalid("InputLayer cannot have an inbound call"));
        }
    }
    let explicit_shape = first_config
        .get("batch_input_shape")
        .filter(|shape| !shape.is_null());
    if let (Some(declared), Some(built)) =
        (explicit_shape, build_shape.filter(|shape| !shape.is_null()))
    {
        if declared != built {
            return Err(invalid(
                "Sequential build shape conflicts with the first layer",
            ));
        }
    }
    let input = input_geometry(explicit_shape.or(build_shape), options.size)?;
    if let Geometry::Image(extents) = input {
        image_feature_count(extents)?;
    }
    let input_name = if explicit_input {
        let name = name(first_config)?;
        if declared.is_some_and(|(input, _)| input != name) {
            return Err(invalid("Model input port does not refer to its InputLayer"));
        }
        name.to_owned()
    } else {
        unique_name(&mut used_names, format!("{}_input", name(first_config)?))?
    };
    let branched = model
        && layers.iter().skip(1).any(|value| {
            matches!(
                value.get("class_name").and_then(Json::as_str),
                Some("Add" | "Concatenate")
            )
        });
    let mut plan = Plan {
        nodes: vec![Node {
            name: input_name.clone(),
            op: Op::Input(input),
        }],
        edges: model.then(|| (Vec::new(), Vec::new())),
        source_names: used_names.clone(),
        output_features: None,
        last_source: String::new(),
    };
    let mut aliases = BTreeMap::from([(input_name.clone(), (input_name.clone(), input))]);
    let mut last = input_name;
    let mut geometry = input;
    let mut count = 0;
    let mut consumers = BTreeSet::new();
    for (index, raw) in layers.iter().enumerate().skip(usize::from(explicit_input)) {
        let (layer, config) = layer_record(raw, model)?;
        let node_name = name(config)?;
        let class = text(field(layer, "class_name")?, "layer class")?;
        if index > 0
            && config
                .get("batch_input_shape")
                .is_some_and(|value| !value.is_null())
        {
            return Err(unsupported(
                "only the first layer can declare the input shape",
            ));
        }
        let source_names = if model {
            input_calls(layer)?
        } else {
            vec![last.as_str()]
        };
        let sources = source_names
            .iter()
            .map(|name| {
                aliases
                    .get(*name)
                    .cloned()
                    .ok_or_else(|| invalid(format!("unknown or forward tensor producer '{name}'")))
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        let (_, input_geometry) = &sources[0];
        if sources.len() != 1
            && !(class == "Concatenate"
                || class == "Add"
                    && sources
                        .iter()
                        .all(|(_, candidate)| candidate == input_geometry))
        {
            return Err(unsupported(
                "Add requires inputs with identical geometries; other layers are unary",
            ));
        }
        let geometries: Vec<Geometry> = sources.iter().map(|(_, geometry)| *geometry).collect();
        let (op, activation, output) = translate(class, config, &geometries, branched, &mut count)?;
        if model {
            consumers.extend(source_names.into_iter().map(str::to_owned));
        }
        let published = if matches!(op, Op::Activation(Activation::Linear)) {
            sources[0].0.clone()
        } else {
            let ports = if let Op::Add(count) | Op::Spatial(spatial::SpatialOp::Concat(count)) = &op
            {
                ports::numbered_input_names(*count, FUNCTION)?
                    .into_iter()
                    .map(|port| format!("{node_name}/{port}"))
                    .collect()
            } else {
                vec![node_name.to_owned()]
            };
            plan.push(
                node_name.to_owned(),
                op,
                sources.iter().map(|(name, _)| name.clone()),
                ports,
            );
            if let Some(activation) = activation {
                let activation_name = unique_name(
                    &mut used_names,
                    format!("{node_name}_{}", activation.suffix()),
                )?;
                plan.push(
                    activation_name.clone(),
                    Op::Activation(activation),
                    [node_name.to_owned()].into_iter(),
                    vec![activation_name.clone()],
                );
                activation_name
            } else {
                node_name.to_owned()
            }
        };
        aliases.insert(node_name.to_owned(), (published, output));
        last = node_name.to_owned();
        geometry = output;
    }
    if let Some((_, output)) = declared {
        if output != last
            || aliases
                .keys()
                .any(|name| name.as_str() != output && !consumers.contains(name))
        {
            return Err(unsupported(
                "Model must have exactly one terminal output and no disconnected layers",
            ));
        }
    }
    if let Geometry::Feature(width) = geometry {
        plan.output_features = Some(width);
    }
    plan.last_source = last.clone();
    if let Some(output) = options.output {
        if !matches!(geometry, Geometry::Feature(_)) {
            return Err(unsupported("legacy output layers require a feature output"));
        }
        let output_name = unique_name(&mut used_names, output_layer_name(output, &last))?;
        let predecessor = aliases.get(&last).expect("last layer").0.clone();
        plan.push(
            output_name.clone(),
            Op::Output(output),
            [predecessor].into_iter(),
            vec![output_name],
        );
    }
    Ok(plan)
}

/// MATLAB names an appended output layer after the terminal Keras layer.
fn output_layer_name(output: Output, last: &str) -> String {
    match output {
        Output::Regression => format!("RegressionLayer_{last}"),
        _ => format!("ClassificationLayer_{last}"),
    }
}

fn unique_name(names: &mut BTreeSet<String>, name: String) -> BuiltinResult<String> {
    if names.insert(name.clone()) {
        return Ok(name);
    }
    Err(invalid(format!(
        "layer name '{name}' conflicts with a generated layer"
    )))
}

impl Plan {
    fn push(
        &mut self,
        name: String,
        op: Op,
        sources: impl Iterator<Item = String>,
        destinations: Vec<String>,
    ) {
        if let Some((src, dst)) = &mut self.edges {
            src.extend(sources);
            dst.extend(destinations);
        }
        self.nodes.push(Node { name, op });
    }

    pub(super) fn publish(self, runtime: Option<&RuntimeContext>) -> BuiltinResult<RootedValue> {
        self.publish_layers(runtime, None)
    }

    pub(super) fn publish_layers(
        self,
        runtime: Option<&RuntimeContext>,
        weights: Option<Weights>,
    ) -> BuiltinResult<RootedValue> {
        let layers = materialize(self.nodes, weights, FUNCTION)?;
        if let Some((sources, destinations)) = self.edges {
            let edges = topology::connection_rows(sources, destinations, FUNCTION)?;
            // A LayerGraph may end in a legacy output layer, which a branched
            // dlnetwork does not admit; validate it as an inference graph.
            let (_, dag) = topology::Topology::for_inference(&layers, Some(&edges), FUNCTION)?;
            parameters::view_layers_with_dag(&layers, dag.as_ref(), FUNCTION)?;
            let graph = layer_graph_from_layers(runtime, &layers, Some(&edges), FUNCTION)?;
            RootedValue::in_optional_context(graph, runtime)
        } else {
            parameters::view_layers(&layers, FUNCTION)?;
            layer_collection::layer_row(runtime, &layers, FUNCTION)
        }
    }

    pub(super) fn source_names(&self) -> &BTreeSet<String> {
        &self.source_names
    }

    /// Learnable slots per source layer that has any.
    pub(super) fn parameter_slots(&self) -> impl Iterator<Item = (&str, Vec<Slot>)> {
        self.nodes.iter().filter_map(|node| {
            let slots = node.op.slots();
            (!slots.is_empty()).then_some((node.name.as_str(), slots))
        })
    }

    pub(super) fn output_features(&self) -> Option<usize> {
        self.output_features
    }

    pub(super) fn publish_trained(
        self,
        runtime: Option<&RuntimeContext>,
        weights: Weights,
        output: Output,
        classes: Option<Value>,
    ) -> BuiltinResult<RootedValue> {
        use super::{invalid_for, NETWORK};
        let (name, connections) = {
            let name = output_layer_name(output, &self.last_source);
            if self.source_names.contains(&name) || self.nodes.iter().any(|node| node.name == name)
            {
                return Err(invalid_for(
                    NETWORK,
                    "output layer name conflicts with a source layer",
                ));
            }
            let connections = if let Some((mut sources, mut destinations)) = self.edges {
                sources.push(self.nodes.last().expect("model has an input").name.clone());
                destinations.push(name.clone());
                Some(topology::connection_rows(sources, destinations, NETWORK)?)
            } else {
                None
            };
            (name, connections)
        };
        let options = BTreeMap::from([(O::Name, Value::string(name))]);
        let mut layers = materialize(self.nodes, Some(weights), NETWORK)?;
        let (kind, label, fields) = match (output, classes) {
            (Output::Classification, Some(classes)) => (
                K::ClassificationOutput,
                "Classification Output",
                vec![("Classes", classes)],
            ),
            (Output::Regression, None) => (K::RegressionOutput, "Regression Output", vec![]),
            _ => return Err(invalid_for(NETWORK, "invalid pretrained output metadata")),
        };
        layers.push(layer_object(kind.class(), label, fields, options, NETWORK)?);
        let (layers, _roots) = super::super::construction::copy_layers_for_network(&layers)?;
        let class = if connections.is_some() {
            super::super::DAG_NETWORK_CLASS
        } else {
            super::super::SERIES_NETWORK_CLASS
        };
        let network = super::super::network_object_from_layer_graph(
            class,
            layers,
            connections,
            BTreeMap::new(),
            NETWORK,
        )?;
        if !matches!(&network, Value::Object(net) if net.property("Initialized") == Some(&Value::Bool(true)))
        {
            return Err(invalid_for(
                NETWORK,
                "checkpoint did not fill every learnable",
            ));
        }
        RootedValue::in_optional_context(network, runtime)
    }
}

fn materialize(
    nodes: Vec<Node>,
    mut weights: Option<Weights>,
    function: &'static str,
) -> BuiltinResult<Vec<Value>> {
    use super::invalid_for;
    let layers = nodes
        .into_iter()
        .map(|node| {
            let parameters = weights
                .as_mut()
                .and_then(|weights| weights.remove(&node.name));
            let has_learnables = !node.op.slots().is_empty();
            if weights.is_some() && has_learnables != parameters.is_some() {
                return Err(invalid_for(
                    function,
                    format!("checkpoint parameters disagree with layer '{}'", node.name),
                ));
            }
            node.publish(parameters, function)
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    if weights.is_some_and(|weights| !weights.is_empty()) {
        return Err(invalid_for(
            function,
            "checkpoint contains unbound parameters",
        ));
    }
    Ok(layers)
}

impl Op {
    fn slots(&self) -> Vec<Slot> {
        match self {
            Op::Dense {
                inputs,
                units,
                bias,
                ..
            } => {
                // Keras C order [input, output] and MATLAB column-major
                // [output, input] are the same word order.
                let mut slots = vec![Slot {
                    name: "kernel:0",
                    keras: vec![*inputs, *units],
                    shape: vec![*units, *inputs],
                    reorder: false,
                }];
                if bias.is_some() {
                    slots.push(Slot {
                        name: "bias:0",
                        keras: vec![*units],
                        shape: vec![*units, 1],
                        reorder: false,
                    });
                }
                slots
            }
            Op::Spatial(op) => op.slots(),
            _ => Vec::new(),
        }
    }
}

impl Node {
    fn publish(
        self,
        parameters: Option<Vec<Tensor>>,
        function: &'static str,
    ) -> BuiltinResult<Value> {
        let Self { name, op } = self;
        let mut options = BTreeMap::from([(O::Name, Value::string(name.clone()))]);
        let (kind, label, props) = match op {
            Op::Input(Geometry::Feature(width)) => {
                options.insert(O::Normalization, Value::string("none"));
                (
                    K::FeatureInput,
                    "Feature Input",
                    vec![("InputSize", Value::Num(width as f64))],
                )
            }
            Op::Input(Geometry::Image([height, width, channels])) => {
                options.insert(O::Normalization, Value::string("none"));
                return image_input::from_image_size(
                    &ImageInputSize {
                        height,
                        width,
                        channels,
                    },
                    vec![height as f64, width as f64, channels as f64],
                    options,
                    function,
                );
            }
            Op::Dense {
                units,
                weights,
                bias,
                ..
            } => {
                options.insert(O::WeightsInitializer, character_row(weights));
                if let Some(bias) = bias {
                    options.insert(O::BiasInitializer, character_row(bias));
                }
                let blank =
                    || crate::builtins::deep_learning::tensor_value(vec![], vec![0, 0], function);
                let has_bias = bias.is_some();
                let (weights, bias) = match parameters {
                    Some(values) if values.len() == 1 + usize::from(has_bias) => {
                        let mut values = values.into_iter().map(Value::Tensor);
                        let kernel = values.next().expect("kernel slot");
                        (kernel, values.next().map_or_else(blank, Ok)?)
                    }
                    Some(_) => {
                        return Err(super::invalid_for(
                            function,
                            "checkpoint Bias does not match Dense use_bias",
                        ))
                    }
                    None => {
                        let empty = blank()?;
                        (empty.clone(), empty)
                    }
                };
                options.insert(O::Weights, weights);
                options.insert(O::Bias, bias);
                return fully_connected_object_with_bias(units, options, has_bias, function);
            }
            Op::Activation(Activation::Relu) => (K::Relu, "ReLU", vec![]),
            Op::FlattenImage => (K::KerasFlattenCStyle, "Flatten", vec![]),
            Op::Activation(Activation::Elu(alpha)) => {
                (K::Elu, "ELU", vec![("Alpha", Value::Num(alpha))])
            }
            Op::Activation(Activation::Softmax) => (K::Softmax, "Softmax", vec![]),
            Op::Activation(Activation::Linear) => {
                unreachable!("linear activation aliases its producer")
            }
            Op::Dropout(rate) => (
                K::Dropout,
                "Dropout",
                vec![("Probability", Value::Num(rate))],
            ),
            Op::Add(count) => {
                return addition_layer(count, &name, AdditionAccumulator::FirstInput, function)
            }
            Op::Spatial(op) => return op.publish(&name, parameters, function),
            Op::Output(Output::Classification) => (
                K::ClassificationOutput,
                "Classification Output",
                vec![("Classes", Value::string("auto"))],
            ),
            Op::Output(Output::Regression) => (K::RegressionOutput, "Regression Output", vec![]),
            Op::Output(Output::PixelClassification) => {
                return Err(unsupported("PixelClassification output is not supported"))
            }
        };
        layer_object(kind.class(), label, props, options, function)
    }
}
