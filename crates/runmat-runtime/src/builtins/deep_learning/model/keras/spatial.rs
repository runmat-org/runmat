//! Keras Conv2D, pooling, BatchNormalization and Concatenate admission and
//! publication as canonical RunMat layers (channels_last data only).
use std::collections::BTreeMap;

use runmat_builtins::{DeepLearningLayerKind as K, DeepLearningLayerOption as O};
use runmat_value::{Tensor, Value};
use serde_json::{Map, Value as Json};

use super::super::execution::host::{conv::spatial as conv, pooling::spatial as pool};
use super::{invalid, unsupported, BuiltinResult};
use crate::builtins::deep_learning::{
    layer_helpers::character_row,
    layer_object,
    layers::spatial::{convolution_2d_with, pooling_2d},
};

type Fields = Map<String, Json>;

/// One learnable slot as Keras stores it and as the RunMat layer holds it.
pub(super) struct Slot {
    pub(super) name: &'static str,
    /// Extents of the stored row-major (C-order) array.
    pub(super) keras: Vec<usize>,
    /// Extents of the canonical column-major tensor.
    pub(super) shape: Vec<usize>,
    /// True when the C-order words are reordered into the same extents in
    /// column-major order; false when the words are reused as they are.
    pub(super) reorder: bool,
}

pub(super) enum SpatialOp {
    Conv2D {
        spec: conv::Spec,
        channels: usize,
        weights: &'static str,
        bias: Option<&'static str>,
    },
    Pool(pool::Spec),
    BatchNorm {
        channels: usize,
        image: bool,
        epsilon: f64,
        momentum: f64,
        center: bool,
        scale: bool,
    },
    Concat(usize),
}

fn extents(config: &Fields, key: &str, default: Option<[usize; 2]>) -> BuiltinResult<[usize; 2]> {
    let value = match config.get(key) {
        None | Some(Json::Null) => {
            return default.ok_or_else(|| invalid(format!("{key} is required")));
        }
        Some(value) => value,
    };
    let one = |value: &Json| {
        value
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0 && n <= 65_536)
            .ok_or_else(|| invalid(format!("{key} must contain positive integers")))
    };
    match value {
        Json::Array(items) if items.len() == 2 => Ok([one(&items[0])?, one(&items[1])?]),
        Json::Array(_) => Err(unsupported(format!("{key} must have two elements"))),
        value => {
            let n = one(value)?;
            Ok([n, n])
        }
    }
}

fn channels_last(config: &Fields, class: &str) -> BuiltinResult<()> {
    match config.get("data_format").and_then(Json::as_str) {
        None | Some("channels_last") => Ok(()),
        _ => Err(unsupported(format!(
            "{class} requires channels_last data_format"
        ))),
    }
}

/// `padding` and, for 'same', TensorFlow's split: the extra row or column
/// goes after (bottom, right), as MATLAB's 'same' does. Returns the pad as
/// [top, bottom, left, right]. The layer publishes these sizes with
/// PaddingMode 'manual': the host plan runs explicit zero padding only.
fn padding(
    config: &Fields,
    spatial: [usize; 2],
    kernel: [usize; 2],
    stride: [usize; 2],
    dilation: [usize; 2],
    class: &str,
) -> BuiltinResult<[usize; 4]> {
    match config
        .get("padding")
        .and_then(Json::as_str)
        .unwrap_or("valid")
    {
        "valid" => Ok([0; 4]),
        "same" => {
            let mut pad = [0; 4];
            for axis in 0..2 {
                let output = spatial[axis].div_ceil(stride[axis]);
                let span = (kernel[axis] - 1) * dilation[axis] + 1;
                let total = ((output - 1) * stride[axis] + span).saturating_sub(spatial[axis]);
                pad[2 * axis] = total / 2;
                pad[2 * axis + 1] = total - total / 2;
            }
            Ok(pad)
        }
        other => Err(unsupported(format!(
            "{class} padding '{other}' is unsupported"
        ))),
    }
}

pub(super) fn conv2d(
    config: &Fields,
    image: [usize; 3],
    has_bias: bool,
    weights: &'static str,
    bias: Option<&'static str>,
) -> BuiltinResult<(SpatialOp, [usize; 3], usize)> {
    channels_last(config, "Conv2D")?;
    if config
        .get("groups")
        .is_some_and(|value| value.as_u64() != Some(1))
    {
        return Err(unsupported("grouped Keras Conv2D is unsupported"));
    }
    let [height, width, channels] = image;
    let filters = config
        .get("filters")
        .and_then(Json::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid("Conv2D filters must be a positive integer"))?;
    let kernel = extents(config, "kernel_size", None)?;
    let stride = extents(config, "strides", Some([1, 1]))?;
    let dilation = extents(config, "dilation_rate", Some([1, 1]))?;
    if stride != [1, 1] && dilation != [1, 1] {
        return Err(unsupported("Conv2D cannot combine strides and dilation"));
    }
    let pad = padding(config, [height, width], kernel, stride, dilation, "Conv2D")?;
    let spec = conv::Spec {
        kernel,
        stride,
        dilation,
        pad,
        filters,
        has_bias,
        groups: None,
    };
    let [out_h, out_w] = spec
        .output_spatial([height, width])
        .map_err(|error| invalid(format!("Conv2D: {error}")))?;
    let count = kernel[0]
        .checked_mul(kernel[1])
        .and_then(|n| n.checked_mul(channels))
        .and_then(|n| n.checked_mul(filters))
        .and_then(|n| n.checked_add(if has_bias { filters } else { 0 }))
        .ok_or_else(|| invalid("Conv2D learnables overflow"))?;
    Ok((
        SpatialOp::Conv2D {
            spec,
            channels,
            weights,
            bias,
        },
        [out_h, out_w, filters],
        count,
    ))
}

pub(super) fn pooling(
    config: &Fields,
    image: [usize; 3],
    average: bool,
) -> BuiltinResult<(SpatialOp, [usize; 3])> {
    let class = if average {
        "AveragePooling2D"
    } else {
        "MaxPooling2D"
    };
    channels_last(config, class)?;
    let [height, width, channels] = image;
    let kernel = extents(config, "pool_size", Some([2, 2]))?;
    let stride = extents(config, "strides", Some(kernel))?;
    let pad = padding(config, [height, width], kernel, stride, [1, 1], class)?;
    let spec = pool::Spec {
        kernel,
        stride,
        pad,
        // Keras average pooling divides by the in-bounds window size.
        policy: if average && pad != [0; 4] {
            pool::WindowPolicy::FullExcludePadding
        } else {
            pool::WindowPolicy::Full
        },
        reduction: if average {
            pool::Reduction::Average
        } else {
            pool::Reduction::Maximum
        },
    };
    let [out_h, out_w] = spec
        .output_spatial([height, width])
        .map_err(|error| invalid(format!("{class}: {error}")))?;
    Ok((SpatialOp::Pool(spec), [out_h, out_w, channels]))
}

pub(super) fn batch_norm(
    config: &Fields,
    channels: usize,
    image: bool,
) -> BuiltinResult<SpatialOp> {
    let axis = config.get("axis").map_or(Some(-1), |value| match value {
        Json::Array(items) if items.len() == 1 => items[0].as_i64(),
        value => value.as_i64(),
    });
    let last = if image { 3 } else { 1 };
    if !matches!(axis, Some(a) if a == -1 || a == last) {
        return Err(unsupported(
            "BatchNormalization must normalize the channel axis",
        ));
    }
    let number = |key: &str, default: f64| {
        config.get(key).map_or(Ok(default), |value| {
            value
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| invalid(format!("BatchNormalization {key} must be numeric")))
        })
    };
    let flag = |key: &str| {
        config.get(key).map_or(Ok(true), |value| {
            value
                .as_bool()
                .ok_or_else(|| invalid(format!("BatchNormalization {key} must be logical")))
        })
    };
    let epsilon = number("epsilon", 1e-3)?;
    if epsilon <= 0.0 {
        return Err(invalid("BatchNormalization epsilon must be positive"));
    }
    Ok(SpatialOp::BatchNorm {
        channels,
        image,
        epsilon,
        momentum: number("momentum", 0.99)?,
        center: flag("center")?,
        scale: flag("scale")?,
    })
}

impl SpatialOp {
    pub(super) fn slots(&self) -> Vec<Slot> {
        match self {
            SpatialOp::Conv2D { spec, channels, .. } => {
                let [kh, kw] = spec.kernel;
                let mut slots = vec![Slot {
                    name: "kernel:0",
                    keras: vec![kh, kw, *channels, spec.filters],
                    shape: vec![kh, kw, *channels, spec.filters],
                    reorder: true,
                }];
                if spec.has_bias {
                    slots.push(Slot {
                        name: "bias:0",
                        keras: vec![spec.filters],
                        shape: vec![1, 1, spec.filters],
                        reorder: false,
                    });
                }
                slots
            }
            SpatialOp::BatchNorm {
                channels,
                image,
                center,
                scale,
                ..
            } => {
                let shape = if *image {
                    vec![1, 1, *channels]
                } else {
                    vec![*channels, 1]
                };
                let vector = |name| Slot {
                    name,
                    keras: vec![*channels],
                    shape: shape.clone(),
                    reorder: false,
                };
                let mut slots = Vec::new();
                if *scale {
                    slots.push(vector("gamma:0"));
                }
                if *center {
                    slots.push(vector("beta:0"));
                }
                slots.push(vector("moving_mean:0"));
                slots.push(vector("moving_variance:0"));
                slots
            }
            SpatialOp::Pool(_) | SpatialOp::Concat(_) => Vec::new(),
        }
    }

    pub(super) fn publish(
        self,
        name: &str,
        parameters: Option<Vec<Tensor>>,
        function: &'static str,
    ) -> BuiltinResult<Value> {
        let empty = || crate::builtins::deep_learning::tensor_value(vec![], vec![0, 0], function);
        match self {
            SpatialOp::Conv2D {
                spec,
                channels,
                weights,
                bias,
            } => {
                let mut extra = BTreeMap::from([(O::WeightsInitializer, character_row(weights))]);
                if let Some(bias) = bias {
                    extra.insert(O::BiasInitializer, character_row(bias));
                }
                let (w, b) = match parameters {
                    Some(mut values) => {
                        let b = spec.has_bias.then(|| values.remove(1));
                        (Value::Tensor(values.remove(0)), b.map(Value::Tensor))
                    }
                    None => (empty()?, spec.has_bias.then(empty).transpose()?),
                };
                convolution_2d_with(spec, channels, name, w, b, extra, function)
            }
            SpatialOp::Pool(spec) => pooling_2d(spec, name, function),
            SpatialOp::BatchNorm {
                channels,
                image,
                epsilon,
                momentum,
                center,
                scale,
            } => {
                let shape = if image {
                    vec![1, 1, channels]
                } else {
                    vec![channels, 1]
                };
                let filled = |value: f64| {
                    Tensor::new(vec![value; channels], shape.clone())
                        .map(Value::Tensor)
                        .map_err(|error| invalid(format!("BatchNormalization: {error}")))
                };
                let (gamma, beta, mean, variance) = match parameters {
                    Some(values) => {
                        let mut values = values.into_iter().map(Value::Tensor);
                        let gamma = if scale { values.next() } else { None };
                        let beta = if center { values.next() } else { None };
                        let (Some(mean), Some(variance)) = (values.next(), values.next()) else {
                            return Err(invalid("BatchNormalization statistics are missing"));
                        };
                        (
                            gamma.map_or_else(|| filled(1.0), Ok)?,
                            beta.map_or_else(|| filled(0.0), Ok)?,
                            mean,
                            variance,
                        )
                    }
                    None => (
                        if scale { empty()? } else { filled(1.0)? },
                        if center { empty()? } else { filled(0.0)? },
                        empty()?,
                        empty()?,
                    ),
                };
                // Keras moving averages keep `momentum` of the old value;
                // MATLAB's decay weights the new batch value.
                let decay = 1.0 - momentum;
                layer_object(
                    K::BatchNormalization.class(),
                    "Batch Normalization",
                    vec![
                        ("NumChannels", Value::Num(channels as f64)),
                        ("TrainedMean", mean),
                        ("TrainedVariance", variance),
                        ("MeanDecay", Value::Num(decay)),
                        ("VarianceDecay", Value::Num(decay)),
                        ("Epsilon", Value::Num(epsilon)),
                        ("Offset", beta),
                        ("Scale", gamma),
                    ],
                    BTreeMap::from([(O::Name, Value::string(name))]),
                    function,
                )
            }
            SpatialOp::Concat(count) => {
                let properties =
                    crate::builtins::deep_learning::graph::addition_ports(count, function)?
                        .into_iter()
                        .collect::<Vec<_>>();
                layer_object(
                    K::DepthConcatenation.class(),
                    "Depth concatenation",
                    properties,
                    BTreeMap::from([(O::Name, Value::string(name))]),
                    function,
                )
            }
        }
    }
}
