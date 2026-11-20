//! Typed controls for the admitted deployment operators; this is not an executor.
use super::text::{error, unsupported, FieldValue, Message, Result};

mod spatial;

#[derive(Debug, PartialEq)]
pub(super) enum Op {
    Input {
        shapes: Vec<Option<ImageShape>>,
    },
    Convolution {
        outputs: usize,
        kernel: [usize; 2],
        stride: [usize; 2],
        pad: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
        bias: bool,
    },
    Pooling {
        average: bool,
        kernel: Option<[usize; 2]>,
        stride: [usize; 2],
        pad: [usize; 2],
    },
    InnerProduct {
        outputs: usize,
        bias: bool,
        transpose: bool,
        axis: i32,
    },
    Relu {
        negative_slope: f32,
    },
    Dropout {
        probability: f32,
    },
    Softmax {
        axis: i32,
    },
    Concat {
        axis: i32,
    },
    Sum {
        coefficients: Vec<f32>,
    },
}

impl std::fmt::Display for Op {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input { shapes } => write!(f, "Input with {} outputs", shapes.len()),
            Self::Convolution { outputs, kernel, stride, pad, dilation, groups, bias } => write!(
                f, "Convolution with {outputs} outputs, kernel {kernel:?}, stride {stride:?}, padding {pad:?}, dilation {dilation:?}, {groups} groups, bias={bias}"
            ),
            Self::Pooling { average, kernel, stride, pad } => write!(
                f, "{} Pooling with kernel {kernel:?}, stride {stride:?}, padding {pad:?}",
                if *average { "average" } else { "maximum" }
            ),
            Self::InnerProduct { outputs, bias, transpose, axis } => write!(
                f, "InnerProduct with {outputs} outputs, bias={bias}, transpose={transpose}, axis={axis}"
            ),
            Self::Relu { negative_slope } => write!(f, "ReLU with negative_slope={negative_slope}"),
            Self::Dropout { probability } => write!(f, "Dropout with ratio {probability}"),
            Self::Softmax { axis } => write!(f, "Softmax with axis={axis}"),
            Self::Concat { axis } => write!(f, "Concat with axis={axis}"),
            Self::Sum { coefficients } => write!(f, "Eltwise sum with coefficients {coefficients:?}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ImageShape(pub [usize; 4]); // N, C, H, W

pub(super) fn shape(value: &FieldValue<'_>, at: usize) -> Result<ImageShape> {
    let message = value.message(at)?;
    message.only(&["dim"])?;
    let dims = message
        .repeated("dim")
        .map(|dim| extent(dim, message.at, false));
    nchw(dims, message.at)
}

pub(super) fn nchw(
    values: impl IntoIterator<Item = Result<usize>>,
    at: usize,
) -> Result<ImageShape> {
    let mut values = values.into_iter();
    let mut dims = [0; 4];
    for dim in &mut dims {
        *dim = values
            .next()
            .ok_or_else(|| error(at, "expected four NCHW image dimensions"))??;
    }
    if values.next().is_some() {
        return Err(error(at, "expected four NCHW image dimensions"));
    }
    dims.iter()
        .try_fold(1usize, |count, &extent| count.checked_mul(extent))
        .ok_or_else(|| error(at, "NCHW image extent overflows addressable storage"))?;
    Ok(ImageShape(dims))
}

pub(super) fn extent(value: &FieldValue<'_>, at: usize, zero: bool) -> Result<usize> {
    u32::try_from(value.integer(at)?)
        .ok()
        .filter(|&n| zero || n > 0)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| {
            error(
                at,
                "image/parameter extent is outside the supported uint32 range",
            )
        })
}

fn optional<'a, T>(
    message: &Message<'a>,
    key: &str,
    parse: impl FnOnce(&FieldValue<'a>, usize) -> Result<T>,
) -> Result<Option<T>> {
    message
        .one(key)?
        .map(|value| parse(value, message.at))
        .transpose()
}

fn axis(value: &FieldValue<'_>, at: usize) -> Result<i32> {
    i32::try_from(value.integer(at)?).map_err(|_| error(at, "axis exceeds the signed int32 range"))
}

fn boolean(value: &FieldValue<'_>, at: usize) -> Result<bool> {
    match value.atom(at)? {
        "true" | "t" | "1" | "True" => Ok(true),
        "false" | "f" | "0" | "False" => Ok(false),
        _ => Err(error(at, "expected a protobuf boolean")),
    }
}

fn finite(value: &FieldValue<'_>, at: usize) -> Result<f32> {
    let atom = value.atom(at)?;
    let unsigned = atom.strip_prefix(['+', '-']).unwrap_or(atom);
    if unsigned.starts_with("0x")
        || unsigned.starts_with("0X")
        || unsigned.len() > 1
            && unsigned.starts_with('0')
            && unsigned.bytes().all(|b| b.is_ascii_digit())
    {
        let integer = value.integer(at)?;
        return Ok(if integer == 0 && atom.starts_with('-') {
            -0.0
        } else {
            integer as f32
        });
    }
    atom.strip_suffix(['f', 'F'])
        .unwrap_or(atom)
        .parse::<f32>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| error(at, "expected a finite single-precision number"))
}

fn spatial(
    message: &Message<'_>,
    names: [&str; 3],
    default: Option<[usize; 2]>,
    allow_zero: bool,
    repeated: bool,
) -> Result<Option<[usize; 2]>> {
    let [key, height, width] = names;
    let parse = |value: &FieldValue<'_>, at| extent(value, at, allow_zero);
    let height = optional(message, height, parse)?;
    let width = optional(message, width, parse)?;
    let (first, second) = if repeated {
        let mut fields = message.repeated(key);
        let first = fields.next();
        let second = fields.next();
        if fields.next().is_some() {
            return Err(error(message.at, "expected one or two spatial extents"));
        }
        (first, second)
    } else {
        (message.one(key)?, None)
    };
    let first = first.map(|value| parse(value, message.at)).transpose()?;
    let second = second.map(|value| parse(value, message.at)).transpose()?;
    match (first, second, height, width) {
        (None, None, None, None) => Ok(default),
        (None, None, Some(h), Some(w)) => Ok(Some([h, w])),
        (Some(h), w, None, None) => Ok(Some([h, w.unwrap_or(h)])),
        _ => Err(error(
            message.at,
            "incomplete or conflicting spatial extents",
        )),
    }
}

pub(super) fn operation(
    layer: &Message<'_>,
    name: &str,
    bottoms: usize,
    tops: usize,
) -> Result<Op> {
    let settings = match name {
        "Input" => "input_param",
        "Convolution" => "convolution_param",
        "Pooling" => "pooling_param",
        "InnerProduct" => "inner_product_param",
        "ReLU" => "relu_param",
        "Dropout" => "dropout_param",
        "Softmax" => "softmax_param",
        "Concat" => "concat_param",
        "Eltwise" => "eltwise_param",
        _ => return Err(unsupported(layer.at, "unsupported active Caffe layer type")),
    };
    layer.only(&[
        "name", "type", "bottom", "top", "include", "exclude", "phase", settings,
    ])?;
    if match name {
        "Input" => bottoms != 0 || tops == 0,
        "Concat" | "Eltwise" => bottoms < 2 || tops != 1,
        _ => bottoms != 1 || tops != 1,
    } {
        return Err(unsupported(
            layer.at,
            "layer input/output count is unsupported",
        ));
    }
    let defaults = super::text::empty_message(layer.at);
    let config = layer
        .one(settings)?
        .map(|value| value.message(layer.at))
        .transpose()?
        .unwrap_or(&defaults);
    let at = config.at;
    Ok(match name {
        "Input" => {
            config.only(&["shape"])?;
            let mut shapes = Vec::with_capacity(tops);
            for value in config.repeated("shape") {
                if shapes.len() == tops {
                    return Err(error(at, "too many shapes for input layer outputs"));
                }
                shapes.push(Some(shape(value, at)?));
            }
            if shapes.is_empty() || shapes.len() == 1 {
                shapes.resize(tops, shapes.first().copied().flatten());
            } else if shapes.len() != tops {
                return Err(error(at, "input layer shapes do not match its outputs"));
            }
            Op::Input { shapes }
        }
        "Convolution" => {
            config.only(&[
                "num_output",
                "kernel_size",
                "kernel_h",
                "kernel_w",
                "stride",
                "stride_h",
                "stride_w",
                "pad",
                "pad_h",
                "pad_w",
                "dilation",
                "group",
                "bias_term",
                "axis",
            ])?;
            let parse = |value: &FieldValue<'_>, at| extent(value, at, false);
            let outputs = optional(config, "num_output", parse)?
                .ok_or_else(|| error(at, "Convolution requires num_output"))?;
            let groups = optional(config, "group", parse)?.unwrap_or(1);
            if outputs % groups != 0 {
                return Err(error(
                    at,
                    "Convolution output count must be divisible by group",
                ));
            }
            if !matches!(optional(config, "axis", axis)?.unwrap_or(1), 1 | -3) {
                return Err(unsupported(
                    at,
                    "Convolution requires the NCHW channel axis",
                ));
            }
            Op::Convolution {
                outputs,
                groups,
                kernel: spatial(
                    config,
                    ["kernel_size", "kernel_h", "kernel_w"],
                    None,
                    false,
                    true,
                )?
                .ok_or_else(|| error(at, "Convolution requires a kernel size"))?,
                stride: spatial(
                    config,
                    ["stride", "stride_h", "stride_w"],
                    Some([1; 2]),
                    false,
                    true,
                )?
                .expect("default"),
                pad: spatial(config, ["pad", "pad_h", "pad_w"], Some([0; 2]), true, true)?
                    .expect("default"),
                dilation: spatial(config, ["dilation", "", ""], Some([1; 2]), false, true)?
                    .expect("default"),
                bias: optional(config, "bias_term", boolean)?.unwrap_or(true),
            }
        }
        "Pooling" => {
            config.only(&[
                "pool",
                "kernel_size",
                "kernel_h",
                "kernel_w",
                "stride",
                "stride_h",
                "stride_w",
                "pad",
                "pad_h",
                "pad_w",
                "global_pooling",
            ])?;
            let average = match optional(config, "pool", FieldValue::atom)?.unwrap_or("MAX") {
                "MAX" | "0" => false,
                "AVE" | "1" => true,
                _ => {
                    return Err(unsupported(
                        at,
                        "only maximum and average Pooling are supported",
                    ))
                }
            };
            let global = optional(config, "global_pooling", boolean)?.unwrap_or(false);
            let kernel = spatial(
                config,
                ["kernel_size", "kernel_h", "kernel_w"],
                None,
                false,
                false,
            )?;
            let stride = spatial(
                config,
                ["stride", "stride_h", "stride_w"],
                Some([1; 2]),
                false,
                false,
            )?
            .expect("default");
            let pad = spatial(config, ["pad", "pad_h", "pad_w"], Some([0; 2]), true, false)?
                .expect("default");
            if global == kernel.is_some() || global && (stride != [1; 2] || pad != [0; 2]) {
                return Err(error(
                    at,
                    "Pooling requires either a local kernel or valid global pooling geometry",
                ));
            }
            if kernel.is_some_and(|[height, width]| pad[0] >= height || pad[1] >= width) {
                return Err(error(at, "Pooling padding must be smaller than its kernel"));
            }
            Op::Pooling {
                average,
                kernel,
                stride,
                pad,
            }
        }
        "InnerProduct" => {
            config.only(&["num_output", "bias_term", "transpose", "axis"])?;
            Op::InnerProduct {
                outputs: optional(config, "num_output", |value, at| extent(value, at, false))?
                    .ok_or_else(|| error(at, "InnerProduct requires num_output"))?,
                bias: optional(config, "bias_term", boolean)?.unwrap_or(true),
                transpose: optional(config, "transpose", boolean)?.unwrap_or(false),
                axis: optional(config, "axis", axis)?.unwrap_or(1),
            }
        }
        "ReLU" => {
            config.only(&["negative_slope"])?;
            Op::Relu {
                negative_slope: optional(config, "negative_slope", finite)?.unwrap_or(0.0),
            }
        }
        "Dropout" => {
            config.only(&["dropout_ratio"])?;
            let probability = optional(config, "dropout_ratio", finite)?.unwrap_or(0.5);
            if !(0.0..1.0).contains(&probability) {
                return Err(error(at, "Dropout ratio must be in [0, 1)"));
            }
            Op::Dropout { probability }
        }
        "Softmax" => {
            config.only(&["axis"])?;
            Op::Softmax {
                axis: optional(config, "axis", axis)?.unwrap_or(1),
            }
        }
        "Concat" => {
            config.only(&["axis", "concat_dim"])?;
            let axis_value = optional(config, "axis", axis)?;
            let legacy = optional(config, "concat_dim", axis)?;
            if axis_value.is_some() && legacy.is_some() || legacy.is_some_and(|axis| axis < 0) {
                return Err(error(at, "invalid or conflicting Concat axes"));
            }
            Op::Concat {
                axis: axis_value.or(legacy).unwrap_or(1),
            }
        }
        "Eltwise" => {
            config.only(&["operation", "coeff"])?;
            if !matches!(
                optional(config, "operation", FieldValue::atom)?,
                None | Some("SUM" | "1")
            ) {
                return Err(unsupported(at, "only Eltwise SUM is supported"));
            }
            let mut coefficients = Vec::with_capacity(bottoms);
            for value in config.repeated("coeff") {
                if coefficients.len() == bottoms {
                    return Err(error(at, "too many Eltwise coefficients"));
                }
                coefficients.push(finite(value, at)?);
            }
            if coefficients.is_empty() {
                coefficients.resize(bottoms, 1.0);
            } else if coefficients.len() != bottoms {
                return Err(error(
                    at,
                    "Eltwise coefficient count differs from its inputs",
                ));
            }
            Op::Sum { coefficients }
        }
        _ => unreachable!("typed layer kind"),
    })
}
