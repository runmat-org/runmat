//! NHWC and HWIO admission for TensorFlow's canonical image-network route.
use runmat_value::NumericStorage;

use super::super::protobuf::ReadError;
use super::super::{
    execution::host::{conv::spatial::Spec, pooling::spatial as pool},
    input_spec::ImageInputSize,
};
use super::proto::{boolean, EndpointShape, Node, MAX_AXIS};
use ReadError::{Invalid, Unsupported};

type Result<T> = std::result::Result<T, ReadError>;

#[derive(Clone, Copy)]
pub(super) enum Geometry {
    Feature(usize),
    Image([usize; 3]),
}

impl Geometry {
    pub(super) fn input(
        endpoint: EndpointShape,
        placeholder: EndpointShape,
        override_size: Option<&ImageInputSize>,
    ) -> Result<Self> {
        match (endpoint, placeholder) {
            (EndpointShape::Feature(a), EndpointShape::Feature(b)) if a == b => {
                Ok(Self::Feature(a))
            }
            (EndpointShape::Image(a), EndpointShape::Image(b)) => {
                let mut shape = [None; 3];
                for axis in 0..3 {
                    if matches!((a[axis], b[axis]), (Some(a), Some(b)) if a != b) {
                        return Err(Invalid(
                            "TensorFlow Placeholder disagrees with the serving input",
                        ));
                    }
                    shape[axis] = a[axis].or(b[axis]);
                }
                if let [Some(h), Some(w), Some(c)] = shape {
                    return image([h, w, c]);
                }
                let Some(size) = override_size else {
                    return Err(Unsupported(
                        "TensorFlow input needs ImageInputSize to resolve unknown image extents",
                    ));
                };
                let dims = [size.height, size.width, size.channels];
                if !matches_image(shape, dims) {
                    return Err(Invalid(
                        "ImageInputSize disagrees with the declared TensorFlow input geometry",
                    ));
                }
                image(dims)
            }
            _ => Err(Invalid(
                "TensorFlow Placeholder disagrees with the serving input",
            )),
        }
    }

    pub(super) fn matches(self, declared: EndpointShape) -> bool {
        match (declared, self) {
            (EndpointShape::Feature(a), Self::Feature(b)) => a == b,
            (EndpointShape::Image(declared), Self::Image(actual)) => {
                matches_image(declared, actual)
            }
            _ => false,
        }
    }
}

fn matches_image(declared: [Option<usize>; 3], actual: [usize; 3]) -> bool {
    declared
        .into_iter()
        .zip(actual)
        .all(|(declared, actual)| declared.is_none_or(|declared| declared == actual))
}

fn image(shape: [usize; 3]) -> Result<Geometry> {
    if shape.into_iter().any(|dim| dim == 0 || dim > MAX_AXIS)
        || shape
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .is_none()
    {
        return Err(Invalid("TensorFlow image geometry exceeds its bound"));
    }
    Ok(Geometry::Image(shape))
}

pub(super) const CONV_ATTRIBUTES: &[&str] = &[
    "T",
    "strides",
    "padding",
    "explicit_paddings",
    "data_format",
    "dilations",
    "use_cudnn_on_gpu",
];
pub(super) const AVG_POOL_ATTRIBUTES: &[&str] =
    &["T", "ksize", "strides", "padding", "data_format"];

fn spatial_pair(values: &[i64]) -> Result<[usize; 2]> {
    match values {
        [1, h, w, 1] if (1..=MAX_AXIS as i64).contains(h) && (1..=MAX_AXIS as i64).contains(w) => {
            Ok([*h as usize, *w as usize])
        }
        _ => Err(Unsupported("TensorFlow spatial geometry requires positive bounded height/width and batch/channel entries equal to one")),
    }
}

fn require_nhwc(node: &Node<'_>) -> Result<()> {
    if node
        .attribute("data_format", 2)?
        .map(|value| value.bytes())
        .transpose()?
        .is_some_and(|value| value != b"NHWC")
    {
        return Err(Unsupported(
            "TensorFlow spatial operators require NHWC format",
        ));
    }
    Ok(())
}

fn required_pair(node: &Node<'_>, name: &str) -> Result<[usize; 2]> {
    spatial_pair(&node.integers(name)?.ok_or(Invalid(
        "TensorFlow spatial operator lacks required geometry",
    ))?)
}

pub(super) fn convolution(
    node: &Node<'_>,
    [height, width, channels]: [usize; 3],
    [kh, kw, inputs, filters]: [usize; 4],
) -> Result<(Spec, Geometry)> {
    if inputs != channels {
        return Err(Unsupported("TensorFlow Conv2D requires the kernel to span all input channels; groups are unsupported"));
    }
    require_nhwc(node)?;
    if node
        .integers("explicit_paddings")?
        .is_some_and(|value| !value.is_empty())
    {
        return Err(Unsupported(
            "TensorFlow Conv2D explicit paddings are unsupported",
        ));
    }
    // An implementation hint, not part of the spatial or numeric contract.
    if let Some(value) = node.attribute("use_cudnn_on_gpu", 5)? {
        boolean(value)?;
    }
    let stride = required_pair(node, "strides")?;
    let dilation = match node.integers("dilations")? {
        Some(values) => spatial_pair(&values)?,
        None => [1; 2],
    };
    let spec = Spec {
        kernel: [kh, kw],
        stride,
        dilation,
        pad: padding(node, [height, width], [kh, kw], stride, dilation)?,
        same: false,
        filters,
        has_bias: false,
        groups: None,
    };
    let [h, w] = spec
        .output_spatial([height, width])
        .map_err(|_| Invalid("invalid TensorFlow Conv2D output geometry"))?;
    Ok((spec, image([h, w, filters])?))
}

/// AvgPool (average excluding out-of-bounds samples) or MaxPool, the
/// semantics of MATLAB's averagePooling2dLayer (PaddingValue 'mean') and
/// maxPooling2dLayer that importTensorFlowNetwork publishes.
pub(super) fn pooling(
    node: &Node<'_>,
    [height, width, channels]: [usize; 3],
    average: bool,
) -> Result<(pool::Spec, Geometry)> {
    require_nhwc(node)?;
    let kernel = required_pair(node, "ksize")?;
    let stride = required_pair(node, "strides")?;
    let spec = pool::Spec {
        kernel,
        stride,
        pad: padding(node, [height, width], kernel, stride, [1; 2])?,
        same: false,
        reduction: if average {
            pool::Reduction::Average
        } else {
            pool::Reduction::Maximum
        },
        // TensorFlow's average excludes all out-of-bounds coordinates.
        policy: if average {
            pool::WindowPolicy::FullExcludePadding
        } else {
            pool::WindowPolicy::Full
        },
    };
    let [h, w] = spec
        .output_spatial([height, width])
        .map_err(|_| Invalid("invalid TensorFlow pooling output geometry"))?;
    Ok((spec, image([h, w, channels])?))
}

fn padding(
    node: &Node<'_>,
    input: [usize; 2],
    kernel: [usize; 2],
    stride: [usize; 2],
    dilation: [usize; 2],
) -> Result<[usize; 4]> {
    let mut pad = [0; 4];
    let padding = node
        .attribute("padding", 2)?
        .ok_or(Invalid("TensorFlow spatial operator has no padding mode"))?
        .bytes()?;
    match padding {
        b"VALID" => {}
        b"SAME" => {
            for (axis, input) in input.into_iter().enumerate() {
                let effective = (kernel[axis] - 1)
                    .checked_mul(dilation[axis])
                    .and_then(|value| value.checked_add(1))
                    .ok_or(Invalid("TensorFlow spatial kernel extent overflows"))?;
                let total = ((input - 1) / stride[axis] * stride[axis])
                    .checked_add(effective)
                    .ok_or(Invalid("TensorFlow padded extent overflows"))?
                    .saturating_sub(input);
                if total > MAX_AXIS {
                    return Err(Unsupported("TensorFlow padding exceeds its bound"));
                }
                // TensorFlow puts the odd extra cell on the trailing side.
                pad[axis * 2] = total / 2;
                pad[axis * 2 + 1] = total - total / 2;
            }
        }
        _ => {
            return Err(Unsupported(
                "TensorFlow spatial operators require VALID or SAME padding",
            ))
        }
    }
    Ok(pad)
}

/// Preserve source words while permuting row-major HWIO to column-major HWIO.
pub(super) fn hwio(data: &NumericStorage, shape: [usize; 4]) -> Result<NumericStorage> {
    fn permute<T: Copy>(
        data: &[T],
        [height, width, inputs, filters]: [usize; 4],
    ) -> Result<Vec<T>> {
        let total = [height, width, inputs, filters]
            .into_iter()
            .try_fold(1usize, usize::checked_mul);
        if total != Some(data.len()) {
            return Err(Invalid(
                "TensorFlow HWIO extent disagrees with its checkpoint or constant",
            ));
        }
        let mut weights = Vec::new();
        weights
            .try_reserve_exact(data.len())
            .map_err(|_| Invalid("cannot allocate TensorFlow HWIO weights"))?;
        for output in 0..filters {
            for input in 0..inputs {
                for w in 0..width {
                    for h in 0..height {
                        weights.push(data[((h * width + w) * inputs + input) * filters + output]);
                    }
                }
            }
        }
        Ok(weights)
    }
    match data {
        NumericStorage::F32(data) => permute(data, shape).map(NumericStorage::F32),
        NumericStorage::F64(data) => permute(data, shape).map(NumericStorage::F64),
        _ => Err(Invalid("TensorFlow HWIO weights must be single or double")),
    }
}
