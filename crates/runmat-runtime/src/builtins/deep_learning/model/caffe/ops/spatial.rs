//! Propagate known Caffe NCHW shapes; no layer or checkpoint is published here.

use super::{error, unsupported, ImageShape, Op, Result};
use crate::builtins::deep_learning::model::execution::host::pooling::spatial as pool;

impl Op {
    pub(in crate::builtins::deep_learning::model::caffe) fn image_output(
        &self,
        input: ImageShape,
        at: usize,
    ) -> Result<Option<ImageShape>> {
        let ImageShape([batch, channels, height, width]) = input;
        let (output_channels, spatial) = match *self {
            Self::Convolution {
                outputs,
                kernel,
                stride,
                pad,
                dilation,
                groups,
                ..
            } => {
                if !channels.is_multiple_of(groups) {
                    return Err(error(
                        at,
                        "Convolution input channels must be divisible by group",
                    ));
                }
                let geometry = |axis, input| {
                    convolution_extent(
                        input,
                        kernel[axis],
                        stride[axis],
                        pad[axis],
                        dilation[axis],
                        at,
                    )
                };
                (outputs, [geometry(0, height)?, geometry(1, width)?])
            }
            Self::Pooling {
                average,
                kernel,
                stride,
                pad,
            } => {
                let kernel = kernel.unwrap_or([height, width]);
                let spatial = pool::Spec::ceil_clipped(kernel, stride, pad, average)
                    .output_spatial([height, width])
                    .map_err(|source| match source {
                        pool::Error::Invalid(message) => error(at, message),
                        pool::Error::Unsupported(message) => unsupported(at, message),
                        pool::Error::Storage(_) => {
                            unreachable!("pool geometry allocates no storage")
                        }
                    })?;
                (channels, spatial)
            }
            Self::Relu { .. } | Self::Dropout { .. } | Self::Softmax { .. } => {
                return Ok(Some(input));
            }
            _ => return Ok(None),
        };
        let shape = [batch, output_channels, spatial[0], spatial[1]];
        if shape
            .iter()
            .try_fold(1i32, |count, &extent| {
                count.checked_mul(i32::try_from(extent).ok()?)
            })
            .is_none()
        {
            return Err(error(
                at,
                "Caffe spatial output exceeds its signed blob extent",
            ));
        }
        Ok(Some(ImageShape(shape)))
    }
}

fn signed(inputs: [usize; 4], at: usize) -> Result<[i32; 4]> {
    let mut dims = [0; 4];
    for (out, value) in dims.iter_mut().zip(inputs) {
        *out = i32::try_from(value)
            .map_err(|_| error(at, "Caffe spatial dimensions must fit signed int32"))?;
    }
    Ok(dims)
}

fn padded(input: i32, pad: i32, at: usize) -> Result<i32> {
    pad.checked_mul(2)
        .and_then(|padding| input.checked_add(padding))
        .ok_or_else(|| error(at, "Caffe padded spatial extent overflows"))
}

fn convolution_extent(
    input: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
    at: usize,
) -> Result<usize> {
    let [input, kernel, stride, pad] = signed([input, kernel, stride, pad], at)?;
    let dilation = i32::try_from(dilation)
        .map_err(|_| error(at, "Caffe convolution dilation must fit signed int32"))?;
    let effective = (kernel - 1)
        .checked_mul(dilation)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| error(at, "Caffe dilated kernel extent overflows"))?;
    let padded = padded(input, pad, at)?;
    if padded < effective {
        return Err(unsupported(
            at,
            "Convolution kernel exceeds the padded input",
        ));
    }
    Ok(((padded - effective) / stride + 1) as usize)
}
