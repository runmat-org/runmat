//! Propagate known Caffe NCHW shapes; no layer or checkpoint is published here.

use super::{error, unsupported, ImageShape, Op, Result};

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
                kernel,
                stride,
                pad,
                ..
            } => {
                let kernel = kernel.unwrap_or([height, width]);
                if kernel[0]
                    .checked_mul(kernel[1])
                    .and_then(|count| i32::try_from(count).ok())
                    .is_none()
                {
                    return Err(error(at, "Caffe pooling kernel area exceeds signed int32"));
                }
                let clipped = pad != [0; 2];
                let geometry = |axis, input| {
                    pooling_extent(input, kernel[axis], stride[axis], pad[axis], clipped, at)
                };
                (channels, [geometry(0, height)?, geometry(1, width)?])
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

fn pooling_extent(
    input: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    clipped: bool,
    at: usize,
) -> Result<usize> {
    let [input, kernel, stride, pad] = signed([input, kernel, stride, pad], at)?;
    let virtual_input = padded(input, pad, at)?;
    // Caffe 1.0 computes the quotient in single precision and rounds up.
    let windows = (((virtual_input - kernel) as f32 / stride as f32).ceil() as i32)
        .checked_add(1)
        .ok_or_else(|| error(at, "Caffe pooling window count overflows"))?;
    let last_start = |count: i32| {
        (count - 1)
            .checked_mul(stride)
            .ok_or_else(|| error(at, "Caffe pooling start offset overflows"))
    };
    let mut count = windows;
    if count <= 0 {
        return Err(error(at, "Pooling has no output windows"));
    }
    if clipped && last_start(count)? >= input + pad {
        count -= 1;
    }
    if count <= 0 || last_start(count)? >= input + pad {
        return Err(unsupported(at, "Pooling windows must overlap the image"));
    }
    (last_start(count)? - pad)
        .checked_add(kernel)
        .ok_or_else(|| error(at, "Caffe pooling window end overflows"))?;
    Ok(count as usize)
}
