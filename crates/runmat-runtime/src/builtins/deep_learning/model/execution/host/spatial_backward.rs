//! Reverse passes of the 2-D image steps: convolution, pooling, image flatten,
//! batch normalization with mini-batch statistics, and PReLU.
//!
//! Each pass mirrors its forward kernel index for index, so the adjoint of an
//! element routes to the same samples the forward pass read. Arithmetic runs
//! in double precision and the results keep the forward input's class.

use runmat_builtins::DeepLearningAxisLabel as A;
use runmat_value::{NumericDType, NumericStorage, Tensor};

use super::conv::spatial::{InputChannelOrder, Spec as ConvSpec};
use super::network::HostError;
use super::pooling::spatial::{Reduction, Spec as PoolSpec, WindowPolicy};
use super::spatial::{ImageAxes, ImageFlattenOrder};
use crate::builtins::deep_learning::model::plan::axes::AxisPlan;

pub(in crate::builtins::deep_learning) fn values(tensor: &Tensor) -> Result<Vec<f64>, HostError> {
    match tensor.numeric_dtype() {
        NumericDType::F32 => Ok(tensor
            .as_f32_slice()
            .ok_or(HostError::Invalid("reverse pass requires real storage"))?
            .iter()
            .map(|&value| f64::from(value))
            .collect()),
        NumericDType::F64 => Ok(tensor
            .as_f64_slice()
            .ok_or(HostError::Invalid("reverse pass requires real storage"))?
            .to_vec()),
        _ => Err(HostError::Invalid(
            "reverse pass requires single or double precision",
        )),
    }
}

/// A tensor of `like`'s class holding `data` with `shape`.
pub(in crate::builtins::deep_learning) fn tensor_like(
    like: &Tensor,
    data: Vec<f64>,
    shape: Vec<usize>,
) -> Result<Tensor, HostError> {
    let storage = match like.numeric_dtype() {
        NumericDType::F32 => NumericStorage::F32(data.into_iter().map(|v| v as f32).collect()),
        _ => NumericStorage::F64(data),
    };
    Tensor::from_numeric_storage(storage, shape)
        .map_err(|error| HostError::Storage(error.to_string()))
}

pub(in crate::builtins::deep_learning) struct Convolution2dGradients {
    pub input: Tensor,
    pub weights: Tensor,
    pub bias: Option<Tensor>,
}

/// Adjoint of `conv::spatial::forward` (the `correlate` kernel).
pub(in crate::builtins::deep_learning) fn convolution2d(
    input: &Tensor,
    weights: &Tensor,
    bias: Option<&Tensor>,
    dy: &Tensor,
    axes: &AxisPlan,
    output: &AxisPlan,
    spec: ConvSpec,
) -> Result<Convolution2dGradients, HostError> {
    let spec = spec
        .resolve([axes.shape()[0], axes.shape()[1]])
        .map_err(|_| {
            HostError::Invalid("2-D convolution geometry changed after the forward pass")
        })?;
    let x = values(input)?;
    let w = values(weights)?;
    let g = values(dy)?;
    let [height, width] = [axes.shape()[0], axes.shape()[1]];
    let [out_h, out_w] = [output.shape()[0], output.shape()[1]];
    let channels = axes.axis_size(A::Channel).unwrap_or(1);
    let batches = axes.axis_size(A::Batch).unwrap_or(1);
    let channels_per_group = spec.channels_per_group(channels);
    let filters_per_group = spec
        .groups
        .map_or(spec.filters, |group| spec.filters / group.count.get());
    let input_order = spec
        .groups
        .map_or(InputChannelOrder::Natural, |group| group.input_order);
    let [kh, kw] = spec.kernel;
    if g.len() != out_h * out_w * spec.filters * batches || x.len() != axes.element_count() {
        return Err(HostError::TraceMismatch);
    }
    let mut dx = vec![0.0; x.len()];
    let mut dw = vec![0.0; w.len()];
    let mut db = vec![0.0; spec.filters];
    let mut index = 0;
    for batch in 0..batches {
        for filter in 0..spec.filters {
            let first_channel = (filter / filters_per_group) * channels_per_group;
            for xo in 0..out_w {
                for yo in 0..out_h {
                    let grad = g[index];
                    index += 1;
                    db[filter] += grad;
                    if grad == 0.0 {
                        continue;
                    }
                    for local_channel in 0..channels_per_group {
                        let channel = input_order.source_index(first_channel + local_channel);
                        for ky in 0..kh {
                            for kx in 0..kw {
                                let row = (yo * spec.stride[0] + ky * spec.dilation[0])
                                    .checked_sub(spec.pad[0]);
                                let col = (xo * spec.stride[1] + kx * spec.dilation[1])
                                    .checked_sub(spec.pad[2]);
                                let (Some(row), Some(col)) = (row, col) else {
                                    continue;
                                };
                                if row >= height || col >= width {
                                    continue;
                                }
                                let xi =
                                    row + height * (col + width * (channel + channels * batch));
                                let wi = ky
                                    + kh * (kx
                                        + kw * (local_channel + channels_per_group * filter));
                                dx[xi] += grad * w[wi];
                                dw[wi] += grad * x[xi];
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(Convolution2dGradients {
        input: tensor_like(input, dx, input.shape().to_vec())?,
        weights: tensor_like(weights, dw, weights.shape().to_vec())?,
        bias: bias
            .map(|bias| tensor_like(bias, db, bias.shape().to_vec()))
            .transpose()?,
    })
}

/// Adjoint of `pooling::spatial::forward`. Maximum pooling routes each
/// gradient to the first maximal sample of its window (the sample the
/// forward pass kept); average pooling spreads it over the window's divisor.
pub(in crate::builtins::deep_learning) fn pooling2d(
    input: &Tensor,
    dy: &Tensor,
    axes: &AxisPlan,
    output: &AxisPlan,
    spec: PoolSpec,
) -> Result<Tensor, HostError> {
    let image = ImageAxes::from_plan(axes).ok_or(HostError::TraceMismatch)?;
    let spec = spec
        .resolve(image.spatial)
        .map_err(|_| HostError::Invalid("2-D pooling geometry changed after the forward pass"))?;
    let x = values(input)?;
    let g = values(dy)?;
    let [h, w] = image.spatial;
    let [out_h, out_w] = [output.shape()[0], output.shape()[1]];
    let window = |pos: usize, axis: usize| {
        let [first, last] = [spec.pad[axis * 2], spec.pad[axis * 2 + 1]];
        let real_end = first + image.spatial[axis];
        let start = pos * spec.stride[axis];
        let end = start.saturating_add(spec.kernel[axis]).min(real_end + last);
        let actual = start.saturating_sub(first)..end.min(real_end).saturating_sub(first);
        (actual, end - start)
    };
    let mut dx = vec![0.0; x.len()];
    let mut index = 0;
    for plane in 0..image.channels * image.batch.unwrap_or(1) {
        for xo in 0..out_w {
            let (cols, virtual_width) = window(xo, 1);
            for yo in 0..out_h {
                let (rows, virtual_height) = window(yo, 0);
                let grad = *g.get(index).ok_or(HostError::TraceMismatch)?;
                index += 1;
                match spec.reduction {
                    Reduction::Average => {
                        let area = if spec.policy == WindowPolicy::FullExcludePadding {
                            rows.len() * cols.len()
                        } else {
                            virtual_height * virtual_width
                        };
                        let share = grad / area as f64;
                        for row in rows.clone() {
                            for col in cols.clone() {
                                dx[row + h * (col + w * plane)] += share;
                            }
                        }
                    }
                    Reduction::Maximum => {
                        let mut best: Option<(usize, f64)> = None;
                        for row in rows.clone() {
                            for col in cols.clone() {
                                let at = row + h * (col + w * plane);
                                if best.is_none_or(|(_, value)| x[at] > value) {
                                    best = Some((at, x[at]));
                                }
                            }
                        }
                        if let Some((at, _)) = best {
                            dx[at] += grad;
                        }
                    }
                }
            }
        }
    }
    tensor_like(input, dx, input.shape().to_vec())
}

/// Adjoint of `spatial::flatten_image`: the inverse permutation.
pub(in crate::builtins::deep_learning) fn flatten(
    input: &Tensor,
    dy: &Tensor,
    axes: &AxisPlan,
    order: ImageFlattenOrder,
) -> Result<Tensor, HostError> {
    let image = ImageAxes::from_plan(axes).ok_or(HostError::TraceMismatch)?;
    let g = values(dy)?;
    let [height, width] = image.spatial;
    let plane = height * width;
    let sample = plane * image.channels;
    if g.len() != input.len() {
        return Err(HostError::TraceMismatch);
    }
    let mut dx = vec![0.0; g.len()];
    let mut index = 0;
    match order {
        ImageFlattenOrder::ColumnMajor => dx.copy_from_slice(&g),
        ImageFlattenOrder::Chw => {
            for p in 0..g.len() / plane.max(1) {
                for row in 0..height {
                    for col in 0..width {
                        dx[p * plane + row + height * col] = g[index];
                        index += 1;
                    }
                }
            }
        }
        ImageFlattenOrder::Hwc => {
            for s in 0..g.len() / sample.max(1) {
                for row in 0..height {
                    for col in 0..width {
                        for channel in 0..image.channels {
                            dx[s * sample + row + height * col + plane * channel] = g[index];
                            index += 1;
                        }
                    }
                }
            }
        }
    }
    tensor_like(input, dx, input.shape().to_vec())
}

/// Channel count and column-major stride of the channel axis.
fn channel_axis(axes: &AxisPlan) -> (usize, usize) {
    match axes.layout().index(A::Channel) {
        Some(axis) => (
            axes.shape()[axis],
            axes.shape()[..axis].iter().product::<usize>().max(1),
        ),
        None => (1, 1),
    }
}

/// Adjoint of `prelu::forward`: `dx = dy` where `x > 0`, else `Alpha.*dy`;
/// `dAlpha` sums `dy.*x` over the nonpositive inputs of each channel (or of
/// all channels for a scalar Alpha).
pub(in crate::builtins::deep_learning) fn prelu(
    input: &Tensor,
    alpha: &Tensor,
    dy: &Tensor,
    axes: &AxisPlan,
) -> Result<(Tensor, Tensor), HostError> {
    let (channels, stride) = channel_axis(axes);
    let x = values(input)?;
    let a = values(alpha)?;
    let g = values(dy)?;
    if g.len() != x.len() || (a.len() != 1 && a.len() != channels) {
        return Err(HostError::TraceMismatch);
    }
    let mut dx = vec![0.0; x.len()];
    let mut da = vec![0.0; a.len()];
    for (index, (&value, &grad)) in x.iter().zip(&g).enumerate() {
        if value > 0.0 {
            dx[index] = grad;
        } else {
            let slot = if a.len() == 1 {
                0
            } else {
                (index / stride) % channels
            };
            dx[index] = a[slot] * grad;
            da[slot] += value * grad;
        }
    }
    Ok((
        tensor_like(input, dx, input.shape().to_vec())?,
        tensor_like(alpha, da, alpha.shape().to_vec())?,
    ))
}

/// Mini-batch statistics of one batch normalization forward pass in
/// training mode, kept for the reverse pass and the running-statistics
/// update.
#[derive(Clone)]
pub(in crate::builtins::deep_learning) struct BatchStatistics {
    pub mean: Vec<f64>,
    /// Biased (population) variance over the mini-batch, which normalizes.
    pub variance: Vec<f64>,
    /// Elements per channel.
    pub count: usize,
}

/// Batch normalization with mini-batch statistics (training mode):
/// `y = Scale.*(x - mu)./sqrt(sigma2 + Epsilon) + Offset`, where `mu` and
/// `sigma2` are the mean and variance of each channel over the spatial,
/// time and batch dimensions.
pub(in crate::builtins::deep_learning) fn batch_norm_training(
    input: &Tensor,
    scale: &Tensor,
    offset: &Tensor,
    axes: &AxisPlan,
    epsilon: f64,
) -> Result<(Tensor, BatchStatistics), HostError> {
    let (channels, stride) = channel_axis(axes);
    let x = values(input)?;
    let gamma = values(scale)?;
    let beta = values(offset)?;
    if gamma.len() != channels || beta.len() != channels || x.is_empty() {
        return Err(HostError::Invalid(
            "batch normalization Scale and Offset must have one value per input channel",
        ));
    }
    let count = x.len() / channels;
    let mut mean = vec![0.0; channels];
    for (index, &value) in x.iter().enumerate() {
        mean[(index / stride) % channels] += value;
    }
    mean.iter_mut().for_each(|m| *m /= count as f64);
    let mut variance = vec![0.0; channels];
    for (index, &value) in x.iter().enumerate() {
        let c = (index / stride) % channels;
        variance[c] += (value - mean[c]).powi(2);
    }
    variance.iter_mut().for_each(|v| *v /= count as f64);
    let y = x
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            let c = (index / stride) % channels;
            gamma[c] * (value - mean[c]) / (variance[c] + epsilon).sqrt() + beta[c]
        })
        .collect();
    Ok((
        tensor_like(input, y, input.shape().to_vec())?,
        BatchStatistics {
            mean,
            variance,
            count,
        },
    ))
}

pub(in crate::builtins::deep_learning) struct BatchNormGradients {
    pub input: Tensor,
    pub scale: Tensor,
    pub offset: Tensor,
}

/// Adjoint of `batch_norm_training`.
pub(in crate::builtins::deep_learning) fn batch_norm(
    input: &Tensor,
    scale: &Tensor,
    offset: &Tensor,
    dy: &Tensor,
    axes: &AxisPlan,
    epsilon: f64,
    stats: &BatchStatistics,
) -> Result<BatchNormGradients, HostError> {
    let (channels, stride) = channel_axis(axes);
    let x = values(input)?;
    let gamma = values(scale)?;
    let g = values(dy)?;
    if g.len() != x.len() || gamma.len() != channels {
        return Err(HostError::TraceMismatch);
    }
    let n = stats.count as f64;
    let inv: Vec<f64> = stats
        .variance
        .iter()
        .map(|v| 1.0 / (v + epsilon).sqrt())
        .collect();
    let mut dgamma = vec![0.0; channels];
    let mut dbeta = vec![0.0; channels];
    for (index, (&value, &grad)) in x.iter().zip(&g).enumerate() {
        let c = (index / stride) % channels;
        dbeta[c] += grad;
        dgamma[c] += grad * (value - stats.mean[c]) * inv[c];
    }
    let dx = x
        .iter()
        .zip(&g)
        .enumerate()
        .map(|(index, (&value, &grad))| {
            let c = (index / stride) % channels;
            let xhat = (value - stats.mean[c]) * inv[c];
            gamma[c] * inv[c] * (grad - dbeta[c] / n - xhat * dgamma[c] / n)
        })
        .collect();
    Ok(BatchNormGradients {
        input: tensor_like(input, dx, input.shape().to_vec())?,
        scale: tensor_like(scale, dgamma, scale.shape().to_vec())?,
        offset: tensor_like(offset, dbeta, offset.shape().to_vec())?,
    })
}

#[cfg(test)]
#[path = "spatial_backward_tests.rs"]
mod tests;
