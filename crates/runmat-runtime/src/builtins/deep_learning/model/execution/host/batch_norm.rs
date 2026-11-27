//! Batch normalization inference with trained per-channel statistics.
//!
//! R2026a `batchNormalizationLayer`: at prediction time each channel is
//! normalized with the layer's `TrainedMean` and `TrainedVariance`, then
//! scaled and shifted by the learnable `Scale` and `Offset`:
//! `y = Scale .* (x - TrainedMean) ./ sqrt(TrainedVariance + Epsilon) + Offset`.
//! (https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/nnet.cnn.layer.batchnormalizationlayer.html)

use runmat_builtins::DeepLearningAxisLabel;
use runmat_value::{NumericDType, NumericStorage, Tensor};

use super::network::HostError;
use super::numeric::Real;
use crate::builtins::deep_learning::model::plan::axes::AxisPlan;

/// The per-channel resources of one batch normalization layer.
pub(in crate::builtins::deep_learning) struct Channels<'a> {
    pub scale: &'a Tensor,
    pub offset: &'a Tensor,
    pub mean: &'a Tensor,
    pub variance: &'a Tensor,
}

/// Channel count and the column-major stride of the channel axis.
fn channel_axis(axes: &AxisPlan) -> Result<(usize, usize), HostError> {
    let axis = axes
        .layout()
        .index(DeepLearningAxisLabel::Channel)
        .ok_or(HostError::Invalid(
            "batch normalization requires a channel dimension",
        ))?;
    let stride = axes.shape()[..axis].iter().product();
    Ok((axes.shape()[axis], stride))
}

/// Admission: each per-channel resource holds exactly one value per channel.
pub(in crate::builtins::deep_learning) fn admit(
    axes: &AxisPlan,
    shapes: [&[usize]; 2],
    dtype: NumericDType,
) -> Result<AxisPlan, HostError> {
    if !matches!(dtype, NumericDType::F32 | NumericDType::F64) {
        return Err(HostError::Invalid(
            "batch normalization requires single or double precision",
        ));
    }
    let (channels, _) = channel_axis(axes)?;
    if shapes
        .iter()
        .any(|shape| shape.iter().product::<usize>() != channels)
    {
        return Err(HostError::Invalid(
            "batch normalization Scale and Offset must have one value per input channel",
        ));
    }
    Ok(axes.clone())
}

fn values<T: Real>(tensor: &Tensor, channels: usize) -> Result<Vec<T>, HostError> {
    let data: Vec<f64> = match tensor.numeric_dtype() {
        NumericDType::F32 => tensor
            .as_f32_slice()
            .ok_or(HostError::Invalid("batch normalization resource storage"))?
            .iter()
            .map(|&value| value as f64)
            .collect(),
        _ => tensor
            .as_f64_slice()
            .ok_or(HostError::Invalid("batch normalization resource storage"))?
            .to_vec(),
    };
    if data.len() != channels {
        return Err(HostError::Invalid(
            "batch normalization statistics must have one value per input channel",
        ));
    }
    Ok(data.into_iter().map(T::from_f64).collect())
}

fn apply<T: Real>(
    input: &[T],
    resources: &Channels<'_>,
    channels: usize,
    stride: usize,
    epsilon: f64,
) -> Result<Vec<T>, HostError> {
    let scale = values::<T>(resources.scale, channels)?;
    let offset = values::<T>(resources.offset, channels)?;
    let mean = values::<T>(resources.mean, channels)?;
    let variance = values::<T>(resources.variance, channels)?;
    let epsilon = T::from_f64(epsilon);
    // Fold the per-channel transform into one multiply-add.
    let mut gain = Vec::with_capacity(channels);
    let mut shift = Vec::with_capacity(channels);
    for channel in 0..channels {
        let g = scale[channel] / (variance[channel] + epsilon).sqrt();
        gain.push(g);
        shift.push(offset[channel] - mean[channel] * g);
    }
    Ok(input
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            let channel = (index / stride) % channels;
            value * gain[channel] + shift[channel]
        })
        .collect())
}

pub(in crate::builtins::deep_learning) fn forward(
    input: &Tensor,
    resources: &Channels<'_>,
    axes: &AxisPlan,
    epsilon: f64,
) -> Result<Tensor, HostError> {
    let (channels, stride) = channel_axis(axes)?;
    if input.shape().iter().product::<usize>() != axes.element_count() {
        return Err(HostError::Invalid(
            "batch normalization input differs from its admitted axes",
        ));
    }
    let storage = match input.numeric_dtype() {
        NumericDType::F32 => NumericStorage::F32(apply(
            input
                .as_f32_slice()
                .ok_or(HostError::Invalid("batch normalization input storage"))?,
            resources,
            channels,
            stride.max(1),
            epsilon,
        )?),
        NumericDType::F64 => NumericStorage::F64(apply(
            input
                .as_f64_slice()
                .ok_or(HostError::Invalid("batch normalization input storage"))?,
            resources,
            channels,
            stride.max(1),
            epsilon,
        )?),
        _ => {
            return Err(HostError::Invalid(
                "batch normalization requires single or double precision",
            ))
        }
    };
    Tensor::from_numeric_storage(storage, input.shape().to_vec())
        .map_err(|error| HostError::Storage(error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_builtins::DeepLearningInputKind;

    fn tensor(data: Vec<f64>, shape: Vec<usize>) -> Tensor {
        Tensor::new(data, shape).unwrap()
    }

    #[test]
    fn normalizes_each_channel_of_an_sscb_image_with_trained_statistics() {
        // 1x2 spatial, 2 channels, 1 observation: channel 0 = [1 3], channel 1 = [10 20].
        let axes =
            AxisPlan::for_input("SSCB", DeepLearningInputKind::Image2d, &[1, 2, 2, 1]).unwrap();
        let input = tensor(vec![1.0, 3.0, 10.0, 20.0], vec![1, 2, 2, 1]);
        let scale = tensor(vec![2.0, 1.0], vec![1, 1, 2]);
        let offset = tensor(vec![0.5, -1.0], vec![1, 1, 2]);
        let mean = tensor(vec![2.0, 15.0], vec![1, 1, 2]);
        let variance = tensor(vec![4.0 - 1e-5, 25.0 - 1e-5], vec![1, 1, 2]);
        let output = forward(
            &input,
            &Channels {
                scale: &scale,
                offset: &offset,
                mean: &mean,
                variance: &variance,
            },
            &axes,
            1e-5,
        )
        .unwrap();
        let expected = [-0.5, 1.5, -2.0, 0.0];
        for (got, want) in output.as_f64_slice().unwrap().iter().zip(expected) {
            assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        }
    }
}
