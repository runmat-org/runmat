//! Parametrized ReLU: `y = x` for `x > 0` and `y = Alpha .* x` otherwise.
//!
//! `Alpha` is a scalar, or holds one value per channel (an imported Keras
//! PReLU layer after `Alpha = reshape(RawAlpha,[1,1,numel(RawAlpha)])`, as
//! the R2026a importKerasLayers PReLU example does).

use runmat_builtins::DeepLearningAxisLabel;
use runmat_value::{NumericDType, NumericStorage, Tensor};

use super::network::HostError;
use super::numeric::Real;
use crate::builtins::deep_learning::model::plan::axes::AxisPlan;

/// Channel count and the column-major stride of the channel axis (1 and 1
/// without a channel axis).
fn channel_axis(axes: &AxisPlan) -> (usize, usize) {
    match axes.layout().index(DeepLearningAxisLabel::Channel) {
        Some(axis) => (axes.shape()[axis], axes.shape()[..axis].iter().product()),
        None => (1, 1),
    }
}

/// Admission: Alpha is a scalar or holds one value per input channel.
pub(in crate::builtins::deep_learning) fn admit(
    axes: &AxisPlan,
    alpha: &[usize],
    dtype: NumericDType,
) -> Result<AxisPlan, HostError> {
    if !matches!(dtype, NumericDType::F32 | NumericDType::F64) {
        return Err(HostError::Invalid(
            "PReLU requires single or double precision",
        ));
    }
    let count: usize = alpha.iter().product();
    if count != 1 && count != channel_axis(axes).0 {
        return Err(HostError::Invalid(
            "PReLU Alpha must be a scalar or have one value per input channel",
        ));
    }
    Ok(axes.clone())
}

fn apply<T: Real>(input: &[T], alpha: &[T], channels: usize, stride: usize) -> Vec<T> {
    input
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            if value > T::zero() {
                value
            } else if alpha.len() == 1 {
                alpha[0] * value
            } else {
                alpha[(index / stride) % channels] * value
            }
        })
        .collect()
}

pub(in crate::builtins::deep_learning) fn forward(
    input: &Tensor,
    alpha: &Tensor,
    axes: &AxisPlan,
) -> Result<Tensor, HostError> {
    let (channels, stride) = channel_axis(axes);
    let alpha_values: Vec<f64> = match alpha.numeric_dtype() {
        NumericDType::F32 => alpha
            .as_f32_slice()
            .ok_or(HostError::Invalid("PReLU Alpha storage"))?
            .iter()
            .map(|&value| f64::from(value))
            .collect(),
        _ => alpha
            .as_f64_slice()
            .ok_or(HostError::Invalid("PReLU Alpha storage"))?
            .to_vec(),
    };
    if (alpha_values.len() != 1 && alpha_values.len() != channels)
        || input.shape().iter().product::<usize>() != axes.element_count()
    {
        return Err(HostError::Invalid(
            "PReLU input or Alpha differs from its admitted geometry",
        ));
    }
    let storage = match input.numeric_dtype() {
        NumericDType::F32 => {
            let alpha: Vec<f32> = alpha_values.iter().map(|&a| a as f32).collect();
            NumericStorage::F32(apply(
                input
                    .as_f32_slice()
                    .ok_or(HostError::Invalid("PReLU input storage"))?,
                &alpha,
                channels,
                stride.max(1),
            ))
        }
        NumericDType::F64 => NumericStorage::F64(apply(
            input
                .as_f64_slice()
                .ok_or(HostError::Invalid("PReLU input storage"))?,
            &alpha_values,
            channels,
            stride.max(1),
        )),
        _ => {
            return Err(HostError::Invalid(
                "PReLU requires single or double precision",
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

    #[test]
    fn scalar_and_per_channel_alpha_scale_only_nonpositive_inputs() {
        let axes =
            AxisPlan::for_input("SSCB", DeepLearningInputKind::Image2d, &[1, 2, 2, 1]).unwrap();
        let input = Tensor::new(vec![-1.0, 3.0, -10.0, 0.0], vec![1, 2, 2, 1]).unwrap();
        let scalar = Tensor::new(vec![0.5], vec![1, 1]).unwrap();
        let y = forward(&input, &scalar, &axes).unwrap();
        assert_eq!(y.as_f64_slice().unwrap(), &[-0.5, 3.0, -5.0, 0.0]);
        let per_channel = Tensor::new(vec![0.5, 0.25], vec![1, 1, 2]).unwrap();
        let y = forward(&input, &per_channel, &axes).unwrap();
        assert_eq!(y.as_f64_slice().unwrap(), &[-0.5, 3.0, -2.5, 0.0]);
        assert!(admit(&axes, &[1, 1, 3], NumericDType::F64).is_err());
    }
}
