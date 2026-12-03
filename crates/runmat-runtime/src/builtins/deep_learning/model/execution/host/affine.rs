//! Elementwise affine layers (`nnet.onnx.layer.ElementwiseAffineLayer`, what
//! importONNXNetwork makes of an ONNX `Sub`, `Add`, `Mul` or `Div` by a
//! constant): `y = Scale .* x + Offset`.
//!
//! `Scale` is a scalar. `Offset` is a scalar, holds one value per channel, or
//! holds one value per element of an observation (H-by-W-by-C for images, in
//! the physical order of the non-batch, non-time axes).

use runmat_builtins::DeepLearningAxisLabel;
use runmat_value::{NumericDType, NumericStorage, Tensor};

use super::network::HostError;
use super::numeric::Real;
use crate::builtins::deep_learning::model::plan::axes::AxisPlan;

/// How each input element finds its Offset value.
enum Broadcast {
    Scalar,
    /// Channel count and column-major channel stride.
    Channel(usize, usize),
    /// Per observation element: (extent, column-major stride) of each
    /// non-batch, non-time axis in physical order.
    Observation(Vec<(usize, usize)>),
}

fn broadcast(axes: &AxisPlan, offset_count: usize) -> Option<Broadcast> {
    let layout = axes.layout().axes();
    let shape = axes.shape();
    let stride = |axis: usize| shape[..axis].iter().product::<usize>();
    let observation: Vec<(usize, usize)> = layout
        .iter()
        .enumerate()
        .filter(|(_, label)| {
            !matches!(
                label,
                DeepLearningAxisLabel::Batch | DeepLearningAxisLabel::Time
            )
        })
        .map(|(axis, _)| (shape[axis], stride(axis)))
        .collect();
    let channel = axes
        .layout()
        .index(DeepLearningAxisLabel::Channel)
        .map(|axis| (shape[axis], stride(axis)));
    if offset_count == 1 {
        Some(Broadcast::Scalar)
    } else if channel.is_some_and(|(channels, _)| channels == offset_count) {
        let (channels, stride) = channel.expect("checked above");
        Some(Broadcast::Channel(channels, stride.max(1)))
    } else if observation.iter().map(|(n, _)| n).product::<usize>() == offset_count {
        Some(Broadcast::Observation(observation))
    } else {
        None
    }
}

/// Admission: Offset is a scalar, per channel, or per observation element.
pub(in crate::builtins::deep_learning) fn admit(
    axes: &AxisPlan,
    offset: &[usize],
    dtype: NumericDType,
) -> Result<AxisPlan, HostError> {
    if !matches!(dtype, NumericDType::F32 | NumericDType::F64) {
        return Err(HostError::Invalid(
            "Elementwise Affine requires single or double precision",
        ));
    }
    if broadcast(axes, offset.iter().product()).is_none() {
        return Err(HostError::Invalid(
            "Elementwise Affine Offset must be a scalar, have one value per channel, or match one observation",
        ));
    }
    Ok(axes.clone())
}

fn apply<T: Real>(input: &[T], scale: T, offset: &[T], rule: &Broadcast) -> Vec<T> {
    input
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            let at = match rule {
                Broadcast::Scalar => 0,
                Broadcast::Channel(channels, stride) => (index / stride) % channels,
                Broadcast::Observation(axes) => {
                    let mut at = 0;
                    let mut step = 1;
                    for &(extent, stride) in axes {
                        at += ((index / stride.max(1)) % extent) * step;
                        step *= extent;
                    }
                    at
                }
            };
            scale * value + offset[at]
        })
        .collect()
}

fn values(tensor: &Tensor) -> Result<Vec<f64>, HostError> {
    Ok(match tensor.numeric_dtype() {
        NumericDType::F32 => tensor
            .as_f32_slice()
            .ok_or(HostError::Invalid("Elementwise Affine Offset storage"))?
            .iter()
            .map(|&value| f64::from(value))
            .collect(),
        _ => tensor
            .as_f64_slice()
            .ok_or(HostError::Invalid("Elementwise Affine Offset storage"))?
            .to_vec(),
    })
}

pub(in crate::builtins::deep_learning) fn forward(
    input: &Tensor,
    scale: f64,
    offset: &Tensor,
    axes: &AxisPlan,
) -> Result<Tensor, HostError> {
    let offset = values(offset)?;
    let rule = broadcast(axes, offset.len());
    let (Some(rule), true) = (
        rule,
        input.shape().iter().product::<usize>() == axes.element_count(),
    ) else {
        return Err(HostError::Invalid(
            "Elementwise Affine input or Offset differs from its admitted geometry",
        ));
    };
    let storage = match input.numeric_dtype() {
        NumericDType::F32 => {
            let offset: Vec<f32> = offset.iter().map(|&v| v as f32).collect();
            NumericStorage::F32(apply(
                input
                    .as_f32_slice()
                    .ok_or(HostError::Invalid("Elementwise Affine input storage"))?,
                scale as f32,
                &offset,
                &rule,
            ))
        }
        NumericDType::F64 => NumericStorage::F64(apply(
            input
                .as_f64_slice()
                .ok_or(HostError::Invalid("Elementwise Affine input storage"))?,
            scale,
            &offset,
            &rule,
        )),
        _ => {
            return Err(HostError::Invalid(
                "Elementwise Affine requires single or double precision",
            ))
        }
    };
    Tensor::from_numeric_storage(storage, input.shape().to_vec())
        .map_err(|error| HostError::Storage(error.to_string()))
}

/// The input adjoint `dx = Scale .* dy`.
pub(in crate::builtins::deep_learning) fn backward(
    dy: &Tensor,
    scale: f64,
) -> Result<Tensor, HostError> {
    let storage = match dy.numeric_dtype() {
        NumericDType::F32 => NumericStorage::F32(
            dy.as_f32_slice()
                .ok_or(HostError::Invalid("Elementwise Affine gradient storage"))?
                .iter()
                .map(|&value| value * scale as f32)
                .collect(),
        ),
        _ => NumericStorage::F64(
            dy.as_f64_slice()
                .ok_or(HostError::Invalid("Elementwise Affine gradient storage"))?
                .iter()
                .map(|&value| value * scale)
                .collect(),
        ),
    };
    Tensor::from_numeric_storage(storage, dy.shape().to_vec())
        .map_err(|error| HostError::Storage(error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_builtins::DeepLearningInputKind;

    #[test]
    fn offset_broadcasts_as_scalar_channel_or_observation() {
        let axes =
            AxisPlan::for_input("SSCB", DeepLearningInputKind::Image2d, &[1, 2, 2, 2]).unwrap();
        let input = Tensor::new((1..=8).map(f64::from).collect(), vec![1, 2, 2, 2]).unwrap();
        let scalar = Tensor::new(vec![-1.0], vec![1, 1]).unwrap();
        let y = forward(&input, 2.0, &scalar, &axes).unwrap();
        assert_eq!(y.as_f64_slice().unwrap()[..3], [1.0, 3.0, 5.0]);
        let channel = Tensor::new(vec![10.0, 20.0], vec![1, 1, 2]).unwrap();
        let y = forward(&input, 1.0, &channel, &axes).unwrap();
        assert_eq!(
            y.as_f64_slice().unwrap(),
            &[11.0, 12.0, 23.0, 24.0, 15.0, 16.0, 27.0, 28.0]
        );
        let full = Tensor::new(vec![-1.0, -2.0, -3.0, -4.0], vec![1, 2, 2]).unwrap();
        let y = forward(&input, 1.0, &full, &axes).unwrap();
        assert_eq!(
            y.as_f64_slice().unwrap(),
            &[0.0, 0.0, 0.0, 0.0, 4.0, 4.0, 4.0, 4.0]
        );
        assert!(admit(&axes, &[1, 3], NumericDType::F64).is_err());
        let dx = backward(&input, 0.5).unwrap();
        assert_eq!(dx.as_f64_slice().unwrap()[1], 1.0);
    }
}
