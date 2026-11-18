//! One real-valued mask multiplies both components of a complex payload.

use runmat_value::{ComplexElement, ComplexTensor, Tensor};

use super::{
    network::{HostError, HostValue},
    numeric::Real,
};
use crate::builtins::common::random::{self, RandomTurn};

pub(super) struct DropoutMask {
    dropped: Vec<bool>,
    scale: f64,
}

impl DropoutMask {
    pub(super) fn sample(
        turn: &mut RandomTurn,
        len: usize,
        probability: f64,
        function: &'static str,
    ) -> Result<Self, HostError> {
        let draws = random::generate_uniform(turn, len, function).map_err(HostError::Random)?;
        Ok(Self {
            dropped: draws.into_iter().map(|value| value < probability).collect(),
            scale: 1.0 / (1.0 - probability),
        })
    }

    pub(super) fn apply(&self, input: &HostValue) -> Result<HostValue, HostError> {
        match input {
            HostValue::Real(tensor) if self.dropped.len() == tensor.len() => {
                let shape = tensor.shape().to_vec();
                if let Some(values) = tensor.as_f32_slice() {
                    Tensor::from_f32(
                        self.map(values, |value, scale: f32| value * scale, 0.0),
                        shape,
                    )
                } else if let Some(values) = tensor.as_f64_slice() {
                    Tensor::new(
                        self.map(values, |value, scale: f64| value * scale, 0.0),
                        shape,
                    )
                } else {
                    return Err(HostError::Invalid("dropout input must be single or double"));
                }
                .map(HostValue::Real)
                .map_err(HostError::Storage)
            }
            HostValue::Complex(tensor) if self.dropped.len() == tensor.len() => {
                let shape = tensor.shape().to_vec();
                if let Some(values) = tensor.as_f32_slice() {
                    ComplexTensor::from_f32(
                        self.map(
                            values,
                            |ComplexElement(re, im), s: f32| (re * s, im * s),
                            (0.0, 0.0),
                        ),
                        shape,
                    )
                } else if let Some(values) = tensor.as_f64_slice() {
                    ComplexTensor::new(
                        self.map(
                            values,
                            |ComplexElement(re, im), s: f64| (re * s, im * s),
                            (0.0, 0.0),
                        ),
                        shape,
                    )
                } else {
                    return Err(HostError::Invalid("dropout input must be single or double"));
                }
                .map(HostValue::Complex)
                .map_err(HostError::Storage)
            }
            _ => Err(HostError::TraceMismatch),
        }
    }

    fn map<T: Copy, R: Copy, S: Real>(
        &self,
        values: &[T],
        multiply: impl Fn(T, S) -> R,
        zero: R,
    ) -> Vec<R> {
        let scale = S::from_f64(self.scale);
        values
            .iter()
            .zip(&self.dropped)
            .map(|(&value, &dropped)| {
                if dropped {
                    zero
                } else {
                    multiply(value, scale)
                }
            })
            .collect()
    }
}
