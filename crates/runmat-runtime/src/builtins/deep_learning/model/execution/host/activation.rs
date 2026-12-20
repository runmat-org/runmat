//! Elementwise host activations, with the same admitted operation used by
//! network forward execution and its reverse pass.

use runmat_value::{NumericDType, NumericStorage, Tensor};

use super::numeric::Real;
use runmat_builtins::DeepLearningGeluApproximation;

#[derive(Clone, Copy)]
pub(in crate::builtins::deep_learning) enum Activation {
    Relu,
    Elu {
        alpha: f64,
    },
    Gelu {
        approximation: DeepLearningGeluApproximation,
    },
}

#[derive(Debug)]
pub(in crate::builtins::deep_learning) enum ActivationError {
    InvalidAlpha,
    UnsupportedPrecision,
    GradientMismatch,
    Storage(String),
}

impl std::fmt::Display for ActivationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidAlpha => f.write_str("activation alpha must be finite and nonnegative"),
            Self::UnsupportedPrecision => {
                f.write_str("activation requires single or double precision")
            }
            Self::GradientMismatch => f.write_str("activation gradient differs from forward input"),
            Self::Storage(error) => write!(f, "activation tensor storage: {error}"),
        }
    }
}
impl std::error::Error for ActivationError {}

impl Activation {
    pub fn admit(self, dtype: NumericDType) -> Result<(), ActivationError> {
        if !matches!(dtype, NumericDType::F32 | NumericDType::F64) {
            return Err(ActivationError::UnsupportedPrecision);
        }
        if let Self::Elu { alpha } = self {
            if !alpha.is_finite()
                || alpha < 0.0
                || (dtype == NumericDType::F32 && !(alpha as f32).is_finite())
            {
                return Err(ActivationError::InvalidAlpha);
            }
        }
        Ok(())
    }
}

pub(in crate::builtins::deep_learning) fn forward(
    input: &Tensor,
    operation: Activation,
) -> Result<Tensor, ActivationError> {
    operation.admit(input.numeric_dtype())?;
    let storage = match input.numeric_dtype() {
        NumericDType::F32 => NumericStorage::F32(values(
            input
                .as_f32_slice()
                .ok_or(ActivationError::UnsupportedPrecision)?,
            operation,
        )),
        NumericDType::F64 => NumericStorage::F64(values(
            input
                .as_f64_slice()
                .ok_or(ActivationError::UnsupportedPrecision)?,
            operation,
        )),
        _ => return Err(ActivationError::UnsupportedPrecision),
    };
    Tensor::from_numeric_storage(storage, input.shape().to_vec()).map_err(ActivationError::Storage)
}

pub(in crate::builtins::deep_learning) fn backward(
    input: &Tensor,
    dy: &Tensor,
    operation: Activation,
) -> Result<Tensor, ActivationError> {
    operation.admit(input.numeric_dtype())?;
    if input.shape() != dy.shape() || input.numeric_dtype() != dy.numeric_dtype() {
        return Err(ActivationError::GradientMismatch);
    }
    let storage = match input.numeric_dtype() {
        NumericDType::F32 => NumericStorage::F32(derivatives(
            input
                .as_f32_slice()
                .ok_or(ActivationError::UnsupportedPrecision)?,
            dy.as_f32_slice()
                .ok_or(ActivationError::UnsupportedPrecision)?,
            operation,
        )),
        NumericDType::F64 => NumericStorage::F64(derivatives(
            input
                .as_f64_slice()
                .ok_or(ActivationError::UnsupportedPrecision)?,
            dy.as_f64_slice()
                .ok_or(ActivationError::UnsupportedPrecision)?,
            operation,
        )),
        _ => return Err(ActivationError::UnsupportedPrecision),
    };
    Tensor::from_numeric_storage(storage, input.shape().to_vec()).map_err(ActivationError::Storage)
}

fn values<T: Real>(input: &[T], operation: Activation) -> Vec<T> {
    input
        .iter()
        .map(|&value| match operation {
            Activation::Relu => {
                if value.is_nan() || value > T::zero() {
                    value
                } else {
                    T::zero()
                }
            }
            Activation::Elu { alpha } => {
                if value >= T::zero() {
                    value
                } else {
                    T::from_f64(alpha) * (value.exp() - T::one())
                }
            }
            Activation::Gelu { approximation } => gelu_value(value, approximation),
        })
        .collect()
}

fn derivatives<T: Real>(input: &[T], dy: &[T], operation: Activation) -> Vec<T> {
    input
        .iter()
        .zip(dy)
        .map(|(&value, &gradient)| {
            gradient
                * match operation {
                    Activation::Relu => {
                        if value.is_nan() {
                            value
                        } else if value > T::zero() {
                            T::one()
                        } else {
                            T::zero()
                        }
                    }
                    Activation::Elu { alpha } => {
                        if value >= T::zero() {
                            T::one()
                        } else {
                            T::from_f64(alpha) * value.exp()
                        }
                    }
                    Activation::Gelu { approximation } => gelu_derivative(value, approximation),
                }
        })
        .collect()
}

const GELU_CUBIC: f64 = 0.044715;
const SQRT_2_OVER_PI: f64 = 0.7978845608028654;
const INV_SQRT_2_PI: f64 = 0.3989422804014327;

fn gelu_cdf<T: Real>(value: T) -> T {
    // Use the complementary error function to retain the negative tail.
    T::from_f64(0.5) * ((T::from_f64(-std::f64::consts::FRAC_1_SQRT_2) * value).erfc())
}

fn gelu_tanh<T: Real>(value: T) -> T {
    (T::from_f64(SQRT_2_OVER_PI) * (value + T::from_f64(GELU_CUBIC) * value * value * value)).tanh()
}

fn gelu_value<T: Real>(value: T, approximation: DeepLearningGeluApproximation) -> T {
    if value == T::from_f64(f64::NEG_INFINITY) {
        // The activation's negative-side limit avoids an infinity-times-zero NaN.
        return T::from_f64(-0.0);
    }
    let cdf = match approximation {
        DeepLearningGeluApproximation::Exact => gelu_cdf(value),
        DeepLearningGeluApproximation::Tanh => T::from_f64(0.5) * (T::one() + gelu_tanh(value)),
    };
    value * cdf
}

fn gelu_derivative<T: Real>(value: T, approximation: DeepLearningGeluApproximation) -> T {
    if !value.is_finite() {
        return if value.is_nan() {
            value
        } else if value > T::zero() {
            T::one()
        } else {
            T::zero()
        };
    }
    match approximation {
        DeepLearningGeluApproximation::Exact => {
            let density = T::from_f64(INV_SQRT_2_PI) * (T::from_f64(-0.5) * value * value).exp();
            gelu_cdf(value) + value * density
        }
        DeepLearningGeluApproximation::Tanh => {
            let tanh = gelu_tanh(value);
            let cdf = T::from_f64(0.5) * (T::one() + tanh);
            let tangent = T::one() - tanh * tanh;
            if tangent == T::zero() {
                // A saturated tanh already has its limiting slope. Avoid
                // multiplying zero by an overflowing cubic derivative.
                return cdf;
            }
            cdf + T::from_f64(0.5 * SQRT_2_OVER_PI)
                * value
                * tangent
                * (T::one() + T::from_f64(3.0 * GELU_CUBIC) * value * value)
        }
    }
}

#[cfg(test)]
mod tests;
