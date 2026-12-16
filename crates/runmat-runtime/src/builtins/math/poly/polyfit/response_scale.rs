//! Independent real and imaginary response scales for real-basis least squares.

use super::{solver::stable_l2, Complex64, PolyfitKernelError, PolyfitKernelResult};

#[derive(Clone, Copy)]
pub(super) struct ResponseScale {
    pub real: f64,
    pub imaginary: f64,
}

impl ResponseScale {
    pub fn from_values(values: &[Complex64]) -> Self {
        let magnitude = |component: fn(&Complex64) -> f64| {
            let largest = values
                .iter()
                .map(component)
                .map(f64::abs)
                .fold(0.0, f64::max);
            if largest == 0.0 {
                1.0
            } else {
                largest
            }
        };
        Self {
            real: magnitude(|value| value.re),
            imaginary: magnitude(|value| value.im),
        }
    }

    pub fn normalize(self, value: &Complex64) -> Complex64 {
        Complex64::new(value.re / self.real, value.im / self.imaginary)
    }

    pub fn residual_norm(self, residuals: &[Complex64]) -> PolyfitKernelResult<f64> {
        let norm = stable_l2(
            residuals
                .iter()
                .flat_map(|value| [value.re * self.real, value.im * self.imaginary]),
        );
        if norm.is_finite() {
            Ok(norm)
        } else {
            Err(PolyfitKernelError::input(
                "polyfit: requested residual norm exceeds finite output range",
            ))
        }
    }
}

#[cfg(test)]
#[path = "response_scale_tests.rs"]
mod tests;
