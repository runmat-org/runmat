//! Ordinary real POWER's represented finite even-integral control theorem.
//! Call only after the selected real-domain and arithmetic receipts agree
//! with the exact original scalar bits and operand identities.

use runmat_accelerate_api::PowerScalarControl;

pub(super) fn even_integral_control(control: PowerScalarControl) -> bool {
    let exponent = control.value();
    exponent.is_finite() && exponent.fract() == 0.0 && exponent % 2.0 == 0.0
}

#[cfg(test)]
#[path = "sign_tests.rs"]
mod tests;
