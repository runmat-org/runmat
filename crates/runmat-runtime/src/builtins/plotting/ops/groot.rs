//! MATLAB-compatible `groot` builtin.

use runmat_builtins::{GROOT_DESCRIPTOR, GROOT_ERROR_TOO_MANY_OUTPUTS};

use runmat_macros::runtime_builtin;

#[runtime_builtin(
    name = "groot",
    binding_variant = "default",
    builtin_path = "crate::builtins::plotting::groot"
)]
pub fn groot_builtin() -> crate::BuiltinResult<f64> {
    crate::output_count::validate_fixed_outputs(
        &GROOT_DESCRIPTOR,
        &GROOT_ERROR_TOO_MANY_OUTPUTS,
        "groot",
    )
    .map_err(super::coordinate_admission::terminal)?;
    Ok(0.0)
}

#[cfg(test)]
#[path = "groot_tests.rs"]
mod tests;
