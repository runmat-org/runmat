//! Current figure lookup, ensuring the shared figure state exists.
use super::state;
use runmat_builtins::{GCF_DESCRIPTOR, GCF_ERROR_TOO_MANY_OUTPUTS};

#[runmat_macros::runtime_builtin(
    name = "gcf",
    binding_variant = "default",
    builtin_path = "crate::builtins::plotting::gcf"
)]
pub fn gcf_builtin() -> crate::BuiltinResult<runmat_value::Value> {
    crate::output_count::validate_fixed_outputs(
        &GCF_DESCRIPTOR,
        &GCF_ERROR_TOO_MANY_OUTPUTS,
        "gcf",
    )?;
    let handle = state::current_figure_handle();
    // Shared selection creates missing state and emits Created once, without
    // bypassing host observers or forcing pixel presentation.
    let receiver = state::select_figure_identity(handle)
        .ok_or_else(|| super::plotting_error("gcf", "missing figure identity"))?;
    state::retain_figure_object(receiver, crate::context::legacy::active().as_ref(), "gcf")
}

#[cfg(test)]
#[path = "gcf/tests.rs"]
mod tests;
