//! The `details` builtin: one detailed report of any array on the console.

use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use crate::execution::RootedValueSequence;
use crate::BuiltinResult;
use runmat_builtins::{
    DETAILS_DESCRIPTOR, DETAILS_ERROR_ARGUMENTS, DETAILS_ERROR_TOO_MANY_OUTPUTS,
};

#[runmat_macros::runtime_builtin(
    name = "details",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    output_sequence = true,
    builtin_path = "crate::builtins::io::disp::render::objects::invocation"
)]
async fn details_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValueSequence> {
    if arguments.len() != 1 {
        return Err(crate::runtime_error::semantic_error(
            DETAILS_ERROR_ARGUMENTS
                .identifier
                .expect("details error identifier"),
            DETAILS_ERROR_ARGUMENTS.message,
        ));
    }
    crate::output_count::validate_fixed_form_outputs(
        &DETAILS_DESCRIPTOR,
        &DETAILS_ERROR_TOO_MANY_OUTPUTS,
        "details",
        arguments.len(),
        requested_outputs,
    )?;
    let runtime = runtime.ok_or_else(|| {
        crate::runtime_error::semantic_error(
            "RunMat:details:RuntimeContextUnavailable",
            "details requires a selected Runtime session",
        )
    })?;
    // The selected input retains its original roots until the report finishes.
    // The report owner captures the same runtime and console scope.
    super::report::prepare_retained_report(&runtime, &arguments)?.await?;
    Ok(RootedValueSequence::empty())
}

/// The registered `details` binding, for tests that call it with an exact
/// runtime context.
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) fn details_binding() -> crate::builtin::RuntimeBuiltinBinding {
    crate::builtin::runtime_builtin_bindings()
        .into_iter()
        .find(|binding| binding.identity.builtin.name == "details")
        .expect("details is registered")
}
