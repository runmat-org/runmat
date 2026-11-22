//! Canonical selected continuation for staged `details`; no name registration.

use crate::builtin::{
    admitted_builtin_future_with, continuation_layout_for, rejected_builtin_future,
    BuiltinContinuationInput, RuntimeBuiltinBinding, RuntimeBuiltinFuture,
    RuntimeBuiltinInvocation,
};
use crate::execution::RootedValueSequence;
use crate::BuiltinResult;
use runmat_builtins::{
    BuiltinBindingIdentity, BuiltinCatalogIdentity, DETAILS_ERROR_ARGUMENTS,
    DETAILS_ERROR_TOO_MANY_OUTPUTS, DETAILS_STAGED_DESCRIPTOR,
};

pub(crate) const DETAILS_STAGED_BINDING: RuntimeBuiltinBinding = RuntimeBuiltinBinding::new(
    BuiltinBindingIdentity {
        builtin: BuiltinCatalogIdentity { name: "details" },
        variant: "default",
    },
    invoke_details,
)
.with_continuation_layout(|| continuation_layout_for(execute_details));

fn invoke_details(invocation: RuntimeBuiltinInvocation<'_>) -> RuntimeBuiltinFuture {
    if invocation.args.len() != 1 {
        return rejected_builtin_future(crate::runtime_error::semantic_error(
            DETAILS_ERROR_ARGUMENTS
                .identifier
                .expect("details error identifier"),
            DETAILS_ERROR_ARGUMENTS.message,
        ));
    }
    if let Err(error) = crate::output_count::validate_fixed_form_outputs(
        &DETAILS_STAGED_DESCRIPTOR,
        &DETAILS_ERROR_TOO_MANY_OUTPUTS,
        "details",
        invocation.args.len(),
        invocation.requested_outputs,
    ) {
        return rejected_builtin_future(error);
    }
    let input = match invocation.into_continuation_input() {
        Ok(input) => input,
        Err(error) => return rejected_builtin_future(error),
    };
    admitted_builtin_future_with(input.context.clone(), "details", move |_| {
        execute_details(input)
    })
}

async fn execute_details(input: BuiltinContinuationInput) -> BuiltinResult<RootedValueSequence> {
    let runtime = input.context.as_ref().ok_or_else(|| {
        crate::runtime_error::semantic_error(
            "RunMat:details:RuntimeContextUnavailable",
            "details requires a selected Runtime session",
        )
    })?;
    // The selected input retains its original roots until the report finishes.
    // The existing report owner captures the same runtime and console scope.
    super::report::prepare_retained_report(runtime, &input.args)?.await?;
    Ok(RootedValueSequence::empty())
}
