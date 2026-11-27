//! Execute the retained registration after its normal instance override.
use super::*;
use futures::future::Either;

pub(super) fn execute(
    request: Request<'_>,
    selected: selection::SelectedRegisteredBuiltin,
) -> impl Future<Output = Result<Option<RootedValueSequence>, RuntimeError>> + '_ {
    crate::execution::after_result(
        async move {
            let instance = if request.policy == RetainedDispatchPolicy::Normal
                && !selected
                    .implementation
                    .is_handle_validity_query(request.args.first())
            {
                try_call_retained_instance_method_sequence(
                    request.name,
                    &request.args,
                    request.output_count,
                    request.context.as_ref(),
                )
                .await?
            } else {
                None
            };
            Ok((request, selected, instance))
        },
        |(request, selected, instance)| match instance {
            Some(result) => Either::Left(std::future::ready(
                compatibility_checked_builtin_sequence(request.name, request.args.view(), result)
                    .map(Some),
            )),
            None => Either::Right(registered(request, selected)),
        },
    )
}

#[inline(always)]
fn registered(
    request: Request<'_>,
    selected: selection::SelectedRegisteredBuiltin,
) -> impl Future<Output = Result<Option<RootedValueSequence>, RuntimeError>> + '_ {
    // Retire override and preparation frames before polling numerical work.
    // Request retains the original roots, output guard and observation owner
    // across both transitions; this adds no continuation allocation.
    crate::execution::after_result(
        async move {
            let prepared = preparation::prepare_retained_selected(
                selected.origin,
                request.name,
                request.args.fork(),
                request.context.as_ref(),
            )
            .await?;
            Ok((request, selected, prepared))
        },
        |(request, selected, prepared)| execute_prepared(request, selected, prepared),
    )
}

// Capture Request as a whole async-function argument. Field-wise capture in
// an async closure can retire its unused output guard before execution begins.
async fn execute_prepared(
    mut request: Request<'_>,
    selected: selection::SelectedRegisteredBuiltin,
    prepared: crate::call::BuiltinArguments,
) -> Result<Option<RootedValueSequence>, RuntimeError> {
    let result = selected_execution::execute_retained(
        selected.implementation,
        prepared,
        request.context.take(),
        request.output_count,
        request.observation.as_deref(),
        selected.authority,
    )
    .await?;
    let result = nargout_zero_outputs(request.name, request.output_count, result);
    compatibility_checked_builtin_sequence(request.name, request.args.view(), result).map(Some)
}

/// A builtin called with nargout = 0 hands back only an output it produces at
/// nargout = 0. A builtin whose catalog contract has no output at nargout = 0
/// (`suppress_auto_output`, or every signature returns nothing), such as
/// `wait`, `disp` or `fprintf`, returns nothing there, whatever placeholder
/// value its body returns; a statement call then leaves ans unchanged (MATLAB
/// R2026a nargout Tips; the ans reference page). Builtins whose nargout = 0
/// form returns a value (`sin(0)` assigns ans) keep it.
fn nargout_zero_outputs(
    name: &str,
    output_count: Option<usize>,
    result: RootedValueSequence,
) -> RootedValueSequence {
    let nargout_zero = match output_count {
        Some(count) => count == 0,
        None => crate::output_context::requested_output_count() == Some(0),
    };
    if nargout_zero
        && !result.value().is_empty()
        && (runmat_builtins::suppresses_auto_output(name)
            || runmat_builtins::builtin_declares_zero_outputs(name))
    {
        return RootedValueSequence::empty();
    }
    result
}
