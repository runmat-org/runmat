//! Pool creation and inspection.
use super::*;

#[inline(never)]
pub(super) fn suspend<'a>(state: ParallelDispatchState<'a>) -> ParallelDispatchFuture<'a> {
    let execution = state.context.execution;
    control::admit(&execution.runtime, move || dispatch(state))
}

async fn dispatch(state: ParallelDispatchState<'_>) -> ParallelDispatchResult {
    let ParallelDispatchState {
        instr,
        stack,
        sequence_state,
        context,
        ..
    } = state;
    let ParallelDispatchContext { execution, .. } = context;
    match instr {
        Instr::EnsurePool(args) => {
            let arguments = build_user_function_expand_multi_args(
                stack,
                args,
                sequence_state,
                &execution.runtime,
            )
            .await?
            .with_unbounded_values(|values| values)?;
            let value = runmat_runtime::parallel::pool::ensure(
                &execution.runtime,
                runmat_runtime::call::FunctionArgumentView::from_slice(&arguments),
            )
            .await?;
            stack.try_push(value)?;
        }
        Instr::CurrentPool(args) => {
            let arguments = build_user_function_expand_multi_args(
                stack,
                args,
                sequence_state,
                &execution.runtime,
            )
            .await?
            .with_unbounded_values(|values| values)?;
            stack.try_push(runmat_runtime::parallel::pool::current(
                &execution.runtime,
                runmat_runtime::call::FunctionArgumentView::from_slice(&arguments),
            )?)?;
        }
        _ => return Ok(None),
    }
    Ok(Some(DispatchHandled::Generic(
        DispatchDecision::FallThrough,
    )))
}
