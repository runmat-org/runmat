//! Future waiting and result publication.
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
        Instr::Await => {
            let value = pop(stack, "await instruction expected a value on the stack")?;
            tasks::await_value(execution, value)
                .await?
                .with_owned(|value| stack.try_push(value))?;
        }
        Instr::FetchOutputs {
            args,
            requested_outputs,
        } => {
            let mut arguments = build_user_function_expand_multi_args(
                stack,
                args,
                sequence_state,
                &execution.runtime,
            )
            .await?
            .with_unbounded_values(|values| values)?;
            if arguments.is_empty() || !(arguments.len() - 1).is_multiple_of(2) {
                return Err(crate::interpreter::errors::mex(
                    "RunMat:fetchOutputs:InvalidInput",
                    "fetchOutputs requires a future followed by complete name-value pairs",
                ));
            }
            let futures = arguments.remove(0);
            if matches!(futures, Value::Job(_)) && !arguments.is_empty() {
                return Err(crate::interpreter::errors::mex(
                    "RunMat:fetchOutputs:InvalidJobOptions",
                    "fetchOutputs(job) does not accept future-array name-value options",
                ));
            }
            let uniform_output = tasks::fetch_outputs_options(&arguments)?;
            super::calls::publish_rooted_fixed_outputs(
                stack,
                tasks::fetch_outputs(execution, &futures, *requested_outputs, uniform_output)
                    .await?,
                *requested_outputs,
            )?;
        }
        Instr::FetchNext {
            args,
            requested_outputs,
        } => {
            let mut arguments = build_user_function_expand_multi_args(
                stack,
                args,
                sequence_state,
                &execution.runtime,
            )
            .await?
            .with_unbounded_values(|values| values)?
            .into_iter();
            let (Some(futures), timeout, None) =
                (arguments.next(), arguments.next(), arguments.next())
            else {
                return Err(crate::interpreter::errors::mex(
                    "RunMat:fetchNext:InvalidInput",
                    "fetchNext requires a future array and optional timeout",
                ));
            };
            let timeout = timeout.map(tasks::timeout_seconds).transpose()?;
            super::calls::publish_rooted_fixed_outputs(
                stack,
                tasks::fetch_next(execution, &futures, timeout, *requested_outputs).await?,
                *requested_outputs,
            )?;
        }
        _ => return Ok(None),
    }
    Ok(Some(DispatchHandled::Generic(
        DispatchDecision::FallThrough,
    )))
}
