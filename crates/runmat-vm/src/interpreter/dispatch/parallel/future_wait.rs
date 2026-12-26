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
            automatic_statement,
        } => {
            let mut arguments = build_user_function_expand_multi_args(
                stack,
                args,
                sequence_state,
                &execution.runtime,
            )
            .await?
            .with_unbounded_values(|values| values)?;
            if !runmat_builtins::FETCH_OUTPUTS_DESCRIPTOR.accepts_counts(arguments.len(), 0) {
                return Err(crate::interpreter::errors::mex(
                    "RunMat:fetchOutputs:InvalidInput",
                    "fetchOutputs requires a future followed by complete name-value pairs",
                ));
            }
            let futures = arguments.remove(0);
            if (matches!(futures, Value::Job(_))
                || runmat_runtime::parallel::cluster::job_group::is_job(&futures))
                && !arguments.is_empty()
            {
                return Err(crate::interpreter::errors::mex(
                    "RunMat:fetchOutputs:InvalidJobOptions",
                    "fetchOutputs(job) does not accept future-array name-value options",
                ));
            }
            let uniform_output = tasks::fetch_outputs_options(&arguments)?;
            if *automatic_statement {
                // MATLAB calls a statement `fetchOutputs(F);` at nargout = 0:
                // the first output becomes ans when every future has one; a
                // zero-output future returns nothing.
                let count = tasks::statement_output_count(&futures);
                let outputs =
                    tasks::fetch_outputs(execution, &futures, count, uniform_output).await?;
                sequence_state.stage_automatic_statement(outputs.into_optional_first()?)?;
                return Ok(Some(DispatchHandled::Generic(
                    DispatchDecision::FallThrough,
                )));
            }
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
        Instr::WaitFutures {
            args,
            requested_outputs,
        } => {
            let arguments = build_user_function_expand_multi_args(
                stack,
                args,
                sequence_state,
                &execution.runtime,
            )
            .await?
            .with_unbounded_values(|values| values)?;
            let futures = arguments
                .first()
                .and_then(runmat_runtime::parallel::future::output_tasks);
            let Some(futures) = futures else {
                // Jobs, timers and devices keep their ordinary `wait`.
                let outputs = crate::call::call_builtin_async_with_outputs(
                    &execution.runtime,
                    "wait",
                    &arguments,
                    *requested_outputs,
                )
                .await?;
                super::calls::publish_rooted_fixed_outputs(stack, outputs, *requested_outputs)?;
                return Ok(Some(DispatchHandled::Generic(
                    DispatchDecision::FallThrough,
                )));
            };
            let (state, timeout) = tasks::future_wait_options(&arguments[1..])?;
            if *requested_outputs > usize::from(timeout.is_some()) {
                return Err(crate::interpreter::errors::mex(
                    "RunMat:wait:TooManyOutputs",
                    "only tf = wait(F,state,timeout) returns an output",
                ));
            }
            let reached = tasks::wait_futures(execution, &futures, state, timeout).await?;
            let outputs = if *requested_outputs == 1 {
                runmat_value::ValueSequence::single(Value::Bool(reached))
                    .map_err(runmat_runtime::sequence::sequence_error_to_runtime)?
            } else {
                runmat_value::ValueSequence::empty()
            };
            super::calls::publish_rooted_fixed_outputs(
                stack,
                runmat_runtime::execution::RootedValueSequence::in_context(
                    outputs,
                    &execution.runtime,
                )?,
                *requested_outputs,
            )?;
        }
        _ => return Ok(None),
    }
    Ok(Some(DispatchHandled::Generic(
        DispatchDecision::FallThrough,
    )))
}
