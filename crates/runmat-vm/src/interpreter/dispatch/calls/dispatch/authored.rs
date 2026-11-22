use super::*;

pub(super) async fn dispatch(
    ctx: CallDispatchContext<'_>,
) -> Result<Option<DispatchHandled>, RuntimeError> {
    let CallDispatchContext {
        instr,
        stack,
        vars,
        sequence_register,
        context,
        source_id,
        call_arg_spans,
        function_registry,
        ..
    } = ctx;
    match instr {
        Instr::CallAuthoredFree {
            target,
            workspace_first,
            specs,
            layout,
            outputs,
        } => {
            use crate::bytecode::instr::{AuthoredFreeCallOutputs, AuthoredFreeCallTarget};
            use runmat_runtime::object::protocol::WorkspaceBuiltinArguments;

            instr.validate_authored_free_call().map_err(|message| {
                runmat_runtime::runtime_error::semantic_error(
                    "RunMat:Call:AuthoredArguments",
                    message,
                )
            })?;
            let (out_count, publication) = match outputs {
                AuthoredFreeCallOutputs::Fixed(count) => (*count, OutputPublication::Fixed(*count)),
                AuthoredFreeCallOutputs::FromSlot(slot) => (
                    requested_outputs_from_slot(vars, *slot)?,
                    OutputPublication::Sequence,
                ),
            };
            let name = target.name();
            let runtime = &context.runtime;
            let result = if let Some(base) = (*workspace_first)
                .then(|| crate::runtime::workspace::workspace_lookup(name))
                .flatten()
            {
                // Name shadowing remains indexing, never a typed receiver
                // invocation. Keep the established value-only indexing path.
                let invoke = |args| async move {
                    let _callsite = runmat_runtime::callsite::push_callsite_spans(
                        source_id,
                        call_arg_spans.as_ref().cloned(),
                    )?;
                    let _outputs = runmat_runtime::output_context::push_output_count(out_count);
                    super::super::super::indexing::paren_index_sequence(
                        runtime,
                        base,
                        args,
                        out_count,
                        function_registry,
                    )
                    .await
                };
                if specs.iter().all(|spec| {
                    matches!(spec, runmat_runtime::call::arguments::ArgumentSpec::Single)
                }) {
                    invoke(crate::call::builtins::collect_call_args(
                        stack,
                        specs.len(),
                    )?)
                    .await?
                } else {
                    let args = build_user_function_expand_multi_args(
                        stack,
                        specs,
                        sequence_register,
                        runtime,
                    )
                    .await?;
                    args.with_unbounded_values_async(invoke).await??
                }
            } else {
                let arguments = crate::call::shared::build_authored_args_from_specs(
                    stack,
                    specs,
                    layout,
                    sequence_register,
                    runtime,
                )
                .await?;
                let builtin = match target {
                    AuthoredFreeCallTarget::WorkspaceRun => {
                        runmat_builtins::DynamicWorkspaceBuiltin::Run
                    }
                };
                let result = crate::call::builtins::execute_dynamic_workspace_builtin(
                    runtime,
                    WorkspaceBuiltinArguments::Retained(&arguments),
                    builtin,
                    out_count,
                    function_registry,
                    crate::call::builtins::DynamicBuiltinSource {
                        source_id,
                        driver: context.process_driver.clone(),
                        dynamic_admission: None,
                    },
                )
                .await?;
                result.try_map_owned(
                    runmat_runtime::call::arguments::adapt_legacy_builtin_result,
                    |error| error.into_runtime_error(),
                )?
            };
            match publication {
                OutputPublication::Fixed(count) => {
                    calls::publish_rooted_fixed_outputs(stack, result, count)?
                }
                OutputPublication::Sequence => {
                    sequence_register.stage_rooted_call_output_sequence(stack, result)?
                }
            }
            Ok(Some(DispatchHandled::Generic(
                DispatchDecision::FallThrough,
            )))
        }
        _ => unreachable!("authored call dispatcher received another instruction"),
    }
}
