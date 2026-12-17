use super::*;

pub(super) async fn dispatch(
    ctx: CallDispatchContext<'_>,
) -> Result<Option<DispatchHandled>, RuntimeError> {
    let CallDispatchContext {
        instr,
        pc,
        stack,
        vars,
        sequence_register,
        context,
        imports,
        span,
        source_id,
        source_ref,
        call_arg_spans,
        function_registry,
        current_function_name,
        ..
    } = ctx;
    match instr {
        Instr::CallWorkspaceFirstMulti {
            name,
            identity,
            fallback_policy,
            bare_identifier,
            arg_count,
            out_count,
            statement_echo,
        } => {
            let command_span = calls::selected_build_tool_command_span(
                &context.runtime,
                identity,
                *out_count,
                source_ref,
                span,
                *arg_count,
            );
            let args = crate::call::builtins::collect_call_args(stack, *arg_count)?;
            let sequence = handle_workspace_first_prepared_call(
                calls::WorkspaceFirstCallContext {
                    instr,
                    pc,
                    runtime: &context.runtime,
                    process_driver: context.process_driver.clone(),
                    workspace_name: name,
                    identity: identity.clone(),
                    fallback_policy: *fallback_policy,
                    bare_identifier: *bare_identifier,
                    out_count: *out_count,
                    statement_echo: *statement_echo,
                    source_id,
                    source_ref,
                    command_span,
                    call_arg_spans: call_arg_spans.as_ref().cloned(),
                    current_function_name,
                    imports: imports.as_slice(),
                    function_registry,
                },
                args,
            )
            .await?;
            calls::publish_rooted_fixed_outputs(stack, sequence, out_count)?;
            Ok(Some(DispatchHandled::Generic(
                DispatchDecision::FallThrough,
            )))
        }
        Instr::CallWorkspaceFirstMultiUsingOutputSlot {
            name,
            identity,
            fallback_policy,
            bare_identifier,
            arg_count,
            out_count_slot,
        } => {
            let out_count = requested_outputs_from_slot(vars, *out_count_slot)?;
            let args = crate::call::builtins::collect_call_args(stack, *arg_count)?;
            let sequence = handle_workspace_first_prepared_call(
                calls::WorkspaceFirstCallContext {
                    instr,
                    pc,
                    runtime: &context.runtime,
                    process_driver: context.process_driver.clone(),
                    workspace_name: name,
                    identity: identity.clone(),
                    fallback_policy: *fallback_policy,
                    bare_identifier: *bare_identifier,
                    out_count,
                    statement_echo: false,
                    source_id,
                    source_ref,
                    command_span: None,
                    call_arg_spans: call_arg_spans.as_ref().cloned(),
                    current_function_name,
                    imports: imports.as_slice(),
                    function_registry,
                },
                args,
            )
            .await?;
            sequence_register.stage_rooted_call_output_sequence(stack, sequence)?;
            Ok(Some(DispatchHandled::Generic(
                DispatchDecision::FallThrough,
            )))
        }
        _ => Ok(None),
    }
}
