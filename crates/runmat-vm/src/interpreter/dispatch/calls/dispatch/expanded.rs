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
        imports,
        pc,
        source_id,
        source_ref,
        call_arg_spans,
        function_registry,
        current_function_name,
        invocation_arity,
        ..
    } = ctx;
    match instr {
        Instr::CallAutomaticStatement {
            identity,
            fallback_policy,
            workspace_name,
            specs,
            requested_outputs,
            capture_slots,
        } => {
            let out_count = *requested_outputs;
            if let (0, runmat_types::CallableIdentity::Builtin(id)) = (out_count, identity) {
                // A builtin statement call runs on the ordinary builtin route
                // with nargout = 0; an output it produces there becomes ans.
                // Expanded arguments (`f(c{:})`) become ordinary operands first.
                let arg_count = if specs.iter().all(|spec| {
                    matches!(spec, runmat_runtime::call::arguments::ArgumentSpec::Single)
                }) {
                    specs.len()
                } else {
                    let args = calls::build_builtin_expand_multi_args(
                        stack,
                        specs,
                        sequence_register,
                        &context.runtime,
                    )
                    .await?;
                    args.with_unbounded_values(|values| {
                        let count = values.len();
                        for value in values {
                            stack.try_push(value)?;
                        }
                        Ok::<_, RuntimeError>(count)
                    })??
                };
                let result = calls::handle_builtin_statement_call(calls::BuiltinCallContext {
                    runtime: &context.runtime,
                    process_driver: context.process_driver.clone(),
                    stack,
                    name: &id.0,
                    arg_count,
                    source_id,
                    call_arg_spans: call_arg_spans.as_ref().cloned(),
                    imports: imports.as_slice(),
                    invocation_arity,
                    function_registry,
                    current_function_name,
                    pc,
                })
                .await?;
                sequence_register.stage_automatic_statement(result)?;
                return Ok(Some(DispatchHandled::Generic(
                    DispatchDecision::FallThrough,
                )));
            }
            if let (
                Some(capture_slots),
                runmat_hir::CallableIdentity::BoundFunction(function),
                None,
            ) = (capture_slots, identity, workspace_name)
            {
                // A nested function called as a statement takes the same
                // shared lexical captures as `CallSemanticNestedFunctionMulti`
                // and writes them back to the caller's slots afterwards.
                let args = if specs.iter().all(|spec| {
                    matches!(spec, runmat_runtime::call::arguments::ArgumentSpec::Single)
                }) {
                    crate::call::builtins::collect_call_args(stack, specs.len())?
                } else {
                    build_user_function_expand_multi_args(
                        stack,
                        specs,
                        sequence_register,
                        &context.runtime,
                    )
                    .await?
                    .with_unbounded_values(|values| values)?
                };
                let mut call_args = Vec::with_capacity(capture_slots.len() + args.len());
                for slot in capture_slots {
                    crate::interpreter::dispatch::lexical::refresh(context, vars, *slot)?;
                    call_args.push(
                        vars.get(*slot)
                            .map(|value| value.clone())
                            .unwrap_or(Value::Num(0.0)),
                    );
                }
                call_args.extend(args);
                // Rooted for the call, as the ordinary nested call keeps them.
                let call_args = runmat_runtime::execution::RootedValues::new(call_args)
                    .map_err(|error| error.into_runtime_error())?;
                let _output_guard = runmat_runtime::output_context::push_output_count(out_count);
                let _function_input_callsite_guard =
                    runmat_runtime::callsite::push_function_input_callsite_spans(
                        source_id,
                        call_arg_spans.as_ref().cloned(),
                    )?;
                let (result, updated_captures) =
                    crate::interpreter::runner::invoke_semantic_function_value_with_capture_updates(
                        function.0,
                        call_args.values(),
                        out_count,
                        function_registry,
                        context.runtime.clone(),
                        context.process_driver.clone(),
                        context.lexical_environment.clone(),
                    )
                    .await?;
                updated_captures.with_unbounded_values(|captures| {
                    if context.lexical_environment.is_some() {
                        return Ok::<_, RuntimeError>(());
                    }
                    for (slot, value) in capture_slots.iter().zip(captures.into_iter()) {
                        if *slot < vars.len() {
                            crate::runtime::workspace::commit_workspace_slot_value(
                                vars, *slot, None, value,
                            )?;
                        }
                    }
                    Ok::<_, RuntimeError>(())
                })??;
                let result = if result.value().is_empty() {
                    None
                } else {
                    Some(result.try_into_single()?)
                };
                sequence_register.stage_automatic_statement(result)?;
                return Ok(Some(DispatchHandled::Generic(
                    DispatchDecision::FallThrough,
                )));
            }
            // The statement route binds the callee as the ordinary call does:
            // a nested function keeps its static lexical binding.
            let bound = match identity {
                runmat_hir::CallableIdentity::BoundFunction(function) => {
                    calls::selected_static_call_binding(&context.runtime, instr, pc, *function)?
                        .or_else(|| function_registry.static_binding(*function))
                }
                runmat_hir::CallableIdentity::AnonymousFunction(function)
                | runmat_hir::CallableIdentity::ExternalFunction { function, .. } => {
                    calls::selected_static_call_binding(&context.runtime, instr, pc, *function)?
                }
                _ => None,
            };
            let invoke = |args| async move {
                if let Some(workspace_name) = workspace_name {
                    return calls::handle_workspace_first_prepared_call_with_output_use(
                        calls::WorkspaceFirstCallContext {
                            instr,
                            pc,
                            runtime: &context.runtime,
                            process_driver: context.process_driver.clone(),
                            workspace_name,
                            identity: identity.clone(),
                            fallback_policy: *fallback_policy,
                            bare_identifier: false,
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
                        true,
                    )
                    .await;
                }
                calls::handle_prepared_user_call_with_output_use(
                    calls::UserCallContext {
                        runtime: &context.runtime,
                        process_driver: context.process_driver.clone(),
                        identity: identity.clone(),
                        bound: bound.clone(),
                        fallback_policy: *fallback_policy,
                        out_count,
                        source_id,
                        source_ref,
                        call_arg_spans: call_arg_spans.as_ref().cloned(),
                        current_function_name,
                        imports: imports.as_slice(),
                    },
                    args,
                    true,
                    None,
                )
                .await
            };
            // The ordinary non-expanding call does not use the expansion
            // owner's unbounded Vec conversion. Preserve that ingress for
            // workspace/import shadows that already work in a finite Runtime.
            let result = if specs
                .iter()
                .all(|spec| matches!(spec, runmat_runtime::call::arguments::ArgumentSpec::Single))
            {
                let args = crate::call::builtins::collect_call_args(stack, specs.len())?;
                invoke(args).await?
            } else {
                let args = build_user_function_expand_multi_args(
                    stack,
                    specs,
                    sequence_register,
                    &context.runtime,
                )
                .await?;
                args.with_unbounded_values_async(invoke).await??
            };
            let result = if result.value().is_empty() {
                None
            } else {
                Some(result.try_into_single()?)
            };
            sequence_register.stage_automatic_statement(result)?;
            Ok(Some(DispatchHandled::Generic(
                DispatchDecision::FallThrough,
            )))
        }
        Instr::CallBuiltinExpandMultiOutput(..)
        | Instr::CallBuiltinExpandMultiOutputUsingOutputSlot(..) => {
            // Resolve a dynamic output count before consuming captured inputs
            // or performing the builtin call.
            let (name, specs, out_count, publication) = match instr {
                Instr::CallBuiltinExpandMultiOutput(name, specs, out_count) => (
                    name,
                    specs,
                    *out_count,
                    OutputPublication::Fixed(*out_count),
                ),
                Instr::CallBuiltinExpandMultiOutputUsingOutputSlot(name, specs, slot) => (
                    name,
                    specs,
                    requested_outputs_from_slot(vars, *slot)?,
                    OutputPublication::Sequence,
                ),
                _ => unreachable!(),
            };
            let args =
                build_builtin_expand_multi_args(stack, specs, sequence_register, &context.runtime)
                    .await?;
            let _output_guard = runmat_runtime::output_context::push_output_count(out_count);
            let result = if crate::call::builtins::is_vm_intrinsic_builtin(name) {
                // nargin/nargout are VM intrinsics with no runtime builtin
                // entry. An argument that expands, such as
                // `nargin(listener.Callback)`, reaches them on this path.
                for value in args.values() {
                    stack.try_push(value.clone())?;
                }
                crate::call::builtins::vm_intrinsic_builtin(
                    &context.runtime,
                    stack,
                    name,
                    args.values().len(),
                    invocation_arity,
                    function_registry,
                )
                .and_then(runmat_runtime::call::arguments::adapt_legacy_builtin_result)
                .and_then(calls::root_sequence)?
            } else if let Some(result) = runmat_runtime::user_functions::try_path_override(
                &context.runtime,
                name,
                args.values(),
                out_count,
            )
            .await?
            {
                result
            } else {
                crate::call::call_builtin_async_with_outputs(
                    &context.runtime,
                    name,
                    args.values(),
                    out_count,
                )
                .await?
            };
            match publication {
                OutputPublication::Fixed(count) => {
                    calls::publish_rooted_fixed_outputs(stack, result, count)?
                }
                OutputPublication::Sequence => {
                    sequence_register.stage_rooted_call_output_sequence(stack, result)?;
                }
            }
            Ok(Some(DispatchHandled::Generic(
                DispatchDecision::FallThrough,
            )))
        }
        Instr::CallSuperConstructorExpandMultiOutput {
            current_class,
            super_class,
            specs,
            out_count,
        } => {
            let args = build_user_function_expand_multi_args(
                stack,
                specs,
                sequence_register,
                &context.runtime,
            )
            .await?;
            let _output_guard = runmat_runtime::output_context::push_output_count(*out_count);
            let result = args
                .with_unbounded_values_async(|args| async move {
                    runmat_runtime::call_super_constructor(
                        &context.runtime,
                        current_class.clone(),
                        super_class.clone(),
                        args,
                    )
                    .await
                })
                .await??;
            let result = result.try_map_owned(
                runmat_runtime::call::arguments::adapt_legacy_builtin_result,
                |error| error.into_runtime_error(),
            )?;
            calls::publish_rooted_fixed_outputs(stack, result, *out_count)?;
            Ok(Some(DispatchHandled::Generic(
                DispatchDecision::FallThrough,
            )))
        }
        Instr::CallSuperMethodExpandMultiOutput {
            current_class,
            super_class,
            method,
            specs,
            out_count,
        } => {
            let args = build_user_function_expand_multi_args(
                stack,
                specs,
                sequence_register,
                &context.runtime,
            )
            .await?;
            let _output_guard = runmat_runtime::output_context::push_output_count(*out_count);
            let result = args
                .with_unbounded_values_async(|args| async move {
                    runmat_runtime::call_super_method_sequence_in_context(
                        &context.runtime,
                        current_class.clone(),
                        super_class.clone(),
                        method.clone(),
                        args,
                        *out_count,
                    )
                    .await
                })
                .await??;
            calls::publish_rooted_fixed_outputs(stack, result, *out_count)?;
            Ok(Some(DispatchHandled::Generic(
                DispatchDecision::FallThrough,
            )))
        }
        Instr::CallFunctionExpandMultiOutput {
            identity,
            fallback_policy,
            specs,
            out_count: count,
        }
        | Instr::CallFunctionExpandMultiOutputUsingOutputSlot {
            identity,
            fallback_policy,
            specs,
            out_count_slot: count,
        } => {
            let dynamic = matches!(
                instr,
                Instr::CallFunctionExpandMultiOutputUsingOutputSlot { .. }
            );
            let out_count = if dynamic {
                requested_outputs_from_slot(vars, *count)?
            } else {
                *count
            };

            let selected_bound = match identity {
                runmat_hir::CallableIdentity::BoundFunction(function) if dynamic => {
                    calls::selected_static_call_binding(&context.runtime, instr, pc, *function)?
                        .or_else(|| function_registry.static_binding(*function))
                }
                runmat_hir::CallableIdentity::BoundFunction(function)
                | runmat_hir::CallableIdentity::AnonymousFunction(function)
                | runmat_hir::CallableIdentity::ExternalFunction { function, .. } => {
                    calls::selected_static_call_binding(&context.runtime, instr, pc, *function)?
                }
                _ => None,
            };
            let args = build_user_function_expand_multi_args(
                stack,
                specs,
                sequence_register,
                &context.runtime,
            )
            .await?;
            let sequence = args
                .with_unbounded_values_async(|args| {
                    handle_prepared_user_function_call(
                        calls::UserCallContext {
                            runtime: &context.runtime,
                            process_driver: context.process_driver.clone(),
                            identity: identity.clone(),
                            bound: selected_bound,
                            fallback_policy: *fallback_policy,
                            out_count,
                            source_id,
                            source_ref,
                            call_arg_spans: call_arg_spans.as_ref().cloned(),
                            current_function_name,
                            imports: imports.as_slice(),
                        },
                        args,
                    )
                })
                .await??;
            if dynamic {
                sequence_register.stage_rooted_call_output_sequence(stack, sequence)?;
            } else {
                calls::publish_rooted_fixed_outputs(stack, sequence, out_count)?;
            }
            Ok(Some(DispatchHandled::Generic(
                DispatchDecision::FallThrough,
            )))
        }
        Instr::CallWorkspaceFirstExpandMultiOutput {
            name,
            identity,
            fallback_policy,
            bare_identifier,
            specs,
            out_count,
        } => {
            let args = build_user_function_expand_multi_args(
                stack,
                specs,
                sequence_register,
                &context.runtime,
            )
            .await?;
            let sequence = args
                .with_unbounded_values_async(|args| {
                    handle_workspace_first_prepared_call(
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
                })
                .await??;
            calls::publish_rooted_fixed_outputs(stack, sequence, out_count)?;
            Ok(Some(DispatchHandled::Generic(
                DispatchDecision::FallThrough,
            )))
        }
        Instr::CallWorkspaceFirstExpandMultiOutputUsingOutputSlot {
            name,
            identity,
            fallback_policy,
            bare_identifier,
            specs,
            out_count_slot,
        } => {
            let out_count = requested_outputs_from_slot(vars, *out_count_slot)?;
            let args = build_user_function_expand_multi_args(
                stack,
                specs,
                sequence_register,
                &context.runtime,
            )
            .await?;
            let sequence = args
                .with_unbounded_values_async(|args| {
                    handle_workspace_first_prepared_call(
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
                })
                .await??;
            sequence_register.stage_rooted_call_output_sequence(stack, sequence)?;
            Ok(Some(DispatchHandled::Generic(
                DispatchDecision::FallThrough,
            )))
        }
        Instr::CallSemanticFunctionExpandMultiOutput(function, specs, out_count) => {
            let selected_bound =
                calls::selected_static_call_binding(&context.runtime, instr, pc, *function)?
                    .or_else(|| function_registry.static_binding(*function));
            let args = build_user_function_expand_multi_args(
                stack,
                specs,
                sequence_register,
                &context.runtime,
            )
            .await?;
            let sequence = args
                .with_unbounded_values_async(|args| {
                    handle_prepared_user_function_call(
                        calls::UserCallContext {
                            runtime: &context.runtime,
                            process_driver: context.process_driver.clone(),
                            identity: runmat_hir::CallableIdentity::BoundFunction(*function),
                            bound: selected_bound,
                            fallback_policy: runmat_hir::CallableFallbackPolicy::None,
                            out_count: *out_count,
                            source_id,
                            source_ref,
                            call_arg_spans: call_arg_spans.as_ref().cloned(),
                            current_function_name,
                            imports: imports.as_slice(),
                        },
                        args,
                    )
                })
                .await??;
            calls::publish_rooted_fixed_outputs(stack, sequence, out_count)?;
            Ok(Some(DispatchHandled::Generic(
                DispatchDecision::FallThrough,
            )))
        }
        Instr::CallSemanticNestedFunctionExpandMultiOutput {
            function,
            capture_slots,
            specs,
            out_count: count,
        }
        | Instr::CallSemanticNestedFunctionExpandMultiOutputUsingOutputSlot {
            function,
            capture_slots,
            specs,
            out_count_slot: count,
        } => {
            let dynamic = matches!(
                instr,
                Instr::CallSemanticNestedFunctionExpandMultiOutputUsingOutputSlot { .. }
            );
            let out_count = if dynamic {
                requested_outputs_from_slot(vars, *count)?
            } else {
                *count
            };

            let args = build_user_function_expand_multi_args(
                stack,
                specs,
                sequence_register,
                &context.runtime,
            )
            .await?;
            let call_args = args.with_unbounded_values(|args| {
                let mut call_args = Vec::with_capacity(capture_slots.len() + args.len());
                for slot in capture_slots {
                    crate::interpreter::dispatch::lexical::refresh(context, vars, *slot)?;
                    call_args.push(
                        vars.get(*slot)
                            .map(|value| value.clone())
                            .unwrap_or(Value::Num(0.0)),
                    );
                }
                call_args.extend(args);
                runmat_runtime::execution::RootedValues::new(call_args)
                    .map_err(|error| error.into_runtime_error())
            })??;
            let _output_guard = runmat_runtime::output_context::push_output_count(out_count);
            let (result, updated_captures) =
                crate::interpreter::runner::invoke_semantic_function_value_with_capture_updates(
                    function.0,
                    call_args.values(),
                    out_count,
                    function_registry,
                    context.runtime.clone(),
                    context.process_driver.clone(),
                    context.lexical_environment.clone(),
                )
                .await?;
            updated_captures.with_unbounded_values(|captures| {
                if context.lexical_environment.is_none() {
                    for (slot, value) in capture_slots.iter().zip(captures.into_iter()) {
                        if *slot < vars.len() {
                            crate::runtime::workspace::commit_workspace_slot_value(
                                vars, *slot, None, value,
                            )?;
                        }
                    }
                }
                Ok::<_, RuntimeError>(())
            })??;
            if dynamic {
                sequence_register.stage_rooted_call_output_sequence(stack, result)?;
            } else {
                calls::publish_rooted_fixed_outputs(stack, result, out_count)?;
            }
            Ok(Some(DispatchHandled::Generic(
                DispatchDecision::FallThrough,
            )))
        }
        _ => Ok(None),
    }
}
