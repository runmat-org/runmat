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
        span,
        source_id,
        source_ref,
        call_arg_spans,
        function_registry,
        current_function_name,
        ..
    } = ctx;
    // Decode the instruction and its output count before collecting arguments or
    // entering a callable. One prepared call then owns the only suspending path.
    let (identity, bound, fallback_policy, arg_count, out_count, publication) = match instr {
        Instr::CallSemanticFunctionMulti(function, arg_count, out_count) => (
            runmat_hir::CallableIdentity::BoundFunction(*function),
            calls::selected_static_call_binding(&context.runtime, instr, pc, *function)?
                .or_else(|| function_registry.static_binding(*function)),
            runmat_hir::CallableFallbackPolicy::None,
            *arg_count,
            *out_count,
            OutputPublication::Fixed(*out_count),
        ),
        Instr::CallSemanticFunctionMultiUsingOutputSlot(function, arg_count, out_count_slot) => {
            let out_count = requested_outputs_from_slot(vars, *out_count_slot)?;
            (
                runmat_hir::CallableIdentity::BoundFunction(*function),
                calls::selected_static_call_binding(&context.runtime, instr, pc, *function)?
                    .or_else(|| function_registry.static_binding(*function)),
                runmat_hir::CallableFallbackPolicy::None,
                *arg_count,
                out_count,
                OutputPublication::Sequence,
            )
        }
        Instr::CallFunctionMulti {
            identity,
            fallback_policy,
            arg_count,
            out_count,
        } => {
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
            (
                identity.clone(),
                bound,
                *fallback_policy,
                *arg_count,
                *out_count,
                OutputPublication::Fixed(*out_count),
            )
        }
        Instr::CallFunctionMultiUsingOutputSlot {
            identity,
            fallback_policy,
            arg_count,
            out_count_slot,
        } => {
            let out_count = requested_outputs_from_slot(vars, *out_count_slot)?;
            (
                identity.clone(),
                match identity {
                    runmat_hir::CallableIdentity::BoundFunction(function) => {
                        calls::selected_static_call_binding(&context.runtime, instr, pc, *function)?
                            .or_else(|| function_registry.static_binding(*function))
                    }
                    runmat_hir::CallableIdentity::AnonymousFunction(function)
                    | runmat_hir::CallableIdentity::ExternalFunction { function, .. } => {
                        calls::selected_static_call_binding(&context.runtime, instr, pc, *function)?
                    }
                    _ => None,
                },
                *fallback_policy,
                *arg_count,
                out_count,
                OutputPublication::Sequence,
            )
        }
        _ => unreachable!("ordinary semantic-call route received another instruction"),
    };
    // A file-local helper can belong to an admitted execution unit that
    // has no names in the caller's workspace. Keep that static edge tied
    // to its issued definition even when a nested call changes the path.
    let bound = bound.or_else(|| {
        let runmat_hir::CallableIdentity::BoundFunction(function) = &identity else {
            return None;
        };
        let body = function_registry.get(*function)?;
        let caller = source_ref?;
        if body.source_id?.runtime()? != caller || body.class_method_owner.is_some() {
            return None;
        }
        function_registry.exact_bound_binding(*function)
    });
    let command_span = calls::selected_build_tool_command_span(
        &context.runtime,
        &identity,
        out_count,
        source_ref,
        span,
        arg_count,
    );
    #[cfg(not(target_arch = "wasm32"))]
    if command_span.is_some() {
        let runtime = &context.runtime;
        let workspace = runtime
            .service_ports()
            .require_workspace("resolve the BuildTool workspace binding")
            .map_err(runmat_runtime::context::RuntimeCapabilityError::into_runtime_error)?;
        if workspace
            .try_lookup_with_context(runtime, "buildtool")?
            .is_some()
        {
            return Err(runmat_runtime::build_runtime_error(
                "command syntax cannot invoke the workspace variable 'buildtool'",
            )
            .with_identifier("RunMat:BuildTool:VariableShadowsCommand")
            .build());
        }
    }
    let selected = bound.as_ref().map(|b| b.function);
    let result = handle_user_function_call(
        calls::UserCallContext {
            runtime: &context.runtime,
            process_driver: context.process_driver.clone(),
            identity,
            bound,
            fallback_policy,
            out_count,
            source_id,
            source_ref,
            call_arg_spans: call_arg_spans.as_ref().cloned(),
            current_function_name,
            imports: imports.as_slice(),
        },
        stack,
        arg_count,
        command_span,
    )
    .await.inspect_err(|error| {
        if error.identifier() == Some("RunMat:UndefinedSemanticFunction") {
            eprintln!("unresolved edge {current_function_name} pc={pc:?} {instr:?} selected={selected:?} source={source_ref:?} root={:?} visible={:?}",function_registry.static_root_binding().map(|b|b.function),function_registry.functions.keys().collect::<Vec<_>>());
        }
    })?;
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
