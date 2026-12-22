use crate::bytecode::instr::PropertyDefaultLiteral;
use crate::call::builtins as call_builtins;
use crate::call::closures as call_closures;
use crate::call::shared::build_expanded_args_from_specs;
use crate::call::{execute_callable_descriptor, execute_callable_descriptor_owned, root_values};
use crate::interpreter::debug;
use crate::object::class_def as obj_class_def;
use runmat_hir::{CallableFallbackPolicy, CallableIdentity};
use runmat_runtime::call::arguments::ArgumentSpec;
use runmat_runtime::call::descriptor::{CallableCallKind, CallableDescriptor, CallableTarget};
use runmat_runtime::object::resolve as obj_resolve;
use runmat_runtime::RuntimeError;
use runmat_value::Value;

/// Select only a compiler-enumerated instruction reference. A selected graph
/// may contain the same numeric FunctionId in several admitted V3 units; the
/// site and current exact VM body, not that number, choose its bound target.
pub(super) fn selected_static_call_binding(
    runtime: &runmat_runtime::context::RuntimeContext,
    instruction: &crate::bytecode::Instr,
    pc: usize,
    function: runmat_hir::FunctionId,
) -> Result<Option<runmat_value::BoundFunctionBinding>, RuntimeError> {
    if !runtime.has_selected_static_site_resolver() {
        return Ok(None);
    }
    let sites = crate::bytecode::program::instruction_reference_sites(instruction, pc)
        .map_err(|message| crate::interpreter::errors::mex("StaticSiteInvalid", message))?;
    let mut matching = sites
        .into_iter()
        .filter(|(_, referenced, _)| *referenced == function);
    let Some((site, _, kind)) = matching.next() else {
        return Ok(None);
    };
    if matching.next().is_some() {
        return Err(crate::interpreter::errors::mex(
            "StaticSiteAmbiguous",
            "one instruction repeats a selected function reference",
        ));
    }
    let selected = runtime
        .selected_static_binding(site)
        .map_err(|message| crate::interpreter::errors::mex("StaticImportUnavailable", message))?;
    if selected.is_none() && kind == crate::bytecode::program::FunctionReferenceKind::External {
        return Err(crate::interpreter::errors::mex(
            "StaticImportUnavailable",
            "external call has no exact selected graph target",
        ));
    }
    Ok(selected)
}

#[path = "calls/dispatch.rs"]
mod dispatch;
pub(super) use dispatch::{dispatch_call, CallDispatchContext};
#[path = "calls/user_preparation.rs"]
mod user_preparation;

/// `None` means the method handled publication itself; `Some` transfers its
/// existing rooted output without inflating a two-variant enum.
pub type MethodHandling = Option<runmat_runtime::execution::RootedValueSequence>;

pub(super) fn root_sequence(
    sequence: runmat_value::ValueSequence,
) -> Result<runmat_runtime::execution::RootedValueSequence, RuntimeError> {
    runmat_runtime::execution::RootedValueSequence::new(sequence)
        .map_err(|error| error.into_runtime_error())
}

pub(super) fn publish_fixed_outputs(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    sequence: runmat_value::ValueSequence,
    requested_outputs: impl std::borrow::Borrow<usize>,
) -> Result<(), RuntimeError> {
    use runmat_runtime::sequence::ResolveValueSequence;

    let requested_outputs = *requested_outputs.borrow();
    let values = sequence.resolve(
        runmat_types::SequenceUse::SelectPrefix {
            count: requested_outputs,
        },
        runmat_runtime::sequence::SequenceResolutionContext::default(),
    )?;
    stack.try_extend_output(values)?;
    Ok(())
}

pub(super) fn publish_rooted_fixed_outputs(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    sequence: runmat_runtime::execution::RootedValueSequence,
    requested_outputs: impl std::borrow::Borrow<usize>,
) -> Result<(), RuntimeError> {
    sequence
        .with_owned_sequence(|sequence| publish_fixed_outputs(stack, sequence, requested_outputs))
}

pub struct MethodExpandCallContext<'a> {
    pub identity: CallableIdentity,
    pub fallback_policy: CallableFallbackPolicy,
    pub specs: &'a [ArgumentSpec],
    pub requested_outputs: usize,
    pub current_function_name: &'a str,
    pub runtime: &'a runmat_runtime::context::RuntimeContext,
}

pub struct BuiltinCallContext<'a> {
    pub runtime: &'a runmat_runtime::context::RuntimeContext,
    pub process_driver: Option<crate::interpreter::process_driver::ProcessDriverHandle>,
    pub stack: &'a mut crate::interpreter::stack::InterpreterStack,
    pub name: &'a str,
    pub arg_count: usize,
    pub source_id: Option<runmat_hir::SourceId>,
    pub call_arg_spans: Option<runmat_runtime::callsite::CallsiteSpans>,
    pub imports: &'a [(Vec<String>, bool)],
    pub invocation_arity: runmat_runtime::context::RuntimeInvocationArity,
    pub function_registry: &'a crate::bytecode::FunctionRegistry,
    pub current_function_name: &'a str,
    pub pc: usize,
}

pub struct UserCallContext<'a> {
    pub runtime: &'a runmat_runtime::context::RuntimeContext,
    pub process_driver: Option<crate::interpreter::process_driver::ProcessDriverHandle>,
    pub identity: CallableIdentity,
    pub bound: Option<runmat_value::BoundFunctionBinding>,
    pub fallback_policy: CallableFallbackPolicy,
    pub out_count: usize,
    pub source_id: Option<runmat_hir::SourceId>,
    pub source_ref: Option<runmat_runtime::source_context::RuntimeSourceRef>,
    pub call_arg_spans: Option<runmat_runtime::callsite::CallsiteSpans>,
    pub current_function_name: &'a str,
    pub imports: &'a [(Vec<String>, bool)],
}

/// Only a catalog-proven non-callback builtin may stay on the caller's poll
/// stack. Semantic and lexical targets can re-enter the VM through their
/// selected invoker; unknown effects therefore take the sibling continuation.
fn descriptor_needs_continuation(descriptor: &CallableDescriptor) -> bool {
    let CallableTarget::Resolved { identity, .. } = &descriptor.target else {
        return true;
    };
    let CallableIdentity::Builtin(id) = identity.as_identity() else {
        return true;
    };
    let semantics = runmat_builtins::builtin_catalog_entry_by_name(&id.0)
        .map(runmat_builtins::BuiltinCatalogEntry::legacy_semantics)
        .or_else(|| runmat_builtins::builtin_semantics_for_name(&id.0));
    semantics.is_none_or(|semantics| semantics.effects.host_callback || semantics.effects.unknown)
}

/// The source span of a BuildTool command that the foreground program
/// service selected from the compiler's own command words at this exact call.
/// Any other call, including one with the same spelling, selects nothing.
pub fn selected_build_tool_command_span(
    runtime: &runmat_runtime::context::RuntimeContext,
    identity: &CallableIdentity,
    out_count: usize,
    source_ref: Option<runmat_runtime::source_context::RuntimeSourceRef>,
    span: Option<runmat_types::Span>,
    word_count: usize,
) -> Option<runmat_types::Span> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        span.filter(|span| {
            out_count == 0
                && matches!(identity, CallableIdentity::DynamicName(name) if name.0 == "buildtool")
                && source_ref.is_some_and(|source| {
                    runtime.service_ports().program().is_some_and(|service| {
                        service.is_selected_build_tool_command(runtime, source, *span, word_count)
                    })
                })
        })
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (runtime, identity, out_count, source_ref, span, word_count);
        None
    }
}

pub struct WorkspaceFirstCallContext<'a> {
    pub instr: &'a crate::bytecode::Instr,
    pub pc: usize,
    pub runtime: &'a runmat_runtime::context::RuntimeContext,
    pub process_driver: Option<crate::interpreter::process_driver::ProcessDriverHandle>,
    pub workspace_name: &'a str,
    pub identity: CallableIdentity,
    pub fallback_policy: CallableFallbackPolicy,
    pub bare_identifier: bool,
    pub out_count: usize,
    /// The statement's echo bit (`MirCall::statement_echo`): a bare name that
    /// resolves to a workspace variable displays it under its name.
    pub statement_echo: bool,
    pub source_id: Option<runmat_hir::SourceId>,
    pub source_ref: Option<runmat_runtime::source_context::RuntimeSourceRef>,
    /// A selected BuildTool command span (see
    /// [`selected_build_tool_command_span`]); `None` for every other call.
    pub command_span: Option<runmat_types::Span>,
    pub call_arg_spans: Option<runmat_runtime::callsite::CallsiteSpans>,
    pub current_function_name: &'a str,
    pub imports: &'a [(Vec<String>, bool)],
    pub function_registry: &'a crate::bytecode::FunctionRegistry,
}

fn imported_static_method_owner(
    imports: &[(Vec<String>, bool)],
    method_name: &runmat_types::MethodName,
) -> Result<Option<runmat_types::ClassIdentity>, RuntimeError> {
    let mut owners = Vec::new();
    for (path, wildcard) in imports {
        if *wildcard {
            if path.is_empty() {
                continue;
            }
            let class_name = runmat_types::ClassIdentity::new(path.join(".")).map_err(|error| {
                crate::interpreter::errors::mex("InvalidClassIdentity", &error.to_string())
            })?;
            if let Some((method, owner)) =
                runmat_runtime::class_registry::lookup_method(&class_name, method_name)
            {
                if method.is_static && !owners.iter().any(|existing| existing == &owner) {
                    owners.push(owner);
                }
            }
            continue;
        }
        if path.len() < 2 || path[path.len() - 1] != method_name.display_name() {
            continue;
        }
        let class_name = runmat_types::ClassIdentity::new(path[..path.len() - 1].join("."))
            .map_err(|error| {
                crate::interpreter::errors::mex("InvalidClassIdentity", &error.to_string())
            })?;
        if let Some((method, owner)) =
            runmat_runtime::class_registry::lookup_method(&class_name, method_name)
        {
            if method.is_static && !owners.iter().any(|existing| existing == &owner) {
                owners.push(owner);
            }
        }
    }
    if owners.len() > 1 {
        return Err(crate::interpreter::errors::mex(
            "AmbiguousImport",
            &format!(
                "ambiguous static method '{}' via imports: {}",
                method_name,
                owners
                    .iter()
                    .map(runmat_types::ClassIdentity::display_name)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ));
    }
    Ok(owners.into_iter().next())
}

pub async fn build_builtin_expand_multi_args(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    specs: &[ArgumentSpec],
    sequence_state: &mut super::SequenceState,
    runtime: &runmat_runtime::context::RuntimeContext,
) -> Result<runmat_runtime::execution::RootedValues, RuntimeError> {
    build_expanded_args_from_specs(stack, specs, sequence_state, runtime).await
}

pub async fn build_feval_expand_multi_args(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    specs: &[ArgumentSpec],
    sequence_state: &mut super::SequenceState,
    runtime: &runmat_runtime::context::RuntimeContext,
) -> Result<runmat_runtime::execution::RootedValues, RuntimeError> {
    build_expanded_args_from_specs(stack, specs, sequence_state, runtime).await
}

pub async fn build_user_function_expand_multi_args(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    specs: &[ArgumentSpec],
    sequence_state: &mut super::SequenceState,
    runtime: &runmat_runtime::context::RuntimeContext,
) -> Result<runmat_runtime::execution::RootedValues, RuntimeError> {
    build_expanded_args_from_specs(stack, specs, sequence_state, runtime).await
}

/// A suppressed statement `f();` naming a builtin: the builtin runs with
/// nargout = 0 and no explicit output request, so it either returns its
/// ordinary first value (assigned to ans) or performs its no-output form.
pub async fn handle_builtin_statement_call(
    ctx: BuiltinCallContext<'_>,
) -> Result<Option<runmat_runtime::execution::RootedValue>, RuntimeError> {
    if call_builtins::is_vm_intrinsic_builtin(ctx.name)
        || call_builtins::is_vm_dynamic_workspace_builtin(ctx.name)
    {
        return handle_builtin_call_multi(ctx, 0)
            .await?
            .into_optional_first();
    }
    let BuiltinCallContext {
        runtime,
        stack,
        name,
        arg_count,
        source_id,
        call_arg_spans,
        imports,
        current_function_name,
        pc,
        ..
    } = ctx;
    debug::trace_call_builtin(runtime, pc, name, arg_count, stack);
    let args = call_builtins::collect_call_args(stack, arg_count)?;
    let _roots = root_values(&args)?;
    let _callsite_guard = runmat_runtime::callsite::push_callsite_spans(source_id, call_arg_spans)?;
    let current_class_context =
        runmat_runtime::class_registry::class_context_for_function(current_function_name);
    let _access_guard = current_class_context
        .map(|class_name| runmat_runtime::push_class_access_context(Some(class_name)))
        .transpose()?;
    let sequence = if let Some(result) =
        runmat_runtime::user_functions::try_path_override(runtime, name, &args, 0).await?
    {
        result
    } else {
        match runmat_runtime::dispatcher::try_call_builtin_sequence_for_statement_in_context(
            runtime, name, &args,
        )
        .await?
        {
            Some(sequence) => sequence,
            None => {
                call_builtins::call_builtin_or_imported(runtime, name, imports, &args, 0).await?
            }
        }
    };
    if let Some(route) = runtime.vm_fusion_host_route() {
        route.retire_builtin_operands(runtime, args)?;
    }
    sequence.into_optional_first()
}

pub async fn handle_builtin_call_multi(
    ctx: BuiltinCallContext<'_>,
    requested_outputs: usize,
) -> Result<runmat_runtime::execution::RootedValueSequence, RuntimeError> {
    let BuiltinCallContext {
        runtime,
        process_driver,
        stack,
        name,
        arg_count,
        source_id,
        call_arg_spans,
        imports,
        invocation_arity,
        function_registry,
        current_function_name,
        pc,
    } = ctx;
    debug::trace_call_builtin(runtime, pc, name, arg_count, stack);
    if call_builtins::is_vm_intrinsic_builtin(name) {
        let result = call_builtins::vm_intrinsic_builtin(
            runtime,
            stack,
            name,
            arg_count,
            invocation_arity,
            function_registry,
        );
        return result
            .and_then(runmat_runtime::call::arguments::adapt_legacy_builtin_result)
            .and_then(root_sequence);
    }
    if call_builtins::is_vm_dynamic_workspace_builtin(name) {
        let result = call_builtins::vm_dynamic_workspace_builtin_with_driver(
            runtime,
            stack,
            name,
            arg_count,
            requested_outputs,
            function_registry,
            call_builtins::DynamicBuiltinSource {
                source_id,
                driver: process_driver,
                dynamic_admission: None,
            },
        )
        .await;
        return result?.try_map_owned(
            runmat_runtime::call::arguments::adapt_legacy_builtin_result,
            |error| error.into_runtime_error(),
        );
    }
    let args = call_builtins::collect_call_args(stack, arg_count)?;
    let _roots = root_values(&args)?;

    let _callsite_guard = runmat_runtime::callsite::push_callsite_spans(source_id, call_arg_spans)?;
    let _output_guard = runmat_runtime::output_context::push_output_count(requested_outputs);
    let current_class_context =
        runmat_runtime::class_registry::class_context_for_function(current_function_name);
    let _access_guard = current_class_context
        .map(|class_name| runmat_runtime::push_class_access_context(Some(class_name)))
        .transpose()?;

    let result = match runmat_runtime::user_functions::try_path_override(
        runtime,
        name,
        &args,
        requested_outputs,
    )
    .await?
    {
        Some(result) => Ok(result),
        None => {
            call_builtins::call_builtin_or_imported(
                runtime,
                name,
                imports,
                &args,
                requested_outputs,
            )
            .await
        }
    };
    match result {
        Ok(sequence) => match runtime.vm_fusion_host_route() {
            Some(route) => route
                .retire_builtin_operands(runtime, args)
                .map(|()| sequence),
            None => Ok(sequence),
        },
        Err(error) => Err(error),
    }
}

pub async fn handle_user_function_call(
    ctx: UserCallContext<'_>,
    stack: &mut crate::interpreter::stack::InterpreterStack,
    arg_count: usize,
    span: Option<runmat_types::Span>,
) -> Result<runmat_runtime::execution::RootedValueSequence, RuntimeError> {
    let args = crate::call::builtins::collect_call_args(stack, arg_count)?;
    handle_prepared_user_call_with_output_use(ctx, args, false, span).await
}

pub async fn handle_prepared_user_function_call(
    ctx: UserCallContext<'_>,
    args: Vec<Value>,
) -> Result<runmat_runtime::execution::RootedValueSequence, RuntimeError> {
    handle_prepared_user_call_with_output_use(ctx, args, false, None).await
}

async fn handle_prepared_user_call_with_output_use(
    ctx: UserCallContext<'_>,
    args: Vec<Value>,
    automatic_statement: bool,
    span: Option<runmat_types::Span>,
) -> Result<runmat_runtime::execution::RootedValueSequence, RuntimeError> {
    // A name resolved when the statement runs (`foo` or `foo()` that no
    // compile-time resolver bound) and found nowhere reports MATLAB's error.
    let unresolved_name = match &ctx.identity {
        CallableIdentity::DynamicName(name) if args.is_empty() && !name.0.contains('.') => {
            Some(name.0.clone())
        }
        _ => None,
    };
    let result =
        handle_prepared_user_call_with_output_use_inner(ctx, args, automatic_statement, span).await;
    match (result, unresolved_name) {
        (Err(error), Some(name))
            if error.identifier() == Some("RunMat:UndefinedFunction")
                && error.message().ends_with(&format!(": {name}")) =>
        {
            Err(unrecognized_name_error(error, &name))
        }
        (result, _) => result,
    }
}

/// Keeps the call's source span, call context and resolver cause (for
/// example `MissingCallableTarget`, which `str2num` reads as a failed
/// conversion) on MATLAB's unrecognized-name error.
fn unrecognized_name_error(error: RuntimeError, name: &str) -> RuntimeError {
    let mut unrecognized = runmat_runtime::runtime_error::unrecognized_name_error(name);
    if unrecognized.span.is_none() {
        unrecognized.span = error.span;
    }
    unrecognized.source = error.source;
    unrecognized.context = error.context;
    unrecognized
}

async fn handle_prepared_user_call_with_output_use_inner(
    ctx: UserCallContext<'_>,
    args: Vec<Value>,
    automatic_statement: bool,
    span: Option<runmat_types::Span>,
) -> Result<runmat_runtime::execution::RootedValueSequence, RuntimeError> {
    let _roots = root_values(&args)?;
    let UserCallContext {
        runtime,
        process_driver,
        identity,
        bound,
        fallback_policy,
        out_count,
        source_id,
        source_ref,
        call_arg_spans,
        current_function_name,
        imports,
    } = ctx;
    #[cfg(not(target_arch = "wasm32"))]
    let foreground_command = span.is_some()
        && matches!(&identity, CallableIdentity::DynamicName(name) if name.0 == "buildtool");
    // A builtin reached through this route (for example a workspace-first
    // call compiled after eval/evalc, where the name could have become a
    // variable) reads its argument names from the ordinary callsite, exactly
    // as a directly compiled builtin call does.
    let builtin_callsite = matches!(&identity, CallableIdentity::Builtin(_))
        .then(|| call_arg_spans.clone())
        .flatten();
    let current_class_context =
        runmat_runtime::class_registry::class_context_for_function(current_function_name);
    let preparation_callsite_guard = runmat_runtime::callsite::push_function_input_callsite_spans(
        source_id,
        call_arg_spans.clone(),
    )?;
    let mut prepared = user_preparation::prepare(
        identity,
        bound,
        fallback_policy,
        out_count,
        args,
        current_class_context.as_ref(),
        imports,
    )?;
    prepared.descriptor.metadata.source_id = source_id;
    prepared.descriptor.metadata.source_ref = source_ref;
    prepared.descriptor.metadata.span = span;
    prepared.descriptor.metadata.source_invocation = Some(
        runtime
            .invocation_arity()
            .unwrap_or(runmat_runtime::context::RuntimeInvocationArity::Script),
    );
    drop(preparation_callsite_guard);
    if let Some(driver) =
        process_driver.filter(|_| descriptor_needs_continuation(&prepared.descriptor))
    {
        let callsite = call_arg_spans.map(|arg_spans| runmat_runtime::callsite::CallsiteInfo {
            source_id,
            arg_spans,
        });
        let class_context = (prepared.route != user_preparation::UserCallRoute::StaticMethod)
            .then_some(current_class_context)
            .flatten();
        let selected_runtime = runtime.clone();
        let prepared_scope = selected_runtime.prepare_poll_scope()?;
        // The descriptor owns its target and arguments. Polling it as a sibling
        // keeps a nested semantic callback off the caller's interpreter stack.
        match driver.enqueue_scoped_in_context(runtime, prepared_scope, move || async move {
            let call = async move {
                let output = if automatic_statement {
                    execute_automatic_descriptor(&selected_runtime, prepared.descriptor).await?
                } else {
                    execute_callable_descriptor_owned(selected_runtime, prepared.descriptor).await?
                };
                let captures = runmat_runtime::execution::RootedValues::new(Vec::new())
                    .map_err(|error| error.into_runtime_error())?;
                Ok((output, captures))
            };
            let builtin_callsite =
                builtin_callsite.map(|arg_spans| runmat_runtime::callsite::CallsiteInfo {
                    source_id,
                    arg_spans,
                });
            let call = async move {
                runmat_runtime::callsite::with_callsite(builtin_callsite, call).await?
            };
            let mut call = std::pin::pin!(runmat_runtime::callsite::with_function_input_callsite(
                callsite, call,
            ));
            std::future::poll_fn(move |context| {
                let access_guard = class_context
                    .clone()
                    .map(|class_name| runmat_runtime::push_class_access_context(Some(class_name)))
                    .transpose();
                let _access_guard = match access_guard {
                    Ok(guard) => guard,
                    Err(error) => return std::task::Poll::Ready(Err(error)),
                };
                std::future::Future::poll(call.as_mut(), context)
            })
            .await?
        }) {
            Ok(ticket) => ticket.await.map(|(output, _captures)| output),
            Err(error) => Err(error),
        }
    } else {
        let _function_input_callsite_guard =
            runmat_runtime::callsite::push_function_input_callsite_spans(
                source_id,
                call_arg_spans,
            )?;
        let _builtin_callsite_guard =
            runmat_runtime::callsite::push_callsite_spans(source_id, builtin_callsite)?;
        let _access_guard = if prepared.route == user_preparation::UserCallRoute::StaticMethod {
            None
        } else {
            current_class_context
                .map(|class_name| runmat_runtime::push_class_access_context(Some(class_name)))
                .transpose()?
        };
        if automatic_statement {
            execute_automatic_descriptor(runtime, prepared.descriptor).await
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            if foreground_command {
                return execute_callable_descriptor_owned(runtime.clone(), prepared.descriptor)
                    .await;
            }
            execute_callable_descriptor(runtime, prepared.descriptor).await
        }
    }
}

async fn execute_automatic_descriptor(
    runtime: &runmat_runtime::context::RuntimeContext,
    mut descriptor: runmat_runtime::call::descriptor::CallableDescriptor,
) -> Result<runmat_runtime::execution::RootedValueSequence, RuntimeError> {
    use runmat_runtime::call::descriptor::{
        execute_retained_callable_for_statement_in_context, rooted_automatic_output_sequence,
    };
    let arguments = std::mem::take(&mut descriptor.args);
    let arguments = runmat_runtime::execution::RootedValues::in_context(arguments, runtime)?;
    let output = execute_retained_callable_for_statement_in_context(
        runtime,
        descriptor.with_retained_arguments(arguments.into())?,
    )
    .await?;
    rooted_automatic_output_sequence(runtime, output)
}

pub async fn handle_workspace_first_prepared_call(
    ctx: WorkspaceFirstCallContext<'_>,
    args: Vec<Value>,
) -> Result<runmat_runtime::execution::RootedValueSequence, RuntimeError> {
    handle_workspace_first_prepared_call_with_output_use(ctx, args, false).await
}

async fn handle_workspace_first_prepared_call_with_output_use(
    ctx: WorkspaceFirstCallContext<'_>,
    args: Vec<Value>,
    automatic_statement: bool,
) -> Result<runmat_runtime::execution::RootedValueSequence, RuntimeError> {
    let _roots = root_values(&args)?;
    let WorkspaceFirstCallContext {
        instr,
        pc,
        runtime,
        process_driver,
        workspace_name,
        identity,
        fallback_policy,
        bare_identifier,
        out_count,
        statement_echo,
        source_id,
        source_ref,
        command_span,
        call_arg_spans,
        current_function_name,
        imports,
        function_registry,
    } = ctx;

    if let Some(base) = crate::runtime::workspace::workspace_lookup(workspace_name) {
        if bare_identifier && args.is_empty() {
            if statement_echo {
                runmat_runtime::console::emit_statement_value(runtime, Some(workspace_name), &base)
                    .await?;
            }
            return root_sequence(
                runmat_value::ValueSequence::single(base)
                    .map_err(runmat_runtime::sequence::sequence_error_to_runtime)?,
            );
        }
        let _callsite_guard =
            runmat_runtime::callsite::push_callsite_spans(source_id, call_arg_spans)?;
        let _output_guard = runmat_runtime::output_context::push_output_count(out_count);
        return super::indexing::paren_index_sequence(
            runtime,
            base,
            args,
            out_count,
            function_registry,
        )
        .await;
    }

    if bare_identifier
        && args.is_empty()
        && workspace_name.starts_with("py.")
        && matches!(
            identity,
            CallableIdentity::DynamicName(_) | CallableIdentity::ExternalName(_)
        )
        && identity.display_name().as_deref() == Some(workspace_name)
    {
        return runmat_runtime::foreign::read_python_attribute(runtime, workspace_name, out_count)
            .await;
    }
    if let CallableIdentity::Builtin(id) = &identity {
        if call_builtins::is_vm_dynamic_workspace_builtin(&id.0) {
            let mut temp_stack = crate::interpreter::stack::InterpreterStack::from_unbounded(args);
            let arg_count = temp_stack.len();
            let result = call_builtins::vm_dynamic_workspace_builtin_with_driver(
                runtime,
                &mut temp_stack,
                &id.0,
                arg_count,
                out_count,
                function_registry,
                call_builtins::DynamicBuiltinSource {
                    source_id,
                    driver: process_driver,
                    dynamic_admission: None,
                },
            )
            .await;
            return result?.try_map_owned(
                runmat_runtime::call::arguments::adapt_legacy_builtin_result,
                |error| error.into_runtime_error(),
            );
        }
    }

    // A workspace value takes precedence. On a miss, recover the same
    // retained static edge as an ordinary call before entering the callee.
    let bound = match &identity {
        CallableIdentity::BoundFunction(function) => {
            selected_static_call_binding(runtime, instr, pc, *function)?
                .or_else(|| function_registry.static_binding(*function))
        }
        CallableIdentity::AnonymousFunction(function)
        | CallableIdentity::ExternalFunction { function, .. } => {
            selected_static_call_binding(runtime, instr, pc, *function)?
        }
        _ => None,
    };
    handle_prepared_user_call_with_output_use(
        UserCallContext {
            runtime,
            process_driver,
            identity,
            bound,
            fallback_policy,
            out_count,
            source_id,
            source_ref,
            call_arg_spans,
            current_function_name,
            imports,
        },
        args,
        automatic_statement,
        command_span,
    )
    .await
}

pub async fn handle_method_or_member_index_multi_call(
    runtime: &runmat_runtime::context::RuntimeContext,
    stack: &mut crate::interpreter::stack::InterpreterStack,
    identity: CallableIdentity,
    fallback_policy: CallableFallbackPolicy,
    arg_count: usize,
    out_count: usize,
    current_function_name: &str,
) -> Result<MethodHandling, RuntimeError> {
    handle_method_or_member_index_call_inner(
        runtime,
        stack,
        identity,
        fallback_policy,
        arg_count,
        out_count,
        current_function_name,
    )
    .await
}

async fn handle_method_or_member_index_call_inner(
    runtime: &runmat_runtime::context::RuntimeContext,
    stack: &mut crate::interpreter::stack::InterpreterStack,
    identity: CallableIdentity,
    fallback_policy: CallableFallbackPolicy,
    arg_count: usize,
    requested_outputs: usize,
    current_function_name: &str,
) -> Result<MethodHandling, RuntimeError> {
    let (base, args) = call_closures::collect_method_args(stack, arg_count)?;
    let _roots = root_values(args.iter().chain(std::iter::once(&base)))?;
    let _output_guard = runmat_runtime::output_context::push_output_count(requested_outputs);
    let current_class_context =
        runmat_runtime::class_registry::class_context_for_function(current_function_name);
    let _access_guard = current_class_context
        .map(|class_name| runmat_runtime::push_class_access_context(Some(class_name)))
        .transpose()?;
    let outputs = runmat_runtime::execution::admit_executable_sequence_with(runtime, move || {
        runmat_runtime::object::dispatch::call_method_or_member_index_with_outputs_in_context(
            runtime,
            base,
            identity,
            args,
            requested_outputs,
            (!current_function_name.is_empty()).then_some(current_function_name),
            fallback_policy,
        )
    })?
    .await?;
    Ok(Some(outputs))
}

pub async fn handle_method_or_member_index_expand_multi_call(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    sequence_state: &mut super::SequenceState,
    context: MethodExpandCallContext<'_>,
) -> Result<MethodHandling, RuntimeError> {
    let args = build_user_function_expand_multi_args(
        stack,
        context.specs,
        sequence_state,
        context.runtime,
    )
    .await?;
    if args.is_empty() {
        return Err(crate::interpreter::errors::mex(
            "MethodCallMissingReceiver",
            "method/member-index call requires a base receiver",
        ));
    }
    let _output_guard =
        runmat_runtime::output_context::push_output_count(context.requested_outputs);
    let current_class_context =
        runmat_runtime::class_registry::class_context_for_function(context.current_function_name);
    let _access_guard = current_class_context
        .map(|class_name| runmat_runtime::push_class_access_context(Some(class_name)))
        .transpose()?;
    let outputs = args
        .with_unbounded_values_async(|mut args| async move {
            let base = args.remove(0);
            runmat_runtime::execution::admit_executable_sequence_with(context.runtime, move || {
                runmat_runtime::object::dispatch::call_method_or_member_index_with_outputs_in_context(
                    context.runtime,
                    base,
                    context.identity,
                    args,
                    context.requested_outputs,
                    (!context.current_function_name.is_empty())
                        .then_some(context.current_function_name),
                    context.fallback_policy,
                )
            })?
            .await
        })
        .await??;
    Ok(Some(outputs))
}

pub fn handle_load_method(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    name: String,
    current_function_name: &str,
) -> Result<MethodHandling, RuntimeError> {
    let base = crate::interpreter::stack::pop_value(stack)?;
    let value = runmat_runtime::call::closures::load_method_closure(
        base,
        name,
        (!current_function_name.is_empty()).then_some(current_function_name),
    )?;
    stack.try_push(value)?;
    Ok(None)
}

pub fn handle_create_closure(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    func_name: String,
    capture_count: usize,
) -> Result<MethodHandling, RuntimeError> {
    call_closures::create_closure(stack, func_name, capture_count)?;
    Ok(None)
}

pub fn handle_create_semantic_closure(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    function: runmat_hir::FunctionId,
    display_name: String,
    capture_count: usize,
    source_role: runmat_types::FunctionSourceRole,
    lexical_environment: Option<runmat_value::LexicalEnvironment>,
) -> Result<MethodHandling, RuntimeError> {
    call_closures::create_semantic_closure(
        stack,
        function,
        display_name,
        capture_count,
        source_role,
        lexical_environment,
    )?;
    Ok(None)
}

pub fn handle_load_static_property(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    class_identity: &runmat_types::ClassIdentity,
    prop: &str,
) -> Result<MethodHandling, RuntimeError> {
    let value = obj_resolve::load_static_member(class_identity, prop, None)?;
    stack.try_push(value)?;
    Ok(None)
}

pub(crate) fn bind_constant_handles(
    class: &mut runmat_runtime::class_registry::RegisteredRuntimeClass,
    declaration: &crate::bytecode::Instr,
    product: &crate::SelectedClassProduct,
) -> Result<(), RuntimeError> {
    use crate::interpreter::errors::mex;
    for (name, property) in &mut class.properties {
        if property.is_constant
            && matches!(
                &property.default_value,
                Some(runmat_value::Value::HandleObject(_))
            )
        {
            if !product
                .declarations()
                .iter()
                .any(|owned| crate::bytecode::program::same_class_registration(declaration, owned))
            {
                return Err(mex(
                    "ClassMetadataConflict",
                    "constant handle declaration differs from the selected product",
                ));
            }
            let projection = product.invocation_projection()?;
            let (declared, _) = projection
                .receiver_property(&class.name, name)
                .filter(|(p, owner)| {
                    owner == &class.name
                        && p.is_constant
                        && matches!(&p.default_value, Some(runmat_value::Value::HandleObject(_)))
                })
                .ok_or_else(|| {
                    mex(
                        "ClassMetadataConflict",
                        "constant handle differs from its selected declaration",
                    )
                })?;
            property.default_value = declared.default_value;
        }
    }

    Ok(())
}

pub fn handle_register_class(
    registration: obj_class_def::ClassRegistration<crate::bytecode::instr::BytecodeClassProperty>,
    declaration: &crate::bytecode::Instr,
    registry: &crate::bytecode::FunctionRegistry,
) -> Result<MethodHandling, RuntimeError> {
    let mut checked = checked_class_registration(registration)?;
    // The script and the constructor can both execute RegisterClass.
    // Reuse only the exact constructor product in this executable.
    if checked
        .class
        .properties
        .values()
        .any(|p| p.is_constant && matches!(p.default_value, Some(Value::HandleObject(_))))
    {
        let mut candidates = registry.functions.values().filter_map(|body| {
            let owner = body.class_method_owner.as_ref()?;
            let product = body.selected_class_product.as_ref()?;
            (owner.role == runmat_types::ClassMethodRole::Constructor
                && product.class() == &checked.class.name
                && owner.declaring_class == checked.class.name
                && product.declarations().iter().any(|owned| {
                    crate::bytecode::program::same_class_registration(declaration, owned)
                }))
            .then_some(product)
        });
        if let Some(product) = candidates.next() {
            if candidates.next().is_none() {
                bind_constant_handles(&mut checked.class, declaration, product)?;
            }
        }
    }
    runmat_runtime::class_registry::register_open_class_declarations(vec![checked])?;
    Ok(None)
}

fn property_default_value(
    literal: PropertyDefaultLiteral,
) -> Result<Value, runmat_runtime::RuntimeError> {
    use runmat_runtime::class_registry::default_literal::{
        default_cell_value, default_matrix_value,
    };
    let elements = |elements: Vec<PropertyDefaultLiteral>| {
        elements
            .into_iter()
            .map(property_default_value)
            .collect::<Result<Vec<_>, _>>()
    };
    Ok(match literal {
        PropertyDefaultLiteral::EmptyDatetime => {
            runmat_runtime::class_registry::default_literal::empty_datetime()?
        }
        PropertyDefaultLiteral::EmptyDuration => {
            runmat_runtime::class_registry::default_literal::empty_duration()?
        }
        PropertyDefaultLiteral::EmptyMap => {
            runmat_runtime::builtins::containers::map::empty_map_default()?
        }
        PropertyDefaultLiteral::Struct(fields) => {
            let fields = fields
                .into_iter()
                .map(|(k, v)| property_default_value(v).map(|v| (k, v)))
                .collect::<Result<Vec<_>, _>>()?;
            Value::Struct(runmat_value::StructValue::from_fields_unbounded(fields))
        }
        PropertyDefaultLiteral::Num(value) => Value::Num(value),
        PropertyDefaultLiteral::Int(value) => Value::Int(value),
        PropertyDefaultLiteral::Bool(value) => Value::Bool(value),
        PropertyDefaultLiteral::String(value) => Value::String(value.into()),
        PropertyDefaultLiteral::CharRow(value) => {
            Value::CharArray(runmat_value::CharArray::literal(&value))
        }
        PropertyDefaultLiteral::Matrix {
            rows,
            cols,
            elements: items,
        } => default_matrix_value(rows, cols, elements(items)?)
            .map_err(|message| runmat_runtime::build_runtime_error(message).build())?,
        PropertyDefaultLiteral::Cell {
            rows,
            cols,
            elements: items,
        } => default_cell_value(rows, cols, elements(items)?)
            .map_err(|message| runmat_runtime::build_runtime_error(message).build())?,
    })
}

pub(crate) fn checked_class_registration(
    registration: obj_class_def::ClassRegistration<crate::bytecode::instr::BytecodeClassProperty>,
) -> Result<
    runmat_runtime::class_registry::CheckedClassRegistration<
        runmat_runtime::class_registry::DirectSuperclasses,
    >,
    RuntimeError,
> {
    let registration = registration.try_map_properties(|property| -> Result<_, RuntimeError> {
        let default_value = property
            .default_literal
            .map(property_default_value)
            .transpose()?;
        Ok(crate::object::class_def::RuntimeClassPropertyRegistration {
            events: property.events,
            is_transient: property.is_transient,
            is_hidden: property.is_hidden,
            is_abstract: property.is_abstract,
            name: property.name,
            is_static: property.is_static,
            is_constant: property.is_constant,
            is_dependent: property.is_dependent,
            default_value,
            get_access: property.get_access.clone(),
            set_access: property.set_access.clone(),
        })
    })?;
    Ok(obj_class_def::checked_class_registration(registration))
}

#[cfg(test)]
mod tests {
    use super::{descriptor_needs_continuation, publish_fixed_outputs};
    use runmat_value::Value;

    #[test]
    fn only_catalog_proven_noncallback_builtins_stay_inline() {
        let builtin = |name: &str| {
            runmat_runtime::call::descriptor::CallableDescriptor::resolved(
                runmat_hir::CallableIdentity::Builtin(runmat_types::BuiltinId(name.into())),
                Vec::new(),
                1,
                runmat_hir::CallableFallbackPolicy::None,
                runmat_runtime::call::descriptor::CallableCallKind::Direct,
            )
        };
        assert!(!descriptor_needs_continuation(&builtin("zeros")));
        assert!(descriptor_needs_continuation(&builtin("feval")));
        assert!(descriptor_needs_continuation(&builtin("not_catalogued")));
    }

    #[test]
    fn fixed_outputs_publish_values_without_a_transient_carrier() {
        let mut stack = crate::interpreter::stack::InterpreterStack::unbounded();
        publish_fixed_outputs(
            &mut stack,
            runmat_value::ValueSequence::comma_separated(vec![Value::Num(7.0)]).unwrap(),
            1,
        )
        .unwrap();
        assert_eq!(stack.as_slice(), &[Value::Num(7.0)]);
    }

    #[test]
    fn fixed_zero_outputs_leave_no_stack_value() {
        let mut stack = crate::interpreter::stack::InterpreterStack::unbounded();
        publish_fixed_outputs(
            &mut stack,
            runmat_value::ValueSequence::single(Value::Num(7.0)).unwrap(),
            0,
        )
        .unwrap();
        assert!(stack.is_empty());
    }

    #[test]
    fn checked_sequence_rejects_nested_legacy_carriers_before_publication() {
        let error = runmat_value::ValueSequence::comma_separated(vec![Value::output_list(vec![
            Value::Num(7.0),
        ])])
        .unwrap_err();
        assert!(matches!(
            error,
            runmat_value::ValueSequenceError::TransientValue(_)
        ));
    }
}
