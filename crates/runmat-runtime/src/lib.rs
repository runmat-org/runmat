#![allow(
    clippy::await_holding_lock,
    clippy::enum_variant_names,
    clippy::get_first,
    clippy::io_other_error,
    clippy::needless_range_loop,
    clippy::redundant_closure,
    clippy::result_large_err,
    clippy::too_many_arguments,
    clippy::useless_conversion
)]
#![cfg_attr(target_arch = "wasm32", allow(dead_code))]

// The web runtime fixtures require browser services, including WebGPU.
#[cfg(all(test, target_arch = "wasm32", feature = "plot-web"))]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

use runmat_types::MemberAccess;

use runmat_builtins::BuiltinErrorDescriptor;
use runmat_value::Value;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

pub mod aggregate;
pub mod value_text;
pub mod analysis;
pub mod builtin;
pub mod dispatcher;
pub mod geometry;
pub mod meshing;
pub mod operations;

pub mod callsite;
pub mod class_registry;
pub mod compatibility;
pub mod condition;
pub mod console;
pub mod context;
pub mod coverage;
pub mod data;
pub mod documentation_search;
pub mod execution;
pub mod foreign;
pub mod http;
pub mod indexing;
pub mod interaction;
pub mod interrupt;
pub mod iteration;
pub mod native;
pub mod numeric_region;
pub mod object;
pub mod output_context;
pub mod output_count;
pub mod parallel;
pub mod source_context;
pub mod tcp;
pub mod testing;
pub mod third_party_notices;
pub mod value_fact;

pub mod builtins;
pub mod call;
pub mod comparison;
pub mod plotting_hooks;
pub mod replay;
pub mod runtime_error;
pub mod sequence;
pub mod scalar_double;
pub mod unary_arithmetic;
pub mod user_functions;
pub mod warning_store;
pub(crate) mod warnings;
pub mod workspace;

#[cfg(test)]
mod architecture_tests;

/// Standard result type for runtime builtins.
pub type BuiltinResult<T> = Result<T, RuntimeError>;

pub const OBJECT_INDEX_PAREN: &str = "()";
pub const OBJECT_INDEX_BRACE: &str = "{}";
pub const OBJECT_INDEX_MEMBER: &str = ".";
pub const CALL_METHOD_BUILTIN_NAME: &str = "call_method";
pub const CALL_BOUND_METHOD_BUILTIN_NAME: &str = "__runmat_call_bound_method__";
pub const OBJECT_SUBSREF_METHOD: runmat_types::StaticMethodName =
    runmat_types::StaticMethodName::new("subsref");
pub const OBJECT_SUBSASGN_METHOD: runmat_types::StaticMethodName =
    runmat_types::StaticMethodName::new("subsasgn");
pub const OBJECT_NUM_ARGUMENTS_FROM_SUBSCRIPT_METHOD: runmat_types::StaticMethodName =
    runmat_types::StaticMethodName::new("numArgumentsFromSubscript");
pub const OBJECT_END_METHOD: runmat_types::StaticMethodName =
    runmat_types::StaticMethodName::new("end");
pub(crate) const IDENT_UNDEFINED_FUNCTION: &str = "RunMat:UndefinedFunction";
pub(crate) const HANDLE_VALID_FLAG_PROPERTY: &str = "__runmat_handle_valid__";

fn object_handle_flag_valid(obj: &runmat_value::ObjectInstance) -> bool {
    !matches!(
        obj.property(HANDLE_VALID_FLAG_PROPERTY),
        Some(Value::Bool(false))
    )
}

pub(crate) fn is_handle_valid(handle: &runmat_value::HandleRef) -> bool {
    if !handle.valid {
        return false;
    }
    is_handle_target_valid(handle)
}

pub(crate) fn is_handle_target_valid(handle: &runmat_value::HandleRef) -> bool {
    if handle.class_name == runmat_types::standard::HTML_VIEWER
        || handle.class_name == runmat_types::standard::MATLAB_PROJECT
    {
        // Selected receiver liveness requires the explicitly supplied
        // Runtime. The ordinary object flag cannot attest to that authority.
        return false;
    }
    let target = runmat_gc::gc_with_value(&handle.target, |target| match target {
        Value::Object(obj) => Some((
            object_handle_flag_valid(obj),
            obj.class_name() == handle.class_name.as_identity(),
            obj.graphics_receiver().cloned(),
        )),
        _ => None,
    })
    .ok()
    .flatten();
    match target {
        Some((true, true, Some(receiver))) => match receiver.kind() {
            runmat_value::GraphicsReceiverKind::Figure { .. } => {
                (handle.class_name == runmat_types::standard::FIGURE
                    || runmat_types::standard::is_graphics_property_control(&handle.class_name))
                    && plotting_hooks::graphics_receiver_valid(&receiver)
            }
            runmat_value::GraphicsReceiverKind::Axes { .. }
            | runmat_value::GraphicsReceiverKind::UiTable { .. }
            | runmat_value::GraphicsReceiverKind::AppControl { .. }
            | runmat_value::GraphicsReceiverKind::Menu
            | runmat_value::GraphicsReceiverKind::GridLayoutOptions { .. }
            | runmat_value::GraphicsReceiverKind::PlotChild { .. } => {
                // Exact class lookup also authenticates the registry lease.
                plotting_hooks::graphics_receiver_class(&receiver)
                    .is_some_and(|class| handle.class_name == class)
            }
        },
        Some((valid, exact_class, None)) => valid && exact_class,
        Some((_, _, Some(_))) => false,
        None => false,
    }
}

pub(crate) fn set_handle_valid(handle: &runmat_value::HandleRef, valid: bool) -> bool {
    let runtime = crate::context::legacy::active();
    crate::object::handle_validity::set(runtime.as_ref(), handle, valid).unwrap_or(false)
}

pub fn object_property_getter_name(field: &str) -> String {
    format!("get.{field}")
}

pub fn object_property_setter_name(field: &str) -> String {
    format!("set.{field}")
}

pub(crate) fn current_requested_outputs() -> usize {
    crate::output_count::current_output_count().unwrap_or(1)
}

thread_local! {
    static CONSTRUCTOR_RECEIVER_STACK: std::cell::RefCell<Vec<Value>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

struct ConstructorReceiverPollGuard {
    context: Option<std::rc::Rc<crate::context::RuntimeContextState>>,
}

impl Drop for ConstructorReceiverPollGuard {
    fn drop(&mut self) {
        if let Some(context) = &self.context {
            context.constructor_receivers.borrow_mut().pop();
        } else {
            CONSTRUCTOR_RECEIVER_STACK.with(|stack| {
                stack.borrow_mut().pop();
            });
        }
    }
}

fn push_constructor_receiver_for_poll(receiver: Value) -> ConstructorReceiverPollGuard {
    let context =
        crate::context::legacy::active().map(|context| std::rc::Rc::clone(context.state()));
    if let Some(context) = &context {
        context.constructor_receivers.borrow_mut().push(receiver);
    } else {
        CONSTRUCTOR_RECEIVER_STACK.with(|stack| {
            stack.borrow_mut().push(receiver);
        });
    }
    ConstructorReceiverPollGuard { context }
}

pub(crate) struct ConstructorReceiverFuture<Fut> {
    receiver: Value,
    future: Pin<Box<Fut>>,
}

impl<Fut: Future> Future for ConstructorReceiverFuture<Fut> {
    type Output = Fut::Output;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let _guard = push_constructor_receiver_for_poll(self.receiver.clone());
        self.future.as_mut().poll(cx)
    }
}

pub(crate) fn with_constructor_receiver<Fut>(
    receiver: Value,
    future: Fut,
) -> ConstructorReceiverFuture<Fut>
where
    Fut: Future,
{
    ConstructorReceiverFuture {
        receiver,
        future: Box::pin(future),
    }
}

fn constructor_receiver_class_name(receiver: &Value) -> Option<&runmat_types::ClassIdentity> {
    match receiver {
        Value::Object(obj) => Some(obj.class_name()),
        Value::HandleObject(handle) => Some(handle.class_name.as_identity()),
        _ => None,
    }
}

pub(crate) fn constructor_receiver_matches_class(
    receiver: &Value,
    class_name: &runmat_types::ClassIdentity,
) -> bool {
    constructor_receiver_class_name(receiver).is_some_and(|receiver_class| {
        receiver_class == class_name
            || crate::class_registry::is_class_or_subclass(receiver_class, class_name)
    })
}

fn find_constructor_receiver(
    stack: &[Value],
    class_name: &runmat_types::ClassIdentity,
) -> Option<Value> {
    stack
        .iter()
        .rev()
        .find(|receiver| constructor_receiver_matches_class(receiver, class_name))
        .cloned()
}

/// Capture a constructor's exact poll-selected receiver before its executable
/// can become an independently polled child. A different session's selected
/// context cannot supply this invocation's receiver.
pub(crate) fn constructor_receiver_in_context(
    context: &crate::context::RuntimeContext,
    class_name: &runmat_types::ClassIdentity,
) -> Option<Value> {
    if let Some(selected) = crate::context::legacy::active() {
        return std::rc::Rc::ptr_eq(selected.state(), context.state())
            .then(|| {
                find_constructor_receiver(
                    &context.state().constructor_receivers.borrow(),
                    class_name,
                )
            })
            .flatten();
    }
    CONSTRUCTOR_RECEIVER_STACK.with(|stack| find_constructor_receiver(&stack.borrow(), class_name))
}

fn active_constructor_receiver_for(class_name: &runmat_types::ClassIdentity) -> Option<Value> {
    if let Some(context) = crate::context::legacy::active() {
        return find_constructor_receiver(
            &context.state().constructor_receivers.borrow(),
            class_name,
        )
        .or_else(|| {
            context
                .captured_constructor_receiver()
                .filter(|receiver| constructor_receiver_matches_class(receiver, class_name))
                .cloned()
        });
    }
    CONSTRUCTOR_RECEIVER_STACK.with(|stack| find_constructor_receiver(&stack.borrow(), class_name))
}

fn undefined_callable_error(identity: &runmat_types::CallableIdentity) -> RuntimeError {
    let detail = crate::call::identity::undefined_callable_message(identity);
    build_runtime_error(detail)
        .with_identifier(IDENT_UNDEFINED_FUNCTION)
        .build()
}

#[cfg(test)]
fn build_shape_checked_cell(
    values: Vec<Value>,
    rows: usize,
    cols: usize,
    context: &str,
) -> Result<runmat_value::CellArray, RuntimeError> {
    runmat_value::CellArray::new(values, rows, cols).map_err(|err| {
        build_runtime_error(format!("{context}: {err}"))
            .with_identifier("RunMat:ShapeMismatch")
            .build()
    })
}

pub(crate) fn runtime_descriptor_error(
    builtin: &'static str,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    runtime_descriptor_error_with_message(builtin, error.message, error)
}

pub(crate) fn runtime_descriptor_error_with_detail(
    builtin: &'static str,
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    runtime_descriptor_error_with_message(
        builtin,
        format!("{}: {}", error.message, detail.as_ref()),
        error,
    )
}

fn runtime_descriptor_error_with_message(
    builtin: &'static str,
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(builtin);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

pub(crate) fn object_receiver_class_name(receiver: &Value) -> Option<runmat_types::ClassIdentity> {
    match receiver {
        Value::Object(obj) => Some(obj.class_name().clone()),
        Value::HandleObject(handle) => {
            let class_name = runmat_gc::gc_with_value(&handle.target, |target| match target {
                Value::Object(obj) => obj.class_name().clone(),
                _ => handle.class_name.as_identity().clone(),
            })
            .unwrap_or_else(|_| handle.class_name.as_identity().clone());
            Some(class_name)
        }
        Value::ObjectArray(array) => Some(array.class_name().clone()),
        _ => None,
    }
}

fn class_member_identity(
    class_name: &runmat_types::ClassIdentity,
    member: &str,
) -> runmat_types::CallableIdentity {
    let mut segments = class_name.qualified_name().0;
    segments.push(runmat_types::SymbolName(member.to_string()));
    runmat_types::CallableIdentity::ExternalName(runmat_types::QualifiedName(segments))
}

pub(crate) fn qualified_name_segments(name: &str) -> Vec<runmat_types::SymbolName> {
    name.split('.')
        .map(|segment| runmat_types::SymbolName(segment.to_string()))
        .collect()
}

pub(crate) fn is_well_formed_qualified_name(name: &str) -> bool {
    let segments = qualified_name_segments(name);
    segments.len() > 1 && segments.iter().all(|segment| !segment.0.is_empty())
}

pub(crate) fn callable_identity_for_handle_name(
    name: &str,
) -> (
    runmat_types::CallableIdentity,
    runmat_types::CallableFallbackPolicy,
) {
    if is_well_formed_qualified_name(name) {
        let segments = qualified_name_segments(name);
        (
            runmat_types::CallableIdentity::ExternalName(runmat_types::QualifiedName(segments)),
            runmat_types::CallableFallbackPolicy::ExternalBoundary,
        )
    } else {
        (
            runmat_types::CallableIdentity::DynamicName(runmat_types::SymbolName(name.to_string())),
            runmat_types::CallableFallbackPolicy::RuntimeNameResolution,
        )
    }
}

pub(crate) fn external_callable_identity_for_name(name: &str) -> runmat_types::CallableIdentity {
    if !is_well_formed_qualified_name(name) {
        runmat_types::CallableIdentity::ExternalName(runmat_types::QualifiedName(vec![
            runmat_types::SymbolName(name.to_string()),
        ]))
    } else {
        let segments = qualified_name_segments(name);
        runmat_types::CallableIdentity::ExternalName(runmat_types::QualifiedName(segments))
    }
}

pub(crate) async fn dispatch_object_external_member(
    class_name: runmat_types::ClassIdentity,
    member: &str,
    args: Vec<Value>,
    requested_outputs: usize,
) -> BuiltinResult<crate::execution::RootedValue> {
    dispatch_object_external_member_in_context(None, class_name, member, args, requested_outputs)
        .await
}

pub(crate) async fn dispatch_object_external_member_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    class_name: runmat_types::ClassIdentity,
    member: &str,
    args: Vec<Value>,
    requested_outputs: usize,
) -> BuiltinResult<crate::execution::RootedValue> {
    dispatch_callable_with_policy_in_context(
        runtime,
        class_member_identity(&class_name, member),
        runmat_types::CallableFallbackPolicy::ExternalBoundary,
        args,
        requested_outputs,
    )
    .await
}

fn require_single_sequence(sequence: runmat_value::ValueSequence) -> BuiltinResult<Value> {
    use crate::sequence::ResolveValueSequence;

    let values = sequence.resolve(
        runmat_types::SequenceUse::RequireSingle,
        crate::sequence::SequenceResolutionContext::default(),
    )?;
    Ok(crate::sequence::into_first_output(values)?.expect("one required output was resolved"))
}

#[cfg(test)]
pub(crate) async fn dispatch_callable_with_policy(
    identity: runmat_types::CallableIdentity,
    fallback_policy: runmat_types::CallableFallbackPolicy,
    args: Vec<Value>,
    requested_outputs: usize,
) -> BuiltinResult<crate::execution::RootedValue> {
    dispatch_callable_with_policy_in_context(
        None,
        identity,
        fallback_policy,
        args,
        requested_outputs,
    )
    .await
}

pub(crate) async fn dispatch_callable_with_policy_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    identity: runmat_types::CallableIdentity,
    fallback_policy: runmat_types::CallableFallbackPolicy,
    args: Vec<Value>,
    requested_outputs: usize,
) -> BuiltinResult<crate::execution::RootedValue> {
    dispatch_callable_with_policy_in_runtime(
        runtime,
        identity,
        fallback_policy,
        args,
        requested_outputs,
        None,
    )
    .await
    .and_then(crate::call::arguments::project_rooted_legacy_builtin_value_abi)
}

async fn dispatch_callable_with_policy_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    identity: runmat_types::CallableIdentity,
    fallback_policy: runmat_types::CallableFallbackPolicy,
    args: Vec<Value>,
    requested_outputs: usize,
    input_callsite: Option<crate::callsite::CallsiteInfo>,
) -> BuiltinResult<crate::execution::RootedValueSequence> {
    let args = match runtime {
        Some(runtime) => crate::execution::RootedValues::in_context(args, runtime)?,
        None => {
            crate::execution::RootedValues::new(args).map_err(|error| error.into_runtime_error())?
        }
    };
    dispatch_retained_callable_with_policy_in_runtime(
        runtime,
        identity,
        fallback_policy,
        args.into(),
        requested_outputs,
        input_callsite,
    )
    .await
}

pub(crate) async fn dispatch_retained_callable_with_policy_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    identity: runmat_types::CallableIdentity,
    fallback_policy: runmat_types::CallableFallbackPolicy,
    args: crate::call::BuiltinArguments,
    requested_outputs: usize,
) -> BuiltinResult<crate::execution::RootedValue> {
    dispatch_retained_callable_with_policy_in_runtime(
        runtime,
        identity,
        fallback_policy,
        args,
        requested_outputs,
        None,
    )
    .await
    .and_then(crate::call::arguments::project_rooted_legacy_builtin_value_abi)
}

pub(crate) async fn dispatch_retained_callable_with_policy_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    identity: runmat_types::CallableIdentity,
    fallback_policy: runmat_types::CallableFallbackPolicy,
    args: crate::call::BuiltinArguments,
    requested_outputs: usize,
    input_callsite: Option<crate::callsite::CallsiteInfo>,
) -> BuiltinResult<crate::execution::RootedValueSequence> {
    dispatch_prepared_callable_with_policy_in_runtime(
        runtime,
        identity,
        fallback_policy,
        args.into_supplied_function_arguments(runtime)?,
        requested_outputs,
        input_callsite,
    )
    .await
}

/// Internal continuation for the selected callee. Unlike the new-callee
/// adapter above, this must preserve its actual capture and routing roles.
pub(crate) async fn dispatch_prepared_callable_with_policy_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    identity: runmat_types::CallableIdentity,
    fallback_policy: runmat_types::CallableFallbackPolicy,
    args: crate::call::RootedFunctionArguments,
    requested_outputs: usize,
    input_callsite: Option<crate::callsite::CallsiteInfo>,
) -> BuiltinResult<crate::execution::RootedValueSequence> {
    let request = crate::user_functions::CallableRequest::rooted_resolved(
        identity.clone(),
        fallback_policy,
        args,
        requested_outputs,
    )
    .with_selected_runtime(runtime)
    .with_function_input_callsite(input_callsite.clone());
    let args = match crate::user_functions::try_call_semantic_descriptor_owned(request).await {
        std::ops::ControlFlow::Break(result) => return result,
        std::ops::ControlFlow::Continue(args) => crate::call::BuiltinArguments::new(args),
    };

    // An exact builtin identity is an executable target, not VM name fallback.
    // Keep its retained arguments on the same dispatcher used by direct calls.
    let name = match &identity {
        runmat_types::CallableIdentity::Builtin(id) => Some(id.0.clone()),
        _ => fallback_policy.vm_fallback_name_for(&identity),
    };
    if let Some(name) = name {
        return crate::callsite::with_callsite(
            input_callsite,
            crate::dispatcher::try_call_retained_builtin_sequence_with_outputs(
                &name,
                args,
                requested_outputs,
                runtime,
            ),
        )
        .await?
        .and_then(|result| result.ok_or_else(|| undefined_callable_error(&identity)));
    }

    Err(undefined_callable_error(&identity))
}

/// Legacy embedding result ABI; typed executors use the sequence entrypoints.
pub fn call_feval_async_with_outputs(
    func_value: Value,
    args: &[Value],
    requested_outputs: usize,
) -> impl std::future::Future<Output = Result<crate::execution::RootedValue, RuntimeError>> + '_ {
    let sequence = call_feval_sequence_async_with_outputs(func_value, args, requested_outputs);
    async move {
        sequence
            .await
            .and_then(crate::call::arguments::project_rooted_legacy_builtin_value_abi)
    }
}

pub fn call_feval_async_with_outputs_in_context<'a>(
    runtime: &'a crate::context::RuntimeContext,
    func_value: Value,
    args: &'a [Value],
    requested_outputs: usize,
) -> impl std::future::Future<Output = Result<crate::execution::RootedValue, RuntimeError>> + 'a {
    let sequence = call_feval_sequence_async_with_outputs_in_context(
        runtime,
        func_value,
        args,
        requested_outputs,
    );
    async move {
        sequence
            .await
            .and_then(crate::call::arguments::project_rooted_legacy_builtin_value_abi)
    }
}

pub fn call_feval_async_with_outputs_and_callsite_in_context<'a>(
    runtime: &'a crate::context::RuntimeContext,
    func_value: Value,
    args: &'a [Value],
    requested_outputs: usize,
    input_callsite: Option<crate::callsite::CallsiteInfo>,
) -> impl std::future::Future<Output = Result<crate::execution::RootedValue, RuntimeError>> + 'a {
    let sequence = call_feval_sequence_async_with_outputs_and_callsite_in_context(
        runtime,
        func_value,
        args,
        requested_outputs,
        input_callsite,
    );
    async move {
        sequence
            .await
            .and_then(crate::call::arguments::project_rooted_legacy_builtin_value_abi)
    }
}

/// Direct embedding callback call; no session binding authority is inferred
/// from an ambient poll scope.
pub fn call_feval_sequence_async_with_outputs(
    func_value: Value,
    args: &[Value],
    requested_outputs: usize,
) -> impl std::future::Future<Output = Result<crate::execution::RootedValueSequence, RuntimeError>> + '_
{
    let input_roots = runmat_value::validate_output_count(requested_outputs)
        .map_err(crate::sequence::sequence_error_to_runtime)
        .and_then(|_| crate::call::feval::admit_inputs(&func_value, args));
    async move {
        let _input_roots = input_roots?;
        let _guard = crate::output_count::push_output_count(Some(requested_outputs))?;
        Box::pin(crate::call::feval::invoke(
            None,
            Some(requested_outputs),
            func_value,
            args.to_vec(),
            None,
        ))
        .await
    }
}

pub fn call_feval_sequence_async_with_outputs_in_context<'a>(
    runtime: &'a crate::context::RuntimeContext,
    func_value: Value,
    args: &'a [Value],
    requested_outputs: usize,
) -> impl std::future::Future<Output = Result<crate::execution::RootedValueSequence, RuntimeError>> + 'a
{
    call_feval_sequence_async_with_outputs_and_callsite_in_context(
        runtime,
        func_value,
        args,
        requested_outputs,
        None,
    )
}

/// Invoke a callback without replacing the caller's admitted argument storage.
/// The target registration is retained when this future is constructed.
pub fn call_feval_retained_sequence_async_with_outputs_in_context<'a>(
    runtime: &'a crate::context::RuntimeContext,
    func_value: Value,
    args: crate::call::BuiltinArguments,
    requested_outputs: usize,
) -> impl std::future::Future<Output = Result<crate::execution::RootedValueSequence, RuntimeError>> + 'a
{
    call_feval_retained_sequence_async_with_outputs_and_callsite_in_context(
        runtime,
        func_value,
        args,
        requested_outputs,
        None,
    )
}

pub fn call_feval_retained_sequence_async_with_outputs_and_callsite_in_context<'a>(
    runtime: &'a crate::context::RuntimeContext,
    func_value: Value,
    args: crate::call::BuiltinArguments,
    requested_outputs: usize,
    input_callsite: Option<crate::callsite::CallsiteInfo>,
) -> impl std::future::Future<Output = Result<crate::execution::RootedValueSequence, RuntimeError>> + 'a
{
    let invocation = runmat_value::validate_output_count(requested_outputs)
        .map_err(crate::sequence::sequence_error_to_runtime)
        .map(|()| {
            crate::call::feval::invoke_retained(
                Some(runtime),
                func_value,
                args,
                requested_outputs,
                input_callsite,
            )
        });
    async move {
        let invocation = invocation?;
        runtime
            .scope(async {
                let _guard = crate::output_count::push_output_count(Some(requested_outputs))?;
                invocation.await
            })
            .await
    }
}

pub fn call_feval_sequence_async_with_outputs_and_callsite_in_context<'a>(
    runtime: &'a crate::context::RuntimeContext,
    func_value: Value,
    args: &'a [Value],
    requested_outputs: usize,
    input_callsite: Option<crate::callsite::CallsiteInfo>,
) -> impl std::future::Future<Output = Result<crate::execution::RootedValueSequence, RuntimeError>> + 'a
{
    let input_roots = runmat_value::validate_output_count(requested_outputs)
        .map_err(crate::sequence::sequence_error_to_runtime)
        .and_then(|_| crate::call::feval::admit_inputs(&func_value, args));
    async move {
        let _input_roots = input_roots?;
        runtime
            .scope(async {
                let _guard = crate::output_count::push_output_count(Some(requested_outputs))?;
                crate::call::feval::invoke(
                    Some(runtime),
                    Some(requested_outputs),
                    func_value,
                    args.to_vec(),
                    input_callsite,
                )
                .await
            })
            .await
    }
}

pub use runtime_error::{
    build_runtime_error, replay_error, replay_error_with_source, CallFrame,
    CallFrameDiagnosticSource, CallFrameSourceOwner, ErrorContext, GpuGatherRetry, ReplayErrorKind,
    RuntimeError, RuntimeErrorBuilder,
};

pub mod debug_context;

#[cfg(feature = "blas-lapack")]
pub mod blas;
#[cfg(feature = "blas-lapack")]
pub mod lapack;

// Link to Apple's Accelerate framework on macOS
#[cfg(all(feature = "blas-lapack", target_os = "macos"))]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {}

// Ensure OpenBLAS is linked on non-macOS platforms when BLAS/LAPACK is enabled
#[cfg(all(feature = "blas-lapack", not(target_os = "macos")))]
extern crate openblas_src;

pub use dispatcher::{
    call_builtin, call_builtin_async, call_builtin_async_in_context,
    call_builtin_async_with_outputs, call_builtin_async_with_outputs_in_context,
    call_builtin_sequence_async, call_builtin_sequence_async_in_context,
    call_builtin_sequence_async_with_outputs, call_builtin_sequence_async_with_outputs_in_context,
    class_access_context, gather_if_needed, gather_if_needed_async, is_gpu_value,
    push_class_access_context, value_contains_gpu,
};

#[cfg(feature = "plot-core")]
pub use builtins::plotting::{
    export_figure_scene as runtime_plot_export_figure_scene,
    import_figure_scene_async as runtime_plot_import_figure_scene_async,
    import_figure_scene_from_path_async as runtime_plot_import_figure_scene_from_path_async,
};
pub use replay::{
    runtime_export_workspace_state, runtime_import_workspace_state, WorkspaceReplayMode,
};

pub use runmat_macros::{register_fusion_spec, register_gpu_spec};

// Pruned legacy re-exports; prefer builtins::* and explicit shims only
// Transitional root-level shims for widely used helpers
pub use builtins::common::concatenation::{
    create_host_matrix_from_values, create_matrix_from_values, host_matrix_can_run_inline,
};
pub use builtins::common::elementwise::{
    elementwise_div, elementwise_mul, elementwise_neg, elementwise_pow, power,
};
pub use builtins::common::indexing::perform_indexing;
pub use builtins::common::matrix::{value_matmul, value_matmul_in_context};
// Explicitly re-export for external users of the VM that build matrices from values
// (kept above)
// Note: constants and mathematics modules only contain #[runtime_builtin] functions
// and don't export public items, so they don't need to be re-exported

#[cfg(feature = "blas-lapack")]
pub use blas::*;
#[cfg(feature = "blas-lapack")]
pub use lapack::*;

pub fn make_cell_with_shape(values: Vec<Value>, shape: Vec<usize>) -> Result<Value, String> {
    let ca = runmat_value::CellArray::new_with_shape(values, shape)
        .map_err(|e| format!("Cell creation error: {e}"))?;
    Ok(Value::Cell(ca))
}

pub(crate) fn make_cell(values: Vec<Value>, rows: usize, cols: usize) -> Result<Value, String> {
    make_cell_with_shape(values, vec![rows, cols])
}

// Object/handle utilities used by interpreter lowering for OOP/func handles

pub(crate) async fn rethrow_builtin(e: Value) -> crate::BuiltinResult<Value> {
    match e {
        Value::MException(me) => Err(runtime_error::error_from_exception(me)),
        Value::String(s) => Err(build_runtime_error(s.display().to_string()).build()),
        other => Err(build_runtime_error(format!(
            "RunMat:error: {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))
        .build()),
    }
}

// -------- Handle classes & events --------

pub(crate) async fn new_handle_object_builtin(class_name: String) -> crate::BuiltinResult<Value> {
    // Create an underlying object instance and wrap it in a handle
    let obj = create_class_object(class_name.clone()).await?;
    if matches!(obj, Value::HandleObject(_)) {
        return Ok(obj);
    }
    let gc = runmat_gc::gc_allocate(obj).map_err(|e| format!("gc: {e}"))?;
    Ok(Value::HandleObject(runmat_value::HandleRef {
        class_name: class_name.into(),
        target: gc,
        valid: true,
    }))
}

pub(crate) async fn isvalid_builtin(v: Value) -> crate::BuiltinResult<Value> {
    match v {
        Value::HandleObject(h) => Ok(Value::Bool(crate::is_handle_valid(&h))),
        Value::Listener(l) => Ok(Value::Bool(listener_is_valid(&l))),
        _ => Ok(Value::Bool(false)),
    }
}

mod event_runtime;
#[cfg(test)]
use event_runtime::reset_event_registry_for_test;
pub(crate) use event_runtime::{
    addlistener_builtin, invalidate_listener_registration, listener_is_valid, notify_builtin,
    EventRegistry,
};

pub(crate) fn canonicalize_callback_handle_for_semantic_resolution(
    callback: Value,
) -> Result<Value, RuntimeError> {
    fn normalize_handle_name(text: &str) -> Option<String> {
        let trimmed = text.trim();
        let name = trimmed.strip_prefix('@').unwrap_or(trimmed).trim();
        (!name.is_empty()).then(|| name.to_string())
    }

    fn resolve_text_handle(text: &str) -> Option<Value> {
        let name = normalize_handle_name(text)?;
        let function = crate::user_functions::resolve_semantic_function_by_name(&name)?;
        Some(crate::user_functions::bound_function_handle(name, function))
    }

    Ok(match callback {
        Value::String(text) => text
            .as_str()
            .and_then(resolve_text_handle)
            .unwrap_or_else(|| {
                crate::builtins::introspection::function_handle_text::dispatch_str2func(
                    Value::String(text.clone()),
                )
                .unwrap_or(Value::String(text))
            }),
        Value::StringArray(array) if array.data().len() == 1 => {
            let text = &array.data()[0];
            text.as_str()
                .and_then(resolve_text_handle)
                .unwrap_or_else(|| {
                    crate::builtins::introspection::function_handle_text::dispatch_str2func(
                        Value::StringArray(array.clone()),
                    )
                    .unwrap_or(Value::StringArray(array))
                })
        }
        Value::CharArray(chars) if chars.rows == 1 => {
            let text = chars.try_row_string().map_err(|source| {
                crate::runtime_error::semantic_error_with_source(
                    "InvalidCallback",
                    "callback name contains malformed UTF-16",
                    source,
                )
            })?;
            text.and_then(|text| resolve_text_handle(&text))
                .unwrap_or_else(|| {
                    crate::builtins::introspection::function_handle_text::dispatch_str2func(
                        Value::CharArray(chars.clone()),
                    )
                    .unwrap_or(Value::CharArray(chars))
                })
        }
        Value::ScopedFunctionHandle(handle) => Value::ScopedFunctionHandle(handle),
        Value::FunctionHandle(name) => {
            if let Some(function) = crate::user_functions::resolve_semantic_function_by_name(&name)
            {
                crate::user_functions::bound_function_handle(name.into_name_unbounded(), function)
            } else {
                Value::FunctionHandle(name)
            }
        }
        Value::ExternalFunctionHandle(name) => {
            if is_well_formed_qualified_name(&name) {
                if let Some(function) =
                    crate::user_functions::resolve_semantic_function_by_name(&name)
                {
                    return Ok(crate::user_functions::bound_function_handle(
                        name.into_name_unbounded(),
                        function,
                    ));
                }
            }
            Value::ExternalFunctionHandle(name)
        }
        Value::MethodFunctionHandle(name) => {
            if let Some(function) = crate::user_functions::resolve_semantic_function_by_name(&name)
            {
                crate::user_functions::bound_function_handle(name.into_name_unbounded(), function)
            } else {
                Value::MethodFunctionHandle(name)
            }
        }
        Value::Closure(closure) => {
            if closure.binding.is_none() {
                if let Some(function) =
                    crate::user_functions::resolve_semantic_function_by_name(&closure.function_name)
                {
                    return crate::call::closure_binding::bind_selected_closure(closure, function)
                        .map(Value::Closure);
                }
            }
            Value::Closure(closure)
        }
        other => other,
    })
}

pub(crate) async fn make_anon_builtin(params: String, body: String) -> crate::BuiltinResult<Value> {
    Ok(Value::string(format!("@anon({params}) {body}")))
}

pub async fn create_class_object(class_name: String) -> crate::BuiltinResult<Value> {
    let class_identity = runmat_types::ClassIdentity::new(class_name.clone()).map_err(|error| {
        build_runtime_error(format!("Invalid class name '{class_name}': {error}"))
            .with_identifier("RunMat:InvalidClassName")
            .build()
    })?;
    create_class_object_by_identity(class_identity).await
}

async fn create_class_object_by_identity(
    class_identity: runmat_types::ClassIdentity,
) -> crate::BuiltinResult<Value> {
    if crate::context::is_installed_build_task_snapshot_class(&class_identity) {
        return Err(build_runtime_error(
            "selected build task snapshots are issued by the task host",
        )
        .with_identifier("RunMat:BuildTool:SnapshotConstruction")
        .build());
    }
    if crate::class_registry::is_class_abstract(&class_identity) {
        return Err(build_runtime_error(format!(
            "Cannot instantiate abstract class '{}'.",
            class_identity
        ))
        .with_identifier("RunMat:AbstractMethodMissing")
        .build());
    }
    if let Some((chain, is_handle_class)) =
        crate::class_registry::construction_classes(&class_identity)?
    {
        let runtime = crate::context::legacy::active();
        let selected = runtime
            .as_ref()
            .and_then(|context| context.selected_object_class().cloned())
            .filter(|selected| selected.class() == &class_identity);
        if let Some(selected) = &selected {
            if selected.is_handle_class() != is_handle_class {
                return Err(build_runtime_error(
                    "selected object handle kind differs from its class ancestry",
                )
                .with_identifier("RunMat:ConstructorOwnerInvalid")
                .build());
            }
        }
        // Registry defaults remain rooted by the registry for this complete
        // construction. The empty fallback is one shared canonical Value.
        let empty_default =
            Value::Tensor(runmat_value::Tensor::new(vec![], vec![0, 0]).expect("empty tensor"));
        let defaults = || {
            chain
                .iter()
                .flat_map(|class| class.properties.iter())
                .filter_map(|(name, property)| {
                    (!property.is_static).then_some((
                        name.0.as_str(),
                        property.default_value.as_ref().unwrap_or(&empty_default),
                    ))
                })
        };
        let obj = if let Some(runtime) = &runtime {
            crate::execution::object::construct_registered_object_in_context(
                runtime,
                class_identity.display_name(),
                defaults(),
                selected,
            )?
            .with_owned(|value| match value {
                Value::Object(object) => object,
                _ => unreachable!("registered object construction returns an object"),
            })
        } else {
            let mut builder = runmat_value::UnboundedObjectBuilder::new(class_identity.clone());
            for (name, value) in defaults() {
                builder.insert(name.to_owned(), value.clone());
            }
            builder.finish()
        };
        if is_handle_class {
            let gc = runmat_gc::gc_allocate(Value::Object(obj)).map_err(|e| format!("gc: {e}"))?;
            Ok(Value::HandleObject(runmat_value::HandleRef {
                class_name: class_identity.into(),
                target: gc,
                valid: true,
            }))
        } else {
            Ok(Value::Object(obj))
        }
    } else if let Some(runtime) = crate::context::legacy::active() {
        crate::execution::object::construct_registered_object_in_context(
            &runtime,
            class_identity.display_name(),
            std::iter::empty(),
            None,
        )
        .map(|rooted| rooted.with_owned(|value| value))
    } else {
        Ok(Value::Object(runmat_value::ObjectInstance::new(
            class_identity,
        )))
    }
}

pub async fn call_super_constructor(
    runtime: &crate::context::RuntimeContext,
    class_identity: runmat_types::ClassIdentity,
    super_class_identity: runmat_types::ClassIdentity,
    args: Vec<Value>,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    let _argument_roots = crate::execution::RootedValueLease::for_values(args.iter())
        .map_err(|error| error.into_runtime_error())?;
    let selected = runtime
        .retained_super_constructor(&class_identity, &super_class_identity)?
        .cloned();
    if let Some(selected) = &selected {
        if selected.target.parent() != &super_class_identity {
            return Err(build_runtime_error(
                "retained super constructor disagrees with its admitted owner",
            )
            .with_identifier("RunMat:ConstructorOwnerInvalid")
            .build());
        }
        let accessible = match &selected.target {
            crate::context::RetainedSuperConstructorTarget::Implicit { .. } => true,
            crate::context::RetainedSuperConstructorTarget::Bound { access, .. } => match access {
                runmat_types::MemberAccess::Public => true,
                runmat_types::MemberAccess::Private => false,
                // The admitted caller body and immutable parent declaration
                // prove the lexical subclass for this exact call.
                runmat_types::MemberAccess::Protected => true,
            },
        };
        if !accessible {
            return Err(build_runtime_error("super constructor is not accessible")
                .with_identifier("RunMat:MethodPrivate")
                .build());
        }
    }
    let receiver = if let Some(active) = active_constructor_receiver_for(&class_identity) {
        active
    } else {
        create_class_object_by_identity(class_identity.clone()).await?
    };
    let _receiver_root = crate::execution::RootedValueLease::for_values(std::iter::once(&receiver))
        .map_err(|error| error.into_runtime_error())?;
    let ctor_result = with_constructor_receiver(receiver.clone(), async {
        if let Some(selected) = selected {
            match selected.target {
                crate::context::RetainedSuperConstructorTarget::Implicit { .. } => {
                    return Ok(None);
                }
                crate::context::RetainedSuperConstructorTarget::Bound {
                    binding, owner, ..
                } => {
                    let selected_runtime = runtime
                        .clone()
                        .with_constructor_receiver_for_method(Some(&owner))?
                        .with_retained_super_body(owner.clone(), binding.clone());
                    let result = crate::user_functions::try_call_bound_function_in_context(
                        &selected_runtime,
                        binding,
                        &args,
                        1,
                    )
                    .await
                    .ok_or_else(|| {
                        build_runtime_error("retained super constructor has no exact invoker")
                            .with_identifier("RunMat:BoundFunction:UnavailableInvoker")
                            .build()
                    })??;
                    return result
                        .try_map_owned(require_single_sequence, |error| error.into_runtime_error())
                        .map(Some);
                }
            }
        }
        let ctor_name = super_class_identity
            .display_name()
            .rsplit('.')
            .next()
            .filter(|name| !name.trim().is_empty())
            .unwrap_or(super_class_identity.display_name());
        let ctor_identity = runmat_types::MethodName::from(ctor_name);
        let qualified_ctor_identity =
            runmat_types::MethodName::from(super_class_identity.display_name());
        let ctor_lookup = crate::class_registry::lookup_method(
            &super_class_identity,
            &ctor_identity,
        )
        .or_else(|| {
            crate::class_registry::lookup_method(&super_class_identity, &qualified_ctor_identity)
        });
        let Some((ctor, registered_owner)) = ctor_lookup else {
            return Ok::<Option<crate::execution::RootedValue>, RuntimeError>(None);
        };
        let caller_class = crate::dispatcher::class_access_context();
        let accessible = match ctor.access {
            runmat_types::MemberAccess::Public => true,
            runmat_types::MemberAccess::Private => {
                caller_class.as_deref() == Some(&registered_owner)
            }
            runmat_types::MemberAccess::Protected => {
                caller_class.as_deref().is_some_and(|caller| {
                    crate::class_registry::is_class_or_subclass(caller, &registered_owner)
                })
            }
        };
        if !accessible {
            return Err(build_runtime_error("super constructor is not accessible")
                .with_identifier("RunMat:MethodPrivate")
                .build());
        }
        let Some(result) = crate::user_functions::try_call_semantic_function_by_name_in_context(
            Some(runtime),
            &ctor.function_name,
            &args,
            1,
        )
        .await
        else {
            return Err(build_runtime_error(
                "declared super constructor has no executable definition",
            )
            .with_identifier("RunMat:SuperConstructorUnavailable")
            .build());
        };
        result?
            .try_map_owned(require_single_sequence, |error| error.into_runtime_error())
            .map(Some)
    })
    .await?;
    let Some(ctor_result) = ctor_result else {
        return crate::execution::RootedValue::new(receiver)
            .map_err(|error| error.into_runtime_error());
    };
    fn merge_parent_props_into_object(
        runtime: &crate::context::RuntimeContext,
        receiver_obj: &mut runmat_value::ObjectInstance,
        ctor_result: Value,
        owner: Option<&runmat_gc::GcHandle>,
    ) -> Result<(), RuntimeError> {
        let mut insert = |name: &str, value: Value| -> Result<(), RuntimeError> {
            let displaced = crate::execution::object::replacement::replace_property(
                Some(runtime),
                receiver_obj,
                name,
                value,
                |message, source| {
                    crate::context::host_allocation::host_allocation_runtime_error(
                        Some(runtime),
                        "RunMat:SuperConstructorAllocation",
                        message,
                        source,
                    )
                },
                |message| crate::runtime_error::semantic_error("SuperConstructor", message),
            )?;
            if let Some(owner) = owner {
                let value = receiver_obj
                    .property(name)
                    .expect("published parent property remains present");
                runmat_gc::gc_record_handle_write(owner, value);
            }
            drop(displaced);
            Ok(())
        };
        match ctor_result {
            Value::Object(parent_obj) => {
                for (name, value) in parent_obj.properties().iter() {
                    insert(name, value.clone())?;
                }
            }
            Value::HandleObject(parent_handle) => {
                if let Some(owner) = owner {
                    if parent_handle.target == *owner {
                        if parent_handle.valid {
                            return Ok(());
                        }
                        return Err(build_runtime_error(
                            "super constructor returned invalid parent handle",
                        )
                        .build());
                    }
                }
                if !is_handle_valid(&parent_handle) {
                    return Err(build_runtime_error(
                        "super constructor returned invalid parent handle",
                    )
                    .build());
                }
                match runmat_gc::gc_clone_value(&parent_handle.target).map_err(|e| {
                    build_runtime_error(format!(
                        "super constructor returned stale parent handle: {e}"
                    ))
                    .build()
                })? {
                    Value::Object(parent_obj) => {
                        for (name, value) in parent_obj.properties().iter() {
                            insert(name, value.clone())?;
                        }
                    }
                    _ => {
                        return Err(build_runtime_error(
                            "super constructor returned non-object parent handle",
                        )
                        .build());
                    }
                }
            }
            Value::Struct(parent_fields) => {
                for (name, value) in parent_fields.fields.iter() {
                    insert(name, value.clone())?;
                }
            }
            _ => {}
        }
        Ok(())
    }
    ctor_result.with_owned(|ctor_result| {
        let merged = match receiver {
            Value::Object(mut receiver_obj) => {
                merge_parent_props_into_object(runtime, &mut receiver_obj, ctor_result, None)?;
                Ok::<Value, RuntimeError>(Value::Object(receiver_obj))
            }
            Value::HandleObject(handle) => {
                let merged = runmat_gc::gc_with_value_mut(&handle.target, |target| {
                    if let Value::Object(receiver_obj) = target {
                        if !object_handle_flag_valid(receiver_obj) {
                            return Err(build_runtime_error(
                                "super constructor receiver handle is invalid",
                            )
                            .build());
                        }
                        merge_parent_props_into_object(
                            runtime,
                            receiver_obj,
                            ctor_result,
                            Some(&handle.target),
                        )
                    } else {
                        Err(build_runtime_error(
                            "super constructor receiver target is not an object",
                        )
                        .build())
                    }
                })
                .map_err(|e| {
                    build_runtime_error(format!("super constructor receiver invalid: {e}")).build()
                })?;
                merged?;
                Ok(Value::HandleObject(handle))
            }
            _ => Ok(receiver),
        }?;
        crate::execution::RootedValue::new(merged).map_err(|error| error.into_runtime_error())
    })
}

pub async fn call_super_method(
    class_identity: runmat_types::ClassIdentity,
    super_class_identity: runmat_types::ClassIdentity,
    method_name: runmat_types::MethodName,
    args: Vec<Value>,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    call_super_method_with_selected_runtime(
        None,
        class_identity,
        super_class_identity,
        method_name,
        args,
        1,
    )
    .await?
    .try_map_owned(require_single_sequence, |error| error.into_runtime_error())
}

pub async fn call_super_method_in_context(
    runtime: &crate::context::RuntimeContext,
    class_identity: runmat_types::ClassIdentity,
    super_class_identity: runmat_types::ClassIdentity,
    method_name: runmat_types::MethodName,
    args: Vec<Value>,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    call_super_method_sequence_in_context(
        runtime,
        class_identity,
        super_class_identity,
        method_name,
        args,
        1,
    )
    .await?
    .try_map_owned(require_single_sequence, |error| error.into_runtime_error())
}

/// Execute the exact superclass method with the caller's output demand.
/// A no-output override can delegate without requesting a synthetic value.
pub async fn call_super_method_sequence_in_context(
    runtime: &crate::context::RuntimeContext,
    class_identity: runmat_types::ClassIdentity,
    super_class_identity: runmat_types::ClassIdentity,
    method_name: runmat_types::MethodName,
    args: Vec<Value>,
    requested_outputs: usize,
) -> crate::BuiltinResult<crate::execution::RootedValueSequence> {
    call_super_method_with_selected_runtime(
        Some(runtime),
        class_identity,
        super_class_identity,
        method_name,
        args,
        requested_outputs,
    )
    .await
}

async fn call_super_method_with_selected_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    class_identity: runmat_types::ClassIdentity,
    super_class_identity: runmat_types::ClassIdentity,
    method_name: runmat_types::MethodName,
    args: Vec<Value>,
    requested_outputs: usize,
) -> crate::BuiltinResult<crate::execution::RootedValueSequence> {
    let _argument_roots = crate::execution::RootedValueLease::for_values(args.iter())
        .map_err(|error| error.into_runtime_error())?;
    if let Some(facts) = args
        .first()
        .map(crate::object::protocol::selected_graph_receiver_facts)
        .transpose()?
        .flatten()
    {
        return crate::object::dispatch::call_selected_super_method(
            runtime,
            &class_identity,
            &super_class_identity,
            &method_name,
            args,
            facts,
            requested_outputs,
        )
        .await;
    }
    let Some((method, owner)) =
        crate::class_registry::lookup_method(&super_class_identity, &method_name)
    else {
        return Err(build_runtime_error(format!(
            "Undefined superclass method '{}@{}'",
            method_name, super_class_identity
        ))
        .with_identifier("RunMat:UndefinedFunction")
        .build());
    };
    if method.is_static {
        return Err(build_runtime_error(format!(
            "Superclass method '{}@{}' is static and cannot be called with super method syntax.",
            method_name, super_class_identity
        ))
        .with_identifier("RunMat:MethodStaticAccess")
        .build());
    }
    let access_allowed = match method.access {
        runmat_types::MemberAccess::Public => true,
        runmat_types::MemberAccess::Protected => {
            crate::class_registry::is_class_or_subclass(&class_identity, &owner)
        }
        runmat_types::MemberAccess::Private => class_identity == owner,
    };
    if !access_allowed {
        return Err(build_runtime_error(format!(
            "Method '{}@{}' is not accessible from class '{}'.",
            method_name, super_class_identity, class_identity
        ))
        .with_identifier("RunMat:MethodPrivate")
        .build());
    }
    let Some(result) = crate::user_functions::try_call_semantic_function_by_name_in_context(
        runtime,
        &method.function_name,
        &args,
        requested_outputs,
    )
    .await
    else {
        return Err(
            build_runtime_error(format!("Undefined function: {}", method.function_name))
                .with_identifier("RunMat:UndefinedFunction")
                .build(),
        );
    };
    result
}

// handle-object builtins removed for now

pub(crate) async fn classref_builtin(class_name: String) -> crate::BuiltinResult<Value> {
    let identity = runmat_types::ClassIdentity::new(class_name).map_err(|error| {
        build_runtime_error(format!("classref: {error}"))
            .with_identifier("RunMat:InvalidClassName")
            .build()
    })?;
    Ok(Value::ClassRef(identity.into()))
}

pub(crate) async fn register_test_classes_builtin() -> crate::BuiltinResult<Value> {
    let mut props = std::collections::HashMap::new();
    props.insert(
        "x".into(),
        crate::class_registry::RuntimeProperty {
            display: None,
            name: "x".into(),
            is_static: false,
            is_constant: false,
            is_dependent: false,
            get_access: MemberAccess::Public,
            set_access: MemberAccess::Public,
            default_value: Some(Value::Num(0.0)),
        },
    );
    props.insert(
        "y".into(),
        crate::class_registry::RuntimeProperty {
            display: None,
            name: "y".into(),
            is_static: false,
            is_constant: false,
            is_dependent: false,
            get_access: MemberAccess::Public,
            set_access: MemberAccess::Public,
            default_value: Some(Value::Num(0.0)),
        },
    );
    props.insert(
        "staticValue".into(),
        crate::class_registry::RuntimeProperty {
            display: None,
            name: "staticValue".into(),
            is_static: true,
            is_constant: false,
            is_dependent: false,
            get_access: MemberAccess::Public,
            set_access: MemberAccess::Public,
            default_value: Some(Value::Num(42.0)),
        },
    );
    props.insert(
        "secret".into(),
        crate::class_registry::RuntimeProperty {
            display: None,
            name: "secret".into(),
            is_static: false,
            is_constant: false,
            is_dependent: false,
            get_access: MemberAccess::Private,
            set_access: MemberAccess::Private,
            default_value: Some(Value::Num(99.0)),
        },
    );
    let mut methods = std::collections::HashMap::new();
    methods.insert(
        "move".into(),
        crate::class_registry::RuntimeMethod {
            display: None,
            name: "move".into(),
            is_static: false,
            is_abstract: false,
            is_sealed: false,
            access: MemberAccess::Public,
            function_name: "Point.move".into(),
            implicit_class_argument: None,
            role: runmat_types::ClassMethodRole::Ordinary,
        },
    );
    methods.insert(
        "origin".into(),
        crate::class_registry::RuntimeMethod {
            display: None,
            name: "origin".into(),
            is_static: true,
            is_abstract: false,
            is_sealed: false,
            access: MemberAccess::Public,
            function_name: "Point.origin".into(),
            implicit_class_argument: None,
            role: runmat_types::ClassMethodRole::Ordinary,
        },
    );
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: "Point".into(),
        parent: None,
        properties: props,
        methods,
    });

    // Namespaced class example: pkg.PointNS with same shape as Point
    let mut ns_props = std::collections::HashMap::new();
    ns_props.insert(
        "x".into(),
        crate::class_registry::RuntimeProperty {
            display: None,
            name: "x".into(),
            is_static: false,
            is_constant: false,
            is_dependent: false,
            get_access: MemberAccess::Public,
            set_access: MemberAccess::Public,
            default_value: Some(Value::Num(1.0)),
        },
    );
    ns_props.insert(
        "y".into(),
        crate::class_registry::RuntimeProperty {
            display: None,
            name: "y".into(),
            is_static: false,
            is_constant: false,
            is_dependent: false,
            get_access: MemberAccess::Public,
            set_access: MemberAccess::Public,
            default_value: Some(Value::Num(2.0)),
        },
    );
    let ns_methods = std::collections::HashMap::new();
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: "pkg.PointNS".into(),
        parent: None,
        properties: ns_props,
        methods: ns_methods,
    });

    // Inheritance: Shape (base) and Circle (derived)
    let shape_props = std::collections::HashMap::new();
    let mut shape_methods = std::collections::HashMap::new();
    shape_methods.insert(
        "area".into(),
        crate::class_registry::RuntimeMethod {
            display: None,
            name: "area".into(),
            is_static: false,
            is_abstract: false,
            is_sealed: false,
            access: MemberAccess::Public,
            function_name: "Shape.area".into(),
            implicit_class_argument: None,
            role: runmat_types::ClassMethodRole::Ordinary,
        },
    );
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: "Shape".into(),
        parent: None,
        properties: shape_props,
        methods: shape_methods,
    });

    let mut circle_props = std::collections::HashMap::new();
    circle_props.insert(
        "r".into(),
        crate::class_registry::RuntimeProperty {
            display: None,
            name: "r".into(),
            is_static: false,
            is_constant: false,
            is_dependent: false,
            get_access: MemberAccess::Public,
            set_access: MemberAccess::Public,
            default_value: Some(Value::Num(0.0)),
        },
    );
    let mut circle_methods = std::collections::HashMap::new();
    circle_methods.insert(
        "area".into(),
        crate::class_registry::RuntimeMethod {
            display: None,
            name: "area".into(),
            is_static: false,
            is_abstract: false,
            is_sealed: false,
            access: MemberAccess::Public,
            function_name: "Circle.area".into(),
            implicit_class_argument: None,
            role: runmat_types::ClassMethodRole::Ordinary,
        },
    );
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: "Circle".into(),
        parent: Some("Shape".into()),
        properties: circle_props,
        methods: circle_methods,
    });

    // Constructor demo class: Ctor with static constructor method Ctor
    let ctor_props = std::collections::HashMap::new();
    let mut ctor_methods = std::collections::HashMap::new();
    ctor_methods.insert(
        "Ctor".into(),
        crate::class_registry::RuntimeMethod {
            display: None,
            name: "Ctor".into(),
            is_static: true,
            is_abstract: false,
            is_sealed: false,
            access: MemberAccess::Public,
            function_name: "Ctor.Ctor".into(),
            implicit_class_argument: None,
            role: runmat_types::ClassMethodRole::Constructor,
        },
    );
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: "Ctor".into(),
        parent: None,
        properties: ctor_props,
        methods: ctor_methods,
    });

    // Overloaded indexing demo class: OverIdx with subsref/subsasgn
    let overidx_props = std::collections::HashMap::new();
    let mut overidx_methods = std::collections::HashMap::new();
    overidx_methods.insert(
        OBJECT_SUBSREF_METHOD.into(),
        crate::class_registry::RuntimeMethod {
            display: None,
            name: OBJECT_SUBSREF_METHOD.into(),
            is_static: false,
            is_abstract: false,
            is_sealed: false,
            access: MemberAccess::Public,
            function_name: format!("OverIdx.{OBJECT_SUBSREF_METHOD}"),
            implicit_class_argument: None,
            role: runmat_types::ClassMethodRole::Ordinary,
        },
    );
    overidx_methods.insert(
        OBJECT_SUBSASGN_METHOD.into(),
        crate::class_registry::RuntimeMethod {
            display: None,
            name: OBJECT_SUBSASGN_METHOD.into(),
            is_static: false,
            is_abstract: false,
            is_sealed: false,
            access: MemberAccess::Public,
            function_name: format!("OverIdx.{OBJECT_SUBSASGN_METHOD}"),
            implicit_class_argument: None,
            role: runmat_types::ClassMethodRole::Ordinary,
        },
    );
    overidx_methods.insert(
        crate::builtins::introspection::object_indexing::NUM_ARGUMENTS_FROM_SUBSCRIPT_METHOD.into(),
        crate::class_registry::RuntimeMethod {
            display: None,
            name:
                crate::builtins::introspection::object_indexing::NUM_ARGUMENTS_FROM_SUBSCRIPT_METHOD
                    .into(),
            is_static: false,
            is_abstract: false,
            is_sealed: false,
            access: MemberAccess::Public,
            function_name: format!(
                "OverIdx.{}",
                crate::builtins::introspection::object_indexing::NUM_ARGUMENTS_FROM_SUBSCRIPT_METHOD
            ),
            implicit_class_argument: None,
            role: runmat_types::ClassMethodRole::Ordinary,
        },
    );
    for (name, is_static) in [
        (
            crate::builtins::introspection::object_serialization::SAVEOBJ_METHOD,
            false,
        ),
        (
            crate::builtins::introspection::object_serialization::LOADOBJ_METHOD,
            true,
        ),
    ] {
        overidx_methods.insert(
            name.into(),
            crate::class_registry::RuntimeMethod {
                display: None,
                name: name.into(),
                is_static,
                is_abstract: false,
                is_sealed: false,
                access: MemberAccess::Public,
                function_name: format!("OverIdx.{name}"),
                implicit_class_argument: None,
                role: runmat_types::ClassMethodRole::Ordinary,
            },
        );
    }
    for name in [
        "plus", "times", "mtimes", "lt", "gt", "eq", "uplus", "rdivide", "mrdivide", "ldivide",
        "mldivide", "and", "or", "xor",
    ] {
        overidx_methods.insert(
            name.into(),
            crate::class_registry::RuntimeMethod {
                display: None,
                name: name.into(),
                is_static: false,
                is_abstract: false,
                is_sealed: false,
                access: MemberAccess::Public,
                function_name: format!("OverIdx.{name}"),
                implicit_class_argument: None,
                role: runmat_types::ClassMethodRole::Ordinary,
            },
        );
    }
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: "OverIdx".into(),
        parent: None,
        properties: overidx_props,
        methods: overidx_methods,
    });

    // Class without indexing protocol methods, used by negative subsref/subsasgn contracts.
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: "NoIdx".into(),
        parent: None,
        properties: std::collections::HashMap::new(),
        methods: std::collections::HashMap::new(),
    });
    Ok(Value::Num(1.0))
}

#[cfg(feature = "test-classes")]
pub async fn test_register_classes() {
    let _ = register_test_classes_builtin().await;
}

/// Emit a warning through the session warning policy (`warning off ID`
/// applies) on behalf of a host-owned command such as `buildtool`.
#[doc(hidden)]
pub fn emit_command_warning(
    command: &str,
    identifier: &str,
    message: &str,
) -> Result<(), RuntimeError> {
    warnings::emit(warnings::WarningRequest {
        builtin: command,
        identifier,
        message,
        show_identifier: false,
    })
}

#[cfg(test)]
mod tests;
