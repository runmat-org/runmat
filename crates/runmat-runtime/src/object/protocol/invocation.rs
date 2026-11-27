use super::ResolvedObjectMethodTarget;
use super::{
    ObjectProtocolCallingConvention, ProtocolResolution, ResolvedObjectMethod, RetainedObjectMethod,
};
use crate::call::descriptor::{CallableCallKind, CallableDescriptor};
use crate::context::RuntimeContext;
use crate::execution::{RootedValue, RootedValueSequence};
use crate::object::indexing::ObjectSubscriptPath;
use crate::runtime_error::semantic_error;
use crate::RuntimeError;
use runmat_value::Value;
use std::future::Future;
use std::rc::Rc;
use std::sync::Arc;
mod deferred_native;

pub fn invoke_resolved_object_protocol<'resolution>(
    resolution: &'resolution ProtocolResolution,
    base: Value,
    path: ObjectSubscriptPath,
    requested_outputs: usize,
) -> impl Future<Output = Result<RootedValueSequence, RuntimeError>> + use<'resolution> {
    invoke_resolved_object_protocol_with_runtime(
        crate::context::legacy::active(),
        resolution,
        base,
        path,
        requested_outputs,
    )
}

pub fn invoke_resolved_object_protocol_in_context<'runtime, 'resolution>(
    runtime: &'runtime RuntimeContext,
    resolution: &'resolution ProtocolResolution,
    base: Value,
    path: ObjectSubscriptPath,
    requested_outputs: usize,
) -> impl Future<Output = Result<RootedValueSequence, RuntimeError>> + use<'runtime, 'resolution> {
    invoke_resolved_object_protocol_with_context(
        Some(runtime),
        resolution,
        base,
        path,
        requested_outputs,
    )
}

pub(crate) fn invoke_resolved_object_protocol_with_context<'runtime, 'resolution>(
    runtime: Option<&'runtime RuntimeContext>,
    resolution: &'resolution ProtocolResolution,
    base: Value,
    path: ObjectSubscriptPath,
    requested_outputs: usize,
) -> impl Future<Output = Result<RootedValueSequence, RuntimeError>> + use<'runtime, 'resolution> {
    invoke_resolved_object_protocol_with_runtime(
        runtime.cloned(),
        resolution,
        base,
        path,
        requested_outputs,
    )
}
fn invoke_resolved_object_protocol_with_runtime<'resolution>(
    runtime: Option<RuntimeContext>,
    resolution: &'resolution ProtocolResolution,
    base: Value,
    path: ObjectSubscriptPath,
    requested_outputs: usize,
) -> impl Future<Output = Result<RootedValueSequence, RuntimeError>> + use<'resolution> {
    let inputs = crate::context::with_original_scope(runtime.as_ref(), || {
        retain_protocol_inputs(runtime.as_ref(), &base, &path)
    });
    let selected = runtime.clone();
    let work = async move {
        let runtime = runtime.as_ref();
        let _inputs = inputs?;
        invoke_resolved_object_protocol_in_scope(runtime, resolution, base, path, requested_outputs)
            .await
    };
    super::context::scope(selected.as_ref(), work)
}

async fn invoke_resolved_object_protocol_in_scope(
    runtime: Option<&RuntimeContext>,
    resolution: &ProtocolResolution,
    base: Value,
    path: ObjectSubscriptPath,
    requested_outputs: usize,
) -> Result<RootedValueSequence, RuntimeError> {
    let Some(method) = resolution else {
        return Err(semantic_error(
            "MissingObjectProtocol",
            "object indexing does not define the requested protocol",
        ));
    };
    let arguments = invocation_arguments(runtime, method, base, path)?;
    invoke_resolved_object_method_retained(runtime, method, arguments, requested_outputs).await
}

/// Invoke a prepared assignment protocol with the exact comma-separated RHS.
/// The sequence remains an argument list and can never be stored as one
/// language value.
pub fn invoke_resolved_object_assignment<'method>(
    method: &'method ResolvedObjectMethod,
    base: Value,
    path: ObjectSubscriptPath,
    values: Vec<Value>,
) -> impl Future<Output = Result<RootedValue, RuntimeError>> + use<'method> {
    let values = runmat_value::ValueSequence::comma_separated(values)
        .map_err(crate::sequence::sequence_error_to_runtime);
    invoke_resolved_object_assignment_result(
        crate::context::legacy::active(),
        method,
        base,
        path,
        values,
    )
}

pub fn invoke_resolved_object_assignment_in_context<'runtime, 'method>(
    runtime: &'runtime RuntimeContext,
    method: &'method ResolvedObjectMethod,
    base: Value,
    path: ObjectSubscriptPath,
    values: Vec<Value>,
) -> impl Future<Output = Result<RootedValue, RuntimeError>> + use<'runtime, 'method> {
    let values = crate::context::with_original_scope(Some(runtime), || {
        runmat_value::ValueSequence::comma_separated(values)
            .map_err(crate::sequence::sequence_error_to_runtime)
    });
    invoke_resolved_object_assignment_result(Some(runtime.clone()), method, base, path, values)
}

pub(crate) fn invoke_resolved_object_assignment_sequence<'method>(
    method: &'method ResolvedObjectMethod,
    base: Value,
    path: ObjectSubscriptPath,
    values: runmat_value::ValueSequence,
) -> impl Future<Output = Result<RootedValue, RuntimeError>> + use<'method> {
    invoke_resolved_object_assignment_with_runtime(
        crate::context::legacy::active(),
        method,
        base,
        path,
        values,
    )
}

pub fn invoke_resolved_object_assignment_sequence_in_context<'runtime, 'method>(
    runtime: &'runtime RuntimeContext,
    method: &'method ResolvedObjectMethod,
    base: Value,
    path: ObjectSubscriptPath,
    values: runmat_value::ValueSequence,
) -> impl Future<Output = Result<RootedValue, RuntimeError>> + use<'runtime, 'method> {
    invoke_resolved_object_assignment_with_context(Some(runtime), method, base, path, values)
}

pub(crate) fn invoke_resolved_object_assignment_with_context<'runtime, 'method>(
    runtime: Option<&'runtime RuntimeContext>,
    method: &'method ResolvedObjectMethod,
    base: Value,
    path: ObjectSubscriptPath,
    values: runmat_value::ValueSequence,
) -> impl Future<Output = Result<RootedValue, RuntimeError>> + use<'runtime, 'method> {
    invoke_resolved_object_assignment_with_runtime(runtime.cloned(), method, base, path, values)
}
fn invoke_resolved_object_assignment_with_runtime<'method>(
    runtime: Option<RuntimeContext>,
    method: &'method ResolvedObjectMethod,
    base: Value,
    path: ObjectSubscriptPath,
    values: runmat_value::ValueSequence,
) -> impl Future<Output = Result<RootedValue, RuntimeError>> + use<'method> {
    invoke_resolved_object_assignment_result(runtime, method, base, path, Ok(values))
}
fn invoke_resolved_object_assignment_result<'method>(
    runtime: Option<RuntimeContext>,
    method: &'method ResolvedObjectMethod,
    base: Value,
    path: ObjectSubscriptPath,
    values: Result<runmat_value::ValueSequence, RuntimeError>,
) -> impl Future<Output = Result<RootedValue, RuntimeError>> + use<'method> {
    let (inputs, values) = crate::context::with_original_scope(runtime.as_ref(), || {
        let inputs = retain_protocol_inputs(runtime.as_ref(), &base, &path);
        let values = values.and_then(|values| match runtime.as_ref() {
            Some(runtime) => RootedValueSequence::in_context(values, runtime),
            None => RootedValueSequence::new(values).map_err(|e| e.into_runtime_error()),
        });
        (inputs, values)
    });
    let selected = runtime.clone();
    let work = async move {
        let runtime = runtime.as_ref();
        let _inputs = inputs?;
        invoke_resolved_object_assignment_in_scope(runtime, method, base, path, values?).await
    };
    super::context::scope(selected.as_ref(), work)
}

async fn invoke_resolved_object_assignment_in_scope(
    runtime: Option<&RuntimeContext>,
    method: &ResolvedObjectMethod,
    base: Value,
    path: ObjectSubscriptPath,
    values: RootedValueSequence,
) -> Result<RootedValue, RuntimeError> {
    if path.has_deferred_end() {
        return deferred_native::assign(runtime, method, base, path, values).await;
    }
    let arguments = invocation_arguments(runtime, method, base, path)?;
    let count = arguments
        .len()
        .checked_add(values.len())
        .ok_or_else(|| semantic_error("CallableArguments", "argument count overflows"))?;
    let combined = initialize_arguments(runtime, count, |index| {
        Ok(if index < arguments.len() {
            arguments.get(index).expect("prefix argument").clone()
        } else {
            values.as_slice()[index - arguments.len()].clone()
        })
    })?;
    invoke_resolved_object_method_retained(runtime, method, combined, 1)
        .await?
        .try_into_single()
}

pub fn invoke_resolved_object_method<'method>(
    method: &'method ResolvedObjectMethod,
    arguments: Vec<Value>,
    requested_outputs: usize,
) -> impl Future<Output = Result<RootedValueSequence, RuntimeError>> + use<'method> {
    invoke_resolved_object_method_with_runtime(
        crate::context::legacy::active(),
        method,
        arguments,
        requested_outputs,
    )
}

pub fn invoke_resolved_object_method_in_context<'runtime, 'method>(
    runtime: &'runtime RuntimeContext,
    method: &'method ResolvedObjectMethod,
    arguments: Vec<Value>,
    requested_outputs: usize,
) -> impl Future<Output = Result<RootedValueSequence, RuntimeError>> + use<'runtime, 'method> {
    invoke_resolved_object_method_with_context(Some(runtime), method, arguments, requested_outputs)
}

/// Workspace intrinsics may share a spelling with a receiver method. Select
/// the declared first receiver before the intrinsic interprets it as source
/// text. Once selected, method errors cannot fall back to the script path.
#[cfg(not(target_arch = "wasm32"))]
#[doc(hidden)]
pub async fn try_invoke_workspace_builtin_receiver(
    runtime: &RuntimeContext,
    method: &runmat_types::MethodName,
    inputs: WorkspaceBuiltinArguments<'_>,
    requested_outputs: usize,
) -> Result<Option<RootedValue>, RuntimeError> {
    let arguments = inputs.view();
    let Some(receiver) = arguments.first() else {
        return Ok(None);
    };
    let selected = {
        let _scope = runtime.enter();
        super::resolve_declared_object_method(
            receiver,
            method,
            &super::ObjectAccessContext::default(),
        )?
    };
    let Some(selected) = selected else {
        return Ok(None);
    };
    let arguments = match inputs {
        WorkspaceBuiltinArguments::Legacy(arguments) => {
            initialize_arguments(Some(runtime), arguments.len(), |index| {
                Ok(arguments[index].clone())
            })?
        }
        WorkspaceBuiltinArguments::Retained(arguments) => arguments.fork(),
    };
    let result = invoke_resolved_object_method_retained(
        Some(runtime),
        &selected,
        arguments,
        requested_outputs,
    )
    .await?;
    Ok(Some(result.into_legacy_value_with_roots()))
}

/// Borrow either the existing value-only invocation or the exact retained
/// compiler argument collection. The receiver is the first value in that same
/// owner; callers cannot provide a separate receiver view and layout.
#[doc(hidden)]
pub enum WorkspaceBuiltinArguments<'a> {
    Legacy(crate::call::FunctionArgumentView<'a>),
    Retained(&'a crate::call::BuiltinArguments),
}

impl<'a> WorkspaceBuiltinArguments<'a> {
    pub fn view(&self) -> crate::call::FunctionArgumentView<'a> {
        match self {
            Self::Legacy(arguments) => *arguments,
            Self::Retained(arguments) => (*arguments).view(),
        }
    }
}

/// Invoke the method selected for a bare source statement. A declared
/// no-output method has no value to publish to `ans`; an ordinary method
/// still owes the statement one scalar result. Explicit output requests must
/// instead use `invoke_resolved_object_method_in_context` with their count.
pub async fn invoke_resolved_object_method_for_statement_in_context(
    runtime: &RuntimeContext,
    method: &ResolvedObjectMethod,
    arguments: Vec<Value>,
) -> Result<Option<RootedValue>, RuntimeError> {
    let requested_outputs = automatic_method_output_count(method)?;
    let result =
        invoke_resolved_object_method_in_context(runtime, method, arguments, requested_outputs)
            .await?;
    if requested_outputs == 0 {
        Ok(None)
    } else {
        result.try_into_single().map(Some)
    }
}

/// Read the selected callable's output contract, not its member spelling.
/// Source-authored methods with the same name retain their scalar request.
pub(crate) fn automatic_method_output_count(
    method: &ResolvedObjectMethod,
) -> Result<usize, RuntimeError> {
    if !super::resolved_method_is_current(method) {
        return Err(stale_selected_method());
    }
    Ok(usize::from(!matches!(
        &method.target,
        ResolvedObjectMethodTarget::Named(runmat_types::CallableIdentity::Builtin(id))
        | ResolvedObjectMethodTarget::SelectedHost(_, id)
            if method.fallback == runmat_types::CallableFallbackPolicy::None
                && runmat_builtins::builtin_declares_zero_outputs(&id.0)
    )))
}

fn invoke_resolved_object_method_with_context<'runtime, 'method>(
    runtime: Option<&'runtime RuntimeContext>,
    method: &'method ResolvedObjectMethod,
    arguments: Vec<Value>,
    requested_outputs: usize,
) -> impl Future<Output = Result<RootedValueSequence, RuntimeError>> + use<'runtime, 'method> {
    invoke_resolved_object_method_with_runtime(
        runtime.cloned(),
        method,
        arguments,
        requested_outputs,
    )
}
fn invoke_resolved_object_method_with_runtime<'method>(
    runtime: Option<RuntimeContext>,
    method: &'method ResolvedObjectMethod,
    arguments: Vec<Value>,
    requested_outputs: usize,
) -> impl Future<Output = Result<RootedValueSequence, RuntimeError>> + use<'method> {
    let arguments = crate::context::with_original_scope(runtime.as_ref(), || {
        retained_arguments(runtime.as_ref(), arguments)
    });
    let selected = runtime.clone();
    let work = async move {
        let runtime = runtime.as_ref();
        invoke_resolved_object_method_in_scope(
            runtime,
            method,
            arguments?,
            requested_outputs,
            false,
        )
        .await
    };
    super::context::scope(selected.as_ref(), work)
}

pub(crate) fn invoke_resolved_object_method_retained<'a>(
    runtime: Option<&'a RuntimeContext>,
    method: &'a ResolvedObjectMethod,
    arguments: crate::call::BuiltinArguments,
    requested_outputs: usize,
) -> impl Future<Output = Result<RootedValueSequence, RuntimeError>> + 'a {
    super::context::scope(
        runtime,
        invoke_resolved_object_method_in_scope(
            runtime,
            method,
            arguments,
            requested_outputs,
            false,
        ),
    )
}

/// A statement `obj.m()` / `obj.m();` calls the method with nargout = 0; its
/// first output, when the body assigned it, is returned for ans.
pub(crate) fn invoke_resolved_object_method_for_statement<'a>(
    runtime: Option<&'a RuntimeContext>,
    method: &'a ResolvedObjectMethod,
    arguments: crate::call::BuiltinArguments,
) -> impl Future<Output = Result<RootedValueSequence, RuntimeError>> + 'a {
    super::context::scope(
        runtime,
        invoke_resolved_object_method_in_scope(runtime, method, arguments, 0, true),
    )
}

async fn execute_method_descriptor(
    runtime: Option<&RuntimeContext>,
    descriptor: CallableDescriptor<crate::call::BuiltinArguments>,
    statement: bool,
) -> Result<RootedValueSequence, RuntimeError> {
    if statement {
        crate::call::descriptor::execute_retained_callable_descriptor_for_statement(
            runtime, descriptor,
        )
        .await
    } else {
        crate::call::descriptor::execute_retained_callable_descriptor(runtime, descriptor).await
    }
}

/// Admit the already selected declaration under the existing instance-method
/// continuation and send it to the same bound body executor as ordinary calls.
pub(crate) fn invoke_retained_instance_method<'a>(
    runtime: &RuntimeContext,
    method: RetainedObjectMethod<'a>,
    requested_outputs: usize,
) -> crate::execution::RuntimeContinuationFuture<'a, RootedValueSequence> {
    crate::execution::rooted_continuation::admit_rooted_future_with(
        Some(runtime.clone()),
        "instance method",
        crate::execution::rooted_continuation::semantic_control_error,
        move |runtime| async move {
            let runtime = runtime.as_ref().ok_or_else(stale_selected_method)?;
            let arguments = crate::call::BuiltinArguments::from_borrowed(
                std::slice::from_ref(method.receiver),
                Some(runtime),
            )?;
            let selected = super::selected_receiver_facts(method.receiver)?;
            if selected.is_none_or(|facts| !Rc::ptr_eq(&facts, &method.facts)) {
                return Err(stale_selected_method());
            }
            let binding = method
                .facts
                .method_by_owner(&method.declaration.owner)
                .filter(|entry| Arc::ptr_eq(&entry.declaration, &method.declaration))
                .and_then(|entry| entry.binding.as_ref())
                .ok_or_else(stale_selected_method)?;
            super::context::scope(
                Some(runtime),
                invoke_retained_object_body(
                    Some(runtime),
                    &method.facts,
                    &method.declaration,
                    binding,
                    arguments,
                    requested_outputs,
                    false,
                ),
            )
            .await
        },
    )
}
fn retained_arguments(
    runtime: Option<&RuntimeContext>,
    arguments: Vec<Value>,
) -> Result<crate::call::BuiltinArguments, RuntimeError> {
    match runtime {
        Some(runtime) => crate::execution::RootedValues::in_context(arguments, runtime),
        None => crate::execution::RootedValues::new(arguments).map_err(|e| e.into_runtime_error()),
    }
    .map(Into::into)
}
fn initialize_arguments(
    runtime: Option<&RuntimeContext>,
    count: usize,
    mut initialize: impl FnMut(usize) -> Result<Value, RuntimeError>,
) -> Result<crate::call::BuiltinArguments, RuntimeError> {
    match runtime {
        Some(runtime) => {
            crate::execution::RootedValues::try_initialize_in_context(count, runtime, initialize)
        }
        None => {
            let mut values = runmat_value::exact_capacity_vec(count)
                .map_err(|e| crate::object::indexing::allocation_error(None, e.into()))?;
            for index in 0..count {
                values.push(initialize(index)?);
            }
            crate::execution::RootedValues::new(values).map_err(|e| e.into_runtime_error())
        }
    }
    .map(Into::into)
}
async fn invoke_resolved_object_method_in_scope(
    runtime: Option<&RuntimeContext>,
    method: &ResolvedObjectMethod,
    arguments: crate::call::BuiltinArguments,
    requested_outputs: usize,
    statement: bool,
) -> Result<RootedValueSequence, RuntimeError> {
    if !super::resolved_method_is_current(method) {
        return Err(semantic_error(
            "StaleObjectProtocolResolution",
            "object protocol binding changed after the operation was prepared",
        ));
    }
    match &method.target {
        #[cfg(feature = "portfolio-qualification")]
        ResolvedObjectMethodTarget::PortfolioQualification(selected) => {
            selected.invoke(runtime, arguments, requested_outputs).await
        }
        ResolvedObjectMethodTarget::Selected(facts, owner, binding) => {
            let method = facts
                .method_by_owner(owner)
                .filter(|method| method.binding.as_ref() == Some(binding))
                .ok_or_else(stale_selected_method)?;
            invoke_retained_object_body(
                runtime,
                facts,
                &method.declaration,
                binding,
                arguments,
                requested_outputs,
                statement,
            )
            .await
        }
        ResolvedObjectMethodTarget::RegisteredBound(binding) => {
            let descriptor = CallableDescriptor::bound(
                binding.clone(),
                Vec::new(),
                requested_outputs,
                CallableCallKind::Direct,
            )
            .with_retained_arguments(arguments)?;
            execute_method_descriptor(runtime, descriptor, statement).await
        }
        ResolvedObjectMethodTarget::SelectedHost(facts, builtin) => {
            let receiver = arguments.first().ok_or_else(|| {
                semantic_error(
                    "SelectedObjectReceiverInvalid",
                    "framework method requires its receiver",
                )
            })?;
            if !matches!(receiver, Value::HandleObject(handle) if crate::is_handle_valid(handle)) {
                return Err(semantic_error(
                    "SelectedObjectReceiverInvalid",
                    "framework method requires its original live handle",
                ));
            }
            let selected = super::resolution::selected_receiver_facts(receiver)?;
            if selected
                .as_ref()
                .is_none_or(|selected| !Rc::ptr_eq(facts, selected))
                || facts.method(&method.method).is_none_or(|member| {
                    member.owner.declaring_class != method.declaring_class
                        || member.host_builtin.as_ref() != Some(builtin)
                })
            {
                return Err(semantic_error(
                    "SelectedObjectReceiverInvalid",
                    "framework method differs from the selected receiver definition",
                ));
            }
            crate::class_registry::checked_receiver_facts(facts)?;
            let descriptor = CallableDescriptor::resolved(
                runmat_types::CallableIdentity::Builtin(builtin.clone()),
                Vec::new(),
                requested_outputs,
                runmat_types::CallableFallbackPolicy::None,
                CallableCallKind::Direct,
            )
            .with_retained_arguments(arguments)?;
            execute_method_descriptor(runtime, descriptor, statement).await
        }
        ResolvedObjectMethodTarget::Named(callable) => {
            let descriptor = CallableDescriptor::resolved(
                callable.clone(),
                Vec::new(),
                requested_outputs,
                method.fallback,
                CallableCallKind::Direct,
            )
            .with_retained_arguments(arguments)?;
            execute_method_descriptor(runtime, descriptor, statement).await
        }
    }
}

fn stale_selected_method() -> RuntimeError {
    semantic_error(
        "StaleObjectProtocolResolution",
        "the exact selected receiver and method body are no longer admitted",
    )
}

async fn invoke_retained_object_body(
    runtime: Option<&RuntimeContext>,
    facts: &Rc<runmat_value::SelectedObjectClassFacts>,
    declaration: &Arc<runmat_value::SelectedReceiverMethodDeclaration>,
    binding: &runmat_value::BoundFunctionBinding,
    arguments: crate::call::BuiltinArguments,
    requested_outputs: usize,
    statement: bool,
) -> Result<RootedValueSequence, RuntimeError> {
    let selected = runtime
        .cloned()
        .or_else(crate::context::legacy::active)
        .ok_or_else(|| {
            semantic_error(
                "SelectedObjectMethodContextMissing",
                "selected object method has no issuing runtime context",
            )
        })?
        .with_selected_object_class(Rc::clone(facts))
        .with_selected_method_body(Rc::clone(facts), Arc::clone(declaration));
    let descriptor = CallableDescriptor::bound(
        binding.clone(),
        Vec::new(),
        requested_outputs,
        CallableCallKind::Direct,
    )
    .with_retained_arguments(arguments)?;
    execute_method_descriptor(Some(&selected), descriptor, statement).await
}

/// Invoke an object-defined `end(obj, k, n)` selector exactly once. `k` and
/// `n` use MATLAB's one-based component convention.
pub fn invoke_object_end<'access>(
    receiver: Value,
    component_index: usize,
    component_count: usize,
    access: &'access super::ObjectAccessContext,
) -> impl Future<Output = Result<Option<RootedValue>, RuntimeError>> + use<'access> {
    let runtime = crate::context::legacy::active();
    async move {
        invoke_object_end_with_context(
            runtime.as_ref(),
            receiver,
            component_index,
            component_count,
            access,
        )
        .await
    }
}

pub fn invoke_object_end_in_context<'runtime, 'access>(
    runtime: &'runtime RuntimeContext,
    receiver: Value,
    component_index: usize,
    component_count: usize,
    access: &'access super::ObjectAccessContext,
) -> impl Future<Output = Result<Option<RootedValue>, RuntimeError>> + use<'runtime, 'access> {
    invoke_object_end_with_context(
        Some(runtime),
        receiver,
        component_index,
        component_count,
        access,
    )
}

fn invoke_object_end_with_context<'runtime, 'access>(
    runtime: Option<&'runtime RuntimeContext>,
    receiver: Value,
    component_index: usize,
    component_count: usize,
    access: &'access super::ObjectAccessContext,
) -> impl Future<Output = Result<Option<RootedValue>, RuntimeError>> + use<'runtime, 'access> {
    let work =
        invoke_object_end_in_scope(runtime, receiver, component_index, component_count, access);
    super::context::scope(runtime, work)
}

async fn invoke_object_end_in_scope(
    runtime: Option<&RuntimeContext>,
    receiver: Value,
    component_index: usize,
    component_count: usize,
    access: &super::ObjectAccessContext,
) -> Result<Option<RootedValue>, RuntimeError> {
    let resolution = super::resolve_object_protocol(&receiver, super::ObjectProtocol::End, access)?;
    let Some(method) = resolution else {
        return Ok(None);
    };
    invoke_prepared_object_end_with_context(
        runtime,
        &method,
        receiver,
        component_index,
        component_count,
    )
    .await
    .map(Some)
}

pub fn invoke_prepared_object_end<'method>(
    method: &'method ResolvedObjectMethod,
    receiver: Value,
    component_index: usize,
    component_count: usize,
) -> impl Future<Output = Result<RootedValue, RuntimeError>> + use<'method> {
    let runtime = crate::context::legacy::active();
    async move {
        super::context::scope(
            runtime.as_ref(),
            invoke_prepared_object_end_with_context(
                runtime.as_ref(),
                method,
                receiver,
                component_index,
                component_count,
            ),
        )
        .await
    }
}

pub(super) async fn invoke_prepared_object_end_with_context(
    runtime: Option<&RuntimeContext>,
    method: &ResolvedObjectMethod,
    receiver: Value,
    component_index: usize,
    component_count: usize,
) -> Result<RootedValue, RuntimeError> {
    let k = component_index.checked_add(1).ok_or_else(|| {
        semantic_error(
            "ObjectEndIndexOverflow",
            "object end component index overflowed",
        )
    })?;
    const MAX_EXACT_DOUBLE_INTEGER: u64 = 1u64 << 53;
    let k = u64::try_from(k).map_err(|_| {
        semantic_error(
            "ObjectEndIndexOverflow",
            "object end component index is too large",
        )
    })?;
    let component_count = u64::try_from(component_count).map_err(|_| {
        semantic_error(
            "ObjectEndIndexOverflow",
            "object end component count is too large",
        )
    })?;
    if k > MAX_EXACT_DOUBLE_INTEGER || component_count > MAX_EXACT_DOUBLE_INTEGER {
        return Err(semantic_error(
            "ObjectEndIndexOverflow",
            "object end component metadata exceeds exact double range",
        ));
    }
    let arguments = crate::call::BuiltinArguments::from_borrowed(
        &[
            receiver,
            Value::Num(k as f64),
            Value::Num(component_count as f64),
        ],
        runtime,
    )?;
    invoke_resolved_object_method_retained(runtime, method, arguments, 1)
        .await?
        .try_into_single()
}

pub(crate) fn retain_protocol_inputs(
    runtime: Option<&RuntimeContext>,
    base: &Value,
    path: &ObjectSubscriptPath,
) -> Result<crate::execution::RootedValueLease, RuntimeError> {
    let values = std::iter::once(base).chain(path.steps().iter().flat_map(|step| {
        let components: &[crate::object::indexing::ObjectIndexComponent] = match step.selector() {
            crate::object::indexing::ObjectIndexSelector::IndexValues { components } => components,
            _ => &[],
        };
        components.iter().filter_map(|component| match component {
            crate::object::indexing::ObjectIndexComponent::Value(value) => Some(value),
            crate::object::indexing::ObjectIndexComponent::Colon
            | crate::object::indexing::ObjectIndexComponent::End => None,
        })
    }));
    match runtime {
        Some(runtime) => {
            crate::execution::RootedValueLease::for_values_iterator_in_context(values, runtime)
        }
        None => crate::execution::RootedValueLease::for_values(values)
            .map_err(|e| e.into_runtime_error()),
    }
}

fn invocation_arguments(
    runtime: Option<&RuntimeContext>,
    method: &ResolvedObjectMethod,
    base: Value,
    path: ObjectSubscriptPath,
) -> Result<crate::call::BuiltinArguments, RuntimeError> {
    match method.convention {
        ObjectProtocolCallingConvention::StandardSubstruct => {
            if let Some(runtime) = runtime {
                let descriptor = path.to_standard_substruct_value_in_context(runtime)?;
                crate::call::BuiltinArguments::from_borrowed(
                    &[base, descriptor.value().clone()],
                    Some(runtime),
                )
            } else {
                let descriptor = path.to_standard_substruct_value()?;
                crate::call::BuiltinArguments::from_borrowed(&[base, descriptor], None)
            }
        }
        ObjectProtocolCallingConvention::DirectArguments => Err(semantic_error(
            "InvalidObjectProtocolInvocation",
            "this object protocol uses direct typed arguments, not a substruct descriptor",
        )),
    }
}
