use runmat_value::ExactArrayIntoIter;

use runmat_value::Value;

use super::{resolve_object_protocol, ObjectProtocol, ProtocolDispatch};
use crate::context::RuntimeContext;
use crate::execution::{RootedValue, RootedValueSequence};
use crate::object::indexing::{ObjectSubscript, ObjectSubscriptPath};
use crate::runtime_error::semantic_error;
use crate::sequence::ValueSequence;
use crate::RuntimeError;

mod callable;
mod builtin;
pub(crate) use builtin::{assign_builtin_subscript_path, read_builtin_subscript_path};
mod default_indexing;
mod dotted_invoke;
mod owned;
mod request;
mod selected_paren;
use default_indexing::{assign_default_steps, read_default_step, read_default_step_sequence};
pub use owned::{
    execute_owned_subsasgn, execute_owned_subsasgn_in_context, execute_owned_subsasgn_with_context,
    execute_owned_subsref, execute_owned_subsref_in_context, execute_owned_subsref_with_context,
};
pub use request::SubscriptReadRequest;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PathOutputUse {
    Sequence,
    AutomaticStatement,
}

/// Absence is issued only by the exact terminal no-output method. An empty
/// sequence returned by indexing or a value-producing call is not absence.
type PathOutput = Option<RootedValueSequence>;

fn require_path_sequence(output: PathOutput) -> Result<RootedValueSequence, RuntimeError> {
    output.ok_or_else(|| {
        semantic_error(
            "UnexpectedStatementOutput",
            "an implicit statement completion cannot satisfy an explicit subscript read",
        )
    })
}

/// The result of a statement call made with nargout = 0: no value, or the
/// callee's first output alone.
fn statement_call_output(sequence: RootedValueSequence) -> Result<PathOutput, RuntimeError> {
    sequence
        .into_optional_first()?
        .map(|value| {
            value.try_map_owned(
                |value| {
                    ValueSequence::single(value).map_err(crate::sequence::sequence_error_to_runtime)
                },
                |error| error.into_runtime_error(),
            )
        })
        .transpose()
}

fn automatic_path_result(output: PathOutput) -> Result<Option<RootedValue>, RuntimeError> {
    output.map(RootedValueSequence::try_into_single).transpose()
}

pub fn read_subscript_path<'a>(
    base: Value,
    path: ObjectSubscriptPath,
    caller_function_name: Option<&'a str>,
) -> crate::execution::RuntimeContinuationFuture<'a, RootedValue> {
    read_subscript_path_with_runtime(
        crate::context::legacy::active(),
        base,
        path,
        caller_function_name,
    )
}

pub fn read_subscript_path_in_context<'a>(
    runtime: &'a RuntimeContext,
    base: Value,
    path: ObjectSubscriptPath,
    caller_function_name: Option<&'a str>,
) -> crate::execution::RuntimeContinuationFuture<'a, RootedValue> {
    read_subscript_path_with_runtime(Some(runtime.clone()), base, path, caller_function_name)
}

/// Explicit original authority; None never selects a foreign ambient session.
pub(crate) fn read_subscript_path_with_runtime<'a>(
    runtime: Option<RuntimeContext>,
    base: Value,
    path: ObjectSubscriptPath,
    caller_function_name: Option<&'a str>,
) -> crate::execution::RuntimeContinuationFuture<'a, RootedValue> {
    let admission = runtime.clone();
    super::context::admit_future_with(admission.as_ref(), move || async move {
        let access = super::ObjectAccessContext::from_legacy_function_name(caller_function_name);
        let sequence = read_subscript_path_sequence(
            runtime,
            base,
            path,
            SubscriptReadRequest::require_single(access),
            caller_function_name,
        )
        .await?;
        resolve_single(sequence)
    })
}

pub fn read_subscript_path_with_access(
    base: Value,
    path: ObjectSubscriptPath,
    access: super::ObjectAccessContext,
) -> crate::execution::RuntimeContinuationFuture<'static, RootedValue> {
    read_single_with_access(crate::context::legacy::active(), base, path, access)
}
pub fn read_subscript_path_with_access_in_context<'a>(
    runtime: &'a RuntimeContext,
    base: Value,
    path: ObjectSubscriptPath,
    access: super::ObjectAccessContext,
) -> crate::execution::RuntimeContinuationFuture<'a, RootedValue> {
    read_single_with_access(Some(runtime.clone()), base, path, access)
}
fn read_single_with_access<'a>(
    runtime: Option<RuntimeContext>,
    base: Value,
    path: ObjectSubscriptPath,
    access: super::ObjectAccessContext,
) -> crate::execution::RuntimeContinuationFuture<'a, RootedValue> {
    let admission = runtime.clone();
    super::context::admit_future_with(admission.as_ref(), move || async move {
        resolve_single(
            read_subscript_path_sequence(
                runtime,
                base,
                path,
                SubscriptReadRequest::require_single(access),
                None,
            )
            .await?,
        )
    })
}

pub(super) fn read_single_with_borrowed_access<'a>(
    runtime: Option<&'a RuntimeContext>,
    base: Value,
    path: ObjectSubscriptPath,
    access: &'a super::ObjectAccessContext,
) -> crate::execution::RuntimeContinuationFuture<'a, RootedValue> {
    let owned_runtime = runtime.cloned();
    super::context::admit_future_with(runtime, move || async move {
        resolve_single(
            read_subscript_path_sequence(
                owned_runtime,
                base,
                path,
                SubscriptReadRequest::single(access),
                None,
            )
            .await?,
        )
    })
}

pub fn read_subscript_path_sequence_with_access(
    base: Value,
    path: ObjectSubscriptPath,
    request: SubscriptReadRequest,
) -> crate::execution::RuntimeContinuationFuture<'static, RootedValueSequence> {
    read_subscript_path_sequence(crate::context::legacy::active(), base, path, request, None)
}
pub fn read_subscript_path_sequence_with_access_in_context<'a>(
    runtime: &'a RuntimeContext,
    base: Value,
    path: ObjectSubscriptPath,
    request: SubscriptReadRequest,
) -> crate::execution::RuntimeContinuationFuture<'a, RootedValueSequence> {
    read_subscript_path_sequence(Some(runtime.clone()), base, path, request, None)
}

/// Read the selected path as a bare source statement. Only the exact terminal
/// declared method may complete without a value. Ordinary indexing and
/// declared methods returning a value keep the regular scalar selection rule.
pub fn read_subscript_path_for_statement_in_context<'a>(
    runtime: &'a RuntimeContext,
    base: Value,
    path: ObjectSubscriptPath,
    access: super::ObjectAccessContext,
) -> crate::execution::RuntimeContinuationFuture<'a, Option<RootedValue>> {
    let mut request = SubscriptReadRequest::require_single(access);
    request.indexing_context = runmat_types::ObjectIndexingContext::Statement;
    read_subscript_path_with_output_use(
        Some(runtime.clone()),
        base,
        path,
        request,
        None,
        PathOutputUse::AutomaticStatement,
        automatic_path_result,
    )
}

fn read_subscript_path_sequence<'a, A: std::borrow::Borrow<super::ObjectAccessContext> + 'a>(
    runtime: Option<RuntimeContext>,
    base: Value,
    path: ObjectSubscriptPath,
    request: SubscriptReadRequest<A>,
    caller_function_name: Option<&'a str>,
) -> crate::execution::RuntimeContinuationFuture<'a, RootedValueSequence> {
    read_subscript_path_with_output_use(
        runtime,
        base,
        path,
        request,
        caller_function_name,
        PathOutputUse::Sequence,
        require_path_sequence,
    )
}

fn read_subscript_path_with_output_use<'a, A, O>(
    runtime: Option<RuntimeContext>,
    base: Value,
    path: ObjectSubscriptPath,
    request: SubscriptReadRequest<A>,
    caller_function_name: Option<&'a str>,
    output_use: PathOutputUse,
    project: fn(PathOutput) -> Result<O, RuntimeError>,
) -> crate::execution::RuntimeContinuationFuture<'a, O>
where
    A: std::borrow::Borrow<super::ObjectAccessContext> + 'a,
    O: crate::execution::rooted_continuation::RootedCompletion + 'a,
{
    let admission = runtime.clone();
    super::context::admit_future_with(admission.as_ref(), move || async move {
        let runtime = runtime.as_ref();
        let _base_root = crate::execution::RootedValueLease::for_values(std::iter::once(&base))
            .map_err(|error| error.into_runtime_error())?;
        let output = match resolve_subsref_for_path(
            ProtocolDispatch::Resolve,
            &base,
            path.steps(),
            request.access(),
        )? {
            Some(method) => invoke_prepared_subsref(runtime, base, path, method, &request)
                .await
                .map(Some),
            None => {
                read_default_steps(
                    runtime,
                    base,
                    path.into_steps_in_context(runtime)?.into_iter(),
                    request,
                    caller_function_name,
                    ProtocolDispatch::Resolve,
                    output_use,
                )
                .await
            }
        }?;
        project(output)
    })
}

pub fn assign_subscript_path<'a>(
    base: Value,
    path: ObjectSubscriptPath,
    values: Vec<Value>,
    caller_function_name: Option<&'a str>,
) -> crate::execution::RuntimeContinuationFuture<'a, RootedValue> {
    assign_subscript_path_with_runtime(
        crate::context::legacy::active(),
        base,
        path,
        values,
        caller_function_name,
    )
}
pub fn assign_subscript_path_in_context<'a>(
    runtime: &'a RuntimeContext,
    base: Value,
    path: ObjectSubscriptPath,
    values: Vec<Value>,
    caller_function_name: Option<&'a str>,
) -> crate::execution::RuntimeContinuationFuture<'a, RootedValue> {
    assign_subscript_path_with_runtime(
        Some(runtime.clone()),
        base,
        path,
        values,
        caller_function_name,
    )
}
pub(crate) fn assign_subscript_path_with_runtime<'a>(
    runtime: Option<RuntimeContext>,
    base: Value,
    path: ObjectSubscriptPath,
    values: Vec<Value>,
    caller_function_name: Option<&'a str>,
) -> crate::execution::RuntimeContinuationFuture<'a, RootedValue> {
    let admission = runtime.clone();
    super::context::admit_future_with(admission.as_ref(), move || async move {
        let access = super::ObjectAccessContext::from_legacy_function_name(caller_function_name);
        assign_subscript_path_with_access(
            runtime.as_ref(),
            base,
            path,
            values,
            caller_function_name,
            &access,
        )
        .await
    })
}

fn assign_subscript_path_with_access<'a>(
    runtime: Option<&'a RuntimeContext>,
    base: Value,
    path: ObjectSubscriptPath,
    values: Vec<Value>,
    caller_function_name: Option<&'a str>,
    access: &'a super::ObjectAccessContext,
) -> crate::execution::RuntimeContinuationFuture<'a, RootedValue> {
    super::context::admit_future_with(runtime, move || async move {
        let _inputs_root = crate::execution::RootedValueLease::for_values(
            std::iter::once(&base).chain(values.iter()),
        )
        .map_err(|error| error.into_runtime_error())?;
        let delete = matches!(values.as_slice(),[Value::Tensor(t)] if t.shape()==[0,0] && t.numeric_dtype()==runmat_value::NumericDType::F64);
        let hook = super::resolve_index_hook(
            &base,
            path.steps(),
            super::IndexHook::Assign { delete },
            access,
        )?;
        let (resolution, values) = match hook {
            Some(method) => (
                Some(method),
                if delete
                    && path.steps()[0].kind() == crate::object::indexing::ObjectIndexKind::Paren
                {
                    Vec::new()
                } else {
                    values
                },
            ),
            None => (
                resolve_object_protocol(&base, ObjectProtocol::Subsasgn, access)?,
                values,
            ),
        };
        match resolution {
            Some(method) => match runtime {
                Some(runtime) => {
                    super::invoke_resolved_object_assignment_in_context(
                        runtime, &method, base, path, values,
                    )
                    .await
                }
                None => super::invoke_resolved_object_assignment(&method, base, path, values).await,
            },
            None => {
                assign_default_steps(
                    runtime,
                    base,
                    path.into_steps_in_context(runtime)?.into_iter(),
                    values,
                    caller_function_name,
                    access,
                )
                .await
            }
        }
    })
}

fn read_default_steps<'a, A: std::borrow::Borrow<super::ObjectAccessContext> + 'a>(
    runtime: Option<&'a RuntimeContext>,
    base: Value,
    mut steps: ExactArrayIntoIter<ObjectSubscript>,
    request: SubscriptReadRequest<A>,
    caller_function_name: Option<&'a str>,
    mut dispatch: ProtocolDispatch,
    output_use: PathOutputUse,
) -> crate::execution::RuntimeContinuationFuture<'a, PathOutput> {
    super::context::admit_future_with(runtime, move || async move {
        let mut base = RootedValue::new(base).map_err(|error| error.into_runtime_error())?;
        while steps.len() != 0 {
            if let Some(method) = resolve_subsref_for_path(
                std::mem::replace(&mut dispatch, ProtocolDispatch::Resolve),
                base.value(),
                steps.as_slice(),
                request.access(),
            )? {
                let remaining = ObjectSubscriptPath::from_remaining_in_context(runtime, steps)?;
                return invoke_prepared_subsref(
                    runtime,
                    base.value().clone(),
                    remaining,
                    method,
                    &request,
                )
                .await
                .map(Some);
            }
            if let Some(sequence) = dotted_invoke::try_execute(
                runtime,
                base.value().clone(),
                &mut steps,
                &request,
                caller_function_name,
                output_use,
            )
            .await?
            {
                if steps.len() == 0 {
                    return Ok(sequence);
                }
                base = resolve_single(require_path_sequence(sequence)?)?;
                continue;
            }
            // A prior brace/member read may have selected a callable value.
            // Its following parentheses are an invocation, not numeric
            // indexing of the handle. The selected receiver is never read or
            // invoked again after this boundary.
            if callable::is_callable_value(base.value())
                && steps.as_slice().first().is_some_and(|step| {
                    step.kind() == crate::object::indexing::ObjectIndexKind::Paren
                })
            {
                let step = steps.next().ok_or_else(|| {
                    semantic_error(
                        "InvalidObjectSubscriptPath",
                        "object subscript path is empty",
                    )
                })?;
                // A statement `h()` / `h();` calls with nargout = 0; the
                // callee's first output, when it assigned one, becomes ans.
                let statement_call =
                    steps.len() == 0 && output_use == PathOutputUse::AutomaticStatement;
                let requested_outputs = if statement_call {
                    0
                } else if steps.len() == 0 {
                    request.known_requested_outputs()?.ok_or_else(|| {
                        semantic_error(
                            "SequenceOutputContextUnavailable",
                            "callable invocation requires an explicit output count",
                        )
                    })?
                } else {
                    1
                };
                let input_callsite = step.input_callsite().cloned();
                let arguments = callable::paren_arguments(runtime, step)?;
                let sequence = base
                    .with_owned_async(|target| async move {
                        if statement_call {
                            callable::invoke_for_statement(
                                runtime,
                                target,
                                arguments.into(),
                                input_callsite,
                            )
                            .await
                        } else {
                            callable::invoke(
                                runtime,
                                target,
                                arguments.into(),
                                requested_outputs,
                                input_callsite,
                            )
                            .await
                        }
                    })
                    .await?;
                if statement_call {
                    return statement_call_output(sequence);
                }
                if steps.len() == 0 {
                    return Ok(Some(sequence));
                }
                base = resolve_single(sequence)?;
                continue;
            }
            if selected_paren::supports(base.value(), steps.as_slice().first()) {
                let step = steps.next().ok_or_else(|| {
                    semantic_error(
                        "InvalidObjectSubscriptPath",
                        "object subscript path is empty",
                    )
                })?;
                let value = base
                    .with_owned_async(|target| selected_paren::execute(runtime, target, step))
                    .await?;
                if steps.len() == 0 {
                    return value
                        .try_map_owned(
                            |value| {
                                ValueSequence::single(value)
                                    .map_err(crate::sequence::sequence_error_to_runtime)
                            },
                            |error| error.into_runtime_error(),
                        )
                        .map(Some);
                }
                base = value;
                continue;
            }
            let step = steps.next().ok_or_else(|| {
                semantic_error(
                    "InvalidObjectSubscriptPath",
                    "object subscript path is empty",
                )
            })?;
            if steps.len() == 0 {
                return read_default_step_sequence(
                    runtime,
                    base.value().clone(),
                    &step,
                    caller_function_name,
                    Some(request.access()),
                )
                .await
                .map(Some);
            }
            base = read_default_step(
                runtime,
                base.value().clone(),
                &step,
                caller_function_name,
                Some(request.access()),
            )
            .await?;
        }
        base.try_map_owned(
            |base| ValueSequence::single(base).map_err(crate::sequence::sequence_error_to_runtime),
            |error| error.into_runtime_error(),
        )
        .map(Some)
    })
}

fn resolve_subsref_for_path(
    dispatch: ProtocolDispatch,
    base: &Value,
    steps: &[ObjectSubscript],
    access: &super::ObjectAccessContext,
) -> Result<Option<super::ResolvedObjectMethod>, RuntimeError> {
    if matches!(dispatch, ProtocolDispatch::Resolve) {
        if let Some(method) =
            super::resolve_index_hook(base, steps, super::IndexHook::Reference, access)?
        {
            return Ok(Some(method));
        }
    }
    let selected = dispatch.resolve(base, ObjectProtocol::Subsref, access)?;
    Ok(selected.filter(|method| !dotted_invoke::precedes_builtin_subsref(base, steps, method)))
}

async fn invoke_prepared_subsref<A: std::borrow::Borrow<super::ObjectAccessContext>>(
    runtime: Option<&RuntimeContext>,
    base: Value,
    path: ObjectSubscriptPath,
    method: super::ResolvedObjectMethod,
    request: &SubscriptReadRequest<A>,
) -> Result<RootedValueSequence, RuntimeError> {
    if host_subsref_reads_member_list(&base, &path, &method, request)? {
        // A built-in class's subsref reads its own first level, as a property
        // read does. The following member levels read like any other value, so
        // `{plan.Tasks.Name}` lists the Name of every Task (MATLAB).
        let mut steps = path.into_steps_in_context(runtime)?.into_iter();
        let first = steps.next().ok_or_else(|| {
            semantic_error("RunMat:MemberRead", "an object subscript path is empty")
        })?;
        let first = ObjectSubscriptPath::single_in_context(runtime, first)?;
        let resolution = Some(method);
        let selected = match runtime {
            Some(runtime) => {
                super::invoke_resolved_object_protocol_in_context(
                    runtime,
                    &resolution,
                    base,
                    first,
                    1,
                )
                .await
            }
            None => super::invoke_resolved_object_protocol(&resolution, base, first, 1).await,
        }?
        .try_into_single()?;
        let suffix = SubscriptReadRequest {
            sequence_use: request.sequence_use,
            sequence_context: request.sequence_context,
            indexing_context: request.indexing_context,
            access: request.access(),
        };
        return read_default_steps(
            runtime,
            selected.value().clone(),
            steps,
            suffix,
            None,
            ProtocolDispatch::Resolve,
            PathOutputUse::Sequence,
        )
        .await
        .and_then(require_path_sequence);
    }
    let requested_outputs = match request.known_requested_outputs()? {
        Some(count) => count,
        None => match runtime {
            Some(runtime) => {
                crate::builtins::introspection::object_indexing::object_path_cardinality_in_context(
                    runtime,
                    &base,
                    &path,
                    request.indexing_context,
                    request.access(),
                )
                .await?
                .count
            }
            None => {
                crate::builtins::introspection::object_indexing::object_path_cardinality(
                    &base,
                    &path,
                    request.indexing_context,
                    request.access(),
                )
                .await?
                .count
            }
        },
    };
    let resolution = Some(method);
    match runtime {
        Some(runtime) => {
            super::invoke_resolved_object_protocol_in_context(
                runtime,
                &resolution,
                base,
                path,
                requested_outputs,
            )
            .await
        }
        None => {
            super::invoke_resolved_object_protocol(&resolution, base, path, requested_outputs).await
        }
    }
}

/// A built-in class subsref followed by a member level, read where more than
/// one value may be requested (cell and bracket elements, call arguments,
/// multiple destinations). A dotted method call (`obj.name(args)`) never
/// qualifies: its second level is an argument list, not a member.
fn host_subsref_reads_member_list<A: std::borrow::Borrow<super::ObjectAccessContext>>(
    base: &Value,
    path: &ObjectSubscriptPath,
    method: &super::ResolvedObjectMethod,
    request: &SubscriptReadRequest<A>,
) -> Result<bool, RuntimeError> {
    use crate::object::indexing::ObjectIndexKind;
    let Value::Object(object) = base else {
        return Ok(false);
    };
    let host_builtin = matches!(
        method.target,
        super::ResolvedObjectMethodTarget::Named(runmat_types::CallableIdentity::Builtin(_))
    ) && object.selected_class().is_none();
    let member_suffix = matches!(
        path.steps(),
        [_, second, ..] if second.kind() == ObjectIndexKind::Member
    );
    Ok(host_builtin && member_suffix && request.known_requested_outputs()? != Some(1))
}

fn resolve_single(sequence: RootedValueSequence) -> Result<RootedValue, RuntimeError> {
    sequence.try_into_single()
}
