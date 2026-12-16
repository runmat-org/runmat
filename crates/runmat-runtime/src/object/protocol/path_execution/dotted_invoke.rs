use runmat_value::{ExactArrayIntoIter, ExactArrayStorage, Value};

use super::{resolve_single, PathOutput, PathOutputUse, SubscriptReadRequest};
use crate::execution::RootedValueSequence;
use crate::object::indexing::{
    ObjectIndexComponent, ObjectIndexKind, ObjectIndexSelector, ObjectSubscript,
    ObjectSubscriptOrigin,
};
use crate::runtime_error::semantic_error;
use crate::RuntimeError;
use futures::{future::Either, FutureExt};

enum SelectedCall {
    Declared {
        method: super::super::ResolvedObjectMethod,
        arguments: crate::call::BuiltinArguments,
    },
    Fallback {
        base: Value,
        member: runmat_value::Utf8Text,
        arguments: crate::call::BuiltinArguments,
        semantic: Option<std::sync::Arc<runmat_types::CallableIdentity>>,
    },
    Stored(StoredMemberSelection),
}

struct StoredMemberSelection {
    base: Value,
    member: runmat_value::Utf8Text,
    components: ExactArrayStorage<ObjectIndexComponent>,
    input_callsite: Option<crate::callsite::CallsiteInfo>,
}

pub(super) fn try_execute<'a, A: std::borrow::Borrow<super::super::ObjectAccessContext> + 'a>(
    runtime: Option<&'a crate::context::RuntimeContext>,
    base: Value,
    steps: &'a mut ExactArrayIntoIter<ObjectSubscript>,
    request: &'a SubscriptReadRequest<A>,
    caller_function_name: Option<&'a str>,
    output_use: PathOutputUse,
) -> impl std::future::Future<Output = Result<Option<PathOutput>, RuntimeError>> + 'a {
    // A miss only observes the borrowed selectors: do not allocate a dotted
    // invocation owner for ordinary indexing. Selection retains the same
    // mutable borrow, so no caller can change this prefix before polling.
    if !is_prefix(steps.as_slice()) {
        return futures::future::Either::Left(std::future::ready(Ok(None)));
    }
    // Own the selected dotted operation with canonical path admission.
    // Its factory is quoted before construction, keeping
    // this large child out of the enclosing default-path poll frame. Step
    // consumption, resolution, arguments, and effects remain poll-deferred.
    futures::future::Either::Right(super::super::context::admit_future_with(
        runtime,
        move || {
            crate::execution::after_result(
                async move {
                    let member_step = steps.next().ok_or_else(|| {
                        semantic_error(
                            "InvalidObjectSubscriptPath",
                            "dotted invocation has no member",
                        )
                    })?;
                    let (ObjectIndexSelector::Member(member), semantic_fallback) =
                        member_step.into_parts()
                    else {
                        unreachable!("validated dotted invocation has a member selector")
                    };
                    let paren_step = steps.next().ok_or_else(|| {
                        semantic_error(
                            "InvalidObjectSubscriptPath",
                            "dotted invocation has no arguments",
                        )
                    })?;
                    let input_callsite = paren_step.input_callsite().cloned();
                    let authored_arguments = paren_step.dotted_authored_arguments().cloned();
                    let (ObjectIndexSelector::IndexValues { components }, _) =
                        paren_step.into_parts()
                    else {
                        unreachable!("validated dotted invocation has index-value arguments")
                    };
                    let requested_outputs = if steps.len() == 0 {
                        request.known_requested_outputs()?.ok_or_else(|| {
                            semantic_error(
                                "SequenceOutputContextUnavailable",
                                "dotted invocation requires an explicit output count",
                            )
                        })?
                    } else {
                        1
                    };
                    let selected = if let Some((method, is_static)) =
                        crate::object::protocol::resolve_dotted_method(
                            &base,
                            &runmat_types::MethodName::from(member.as_str()),
                            request.access(),
                        )? {
                        let arguments: crate::call::BuiltinArguments =
                            call_arguments(runtime, components)?.into();
                        let arguments = if is_static {
                            arguments
                        } else {
                            arguments.try_insert(
                                0,
                                crate::execution::RootedValue::in_optional_context(base, runtime)?,
                                runtime,
                            )?
                        };
                        let arguments = match authored_arguments
                            .as_ref()
                            .filter(|_| consumes_authored_arguments(&method))
                        {
                            Some(layout) => arguments
                                .into_function_arguments()
                                .with_authored_arguments(
                                    layout.expanded()?,
                                    usize::from(!is_static),
                                    runtime,
                                )?
                                .into(),
                            None => arguments,
                        };
                        SelectedCall::Declared { method, arguments }
                    } else if matches!(&base, Value::Foreign(reference)
                        if crate::foreign::dotted_member_role(reference, member.as_str())
                            == crate::foreign::ForeignDottedMemberRole::ReservedMethod)
                    {
                        // Only an exact adapter-owned reserved method skips
                        // property lookup. Unknown foreign members and stored
                        // fields retain their existing read/index semantics.
                        let arguments = call_arguments(runtime, components)?;
                        SelectedCall::Fallback {
                            base,
                            member,
                            arguments: arguments.into(),
                            semantic: None,
                        }
                    } else if crate::object::resolve::has_stored_member(
                        &base,
                        &member.as_str().into(),
                    )? == crate::object::resolve::MemberPresence::Absent
                        && (matches!(
                            &base,
                            Value::Object(_)
                                | Value::ObjectArray(_)
                                | Value::HandleObject(_)
                                | Value::ClassRef(_)
                        ) || semantic_fallback.is_some())
                    {
                        if crate::object::protocol::selected_receiver_has_authority(&base)? {
                            return Err(semantic_error(
                                "noSuchMethodOrField",
                                "selected class has no admitted method for this member",
                            ));
                        }
                        // This is a structural decision, not an exception-driven retry: a
                        // missing member may use the established method-style callable route.
                        let arguments = call_arguments(runtime, components)?;
                        SelectedCall::Fallback {
                            base,
                            member,
                            arguments: arguments.into(),
                            semantic: semantic_fallback,
                        }
                    } else {
                        SelectedCall::Stored(StoredMemberSelection {
                            base,
                            member,
                            components,
                            input_callsite,
                        })
                    };
                    let automatic =
                        steps.len() == 0 && output_use == PathOutputUse::AutomaticStatement;
                    Ok((selected, requested_outputs, automatic))
                },
                move |(selected, requested_outputs, automatic)| match selected {
                    SelectedCall::Declared { method, arguments } => Either::Left(async move {
                        // A statement `obj.m()` / `obj.m();` calls the method
                        // with nargout = 0; its first output, when assigned,
                        // becomes ans.
                        // The method body sees the caller's output count, as a
                        // function-form call of the same method does.
                        if automatic {
                            let _presentation = crate::output_context::push_output_count(0)?;
                            let values =
                                crate::object::protocol::invoke_resolved_object_method_for_statement(
                                    runtime, &method, arguments,
                                )
                                .await?;
                            super::statement_call_output(values).map(Some)
                        } else {
                            let _presentation =
                                crate::output_context::push_output_count(requested_outputs)?;
                            crate::object::protocol::invoke_resolved_object_method_retained(
                                runtime,
                                &method,
                                arguments,
                                requested_outputs,
                            )
                            .await
                            .map(|values| Some(Some(values)))
                        }
                    }),
                    SelectedCall::Fallback {
                        base,
                        member,
                        arguments,
                        semantic,
                    } => Either::Right(Either::Left(async move {
                        let _presentation =
                            crate::output_context::push_output_count(requested_outputs)?;
                        crate::object::dispatch::call_method_or_member_index_retained_with_context(
                            runtime,
                            base,
                            member,
                            arguments,
                            requested_outputs,
                            caller_function_name,
                            semantic,
                        )
                        .await
                        .map(|values| Some(Some(values)))
                    })),
                    SelectedCall::Stored(selected) => Either::Right(Either::Right(
                        stored(
                            runtime,
                            selected,
                            request,
                            requested_outputs,
                            automatic,
                            caller_function_name,
                        )
                        .map(|result| result.map(Some)),
                    )),
                },
            )
        },
    ))
}

fn consumes_authored_arguments(method: &super::super::ResolvedObjectMethod) -> bool {
    use super::super::ResolvedObjectMethodTarget;
    use runmat_types::{standard, CallableFallbackPolicy, CallableIdentity};
    method.declaring_class.is(standard::BUILD_PLAN)
        && method.fallback == CallableFallbackPolicy::None
        && matches!(&method.target, ResolvedObjectMethodTarget::Named(CallableIdentity::Builtin(id))
            if id.0 == "matlab.buildtool.Plan.run")
}

async fn stored<A: std::borrow::Borrow<super::super::ObjectAccessContext>>(
    runtime: Option<&crate::context::RuntimeContext>,
    selected: StoredMemberSelection,
    request: &SubscriptReadRequest<A>,
    requested_outputs: usize,
    automatic: bool,
    caller_function_name: Option<&str>,
) -> Result<Option<RootedValueSequence>, RuntimeError> {
    let StoredMemberSelection {
        base,
        member,
        components,
        input_callsite,
    } = selected;
    let member_sequence =
        crate::object::resolve::read_default_member_sequence_text_with_optional_access(
            runtime,
            base,
            member,
            false,
            caller_function_name,
            Some(request.access()),
        )
        .await?;
    let member_value = resolve_single(member_sequence)?;
    let result = if super::callable::is_callable_value(&member_value) {
        let arguments = call_arguments(runtime, components)?;
        // A statement `s.f()` with a stored callable calls it with nargout 0.
        if automatic {
            let values = super::callable::invoke_for_statement(
                runtime,
                member_value.value().clone(),
                arguments.into(),
                input_callsite,
            )
            .await?;
            return super::statement_call_output(values);
        }
        super::callable::invoke(
            runtime,
            member_value.value().clone(),
            arguments.into(),
            requested_outputs,
            input_callsite,
        )
        .await?
    } else {
        let step = ObjectSubscript::parentheses(ObjectIndexSelector::IndexValues { components })
            .with_input_callsite(input_callsite);
        let path = crate::object::indexing::ObjectSubscriptPath::single_in_context(runtime, step)?;
        let child_request = SubscriptReadRequest {
            sequence_use: if requested_outputs == 0 {
                runmat_types::SequenceUse::Discard
            } else {
                runmat_types::SequenceUse::SelectPrefix {
                    count: requested_outputs,
                }
            },
            sequence_context: crate::sequence::SequenceResolutionContext::default(),
            indexing_context: request.indexing_context,
            access: request.access(),
        };
        super::read_subscript_path_sequence(
            runtime.cloned(),
            member_value.value().clone(),
            path,
            child_request,
            caller_function_name,
        )
        .await?
    };
    Ok(Some(result))
}

/// Route known builtin methods before an indexing-only builtin serializes
/// away the dotted-call origin. A stored member read, ordinary `subsref`
/// path, or authored indexing override keeps its original indexing protocol.
pub(super) fn precedes_builtin_subsref(
    base: &Value,
    steps: &[ObjectSubscript],
    subsref: &super::super::ResolvedObjectMethod,
) -> bool {
    use super::super::ResolvedObjectMethodTarget;
    use runmat_types::{standard, CallableFallbackPolicy, CallableIdentity};
    // A File/Glob array (one element per path) calls fc.paths() and
    // fc.replace(old, new) with the whole array, as a scalar collection does.
    if let (
        Value::ObjectArray(array),
        ResolvedObjectMethodTarget::Named(CallableIdentity::Builtin(index_builtin)),
        [member, arguments, ..],
    ) = (base, &subsref.target, steps)
    {
        return index_builtin.0 == "matlab.buildtool.io.FileCollection.subsref"
            && array.builtin_family_for_projection()
                == Some(runmat_value::BuiltinObjectArrayFamily::BuildFileCollection)
            && subsref.fallback == CallableFallbackPolicy::None
            && subsref.declaring_class.is(standard::BUILD_FILE_COLLECTION)
            && member.origin() == ObjectSubscriptOrigin::DottedInvokeMember
            && arguments.origin() == ObjectSubscriptOrigin::DottedInvokeArguments
            && is_prefix(steps)
            && matches!(member.selector(), ObjectIndexSelector::Member(name)
                if matches!(name.as_str(), "paths" | "replace"));
    }
    let (
        Value::Object(object),
        ResolvedObjectMethodTarget::Named(CallableIdentity::Builtin(index_builtin)),
        [member, arguments, ..],
    ) = (base, &subsref.target, steps)
    else {
        return false;
    };
    if object.selected_class().is_some()
        || subsref.fallback != CallableFallbackPolicy::None
        || member.origin() != ObjectSubscriptOrigin::DottedInvokeMember
        || arguments.origin() != ObjectSubscriptOrigin::DottedInvokeArguments
        || !is_prefix(steps)
    {
        return false;
    }
    let ObjectIndexSelector::Member(name) = member.selector() else {
        return false;
    };
    match (index_builtin.0.as_str(), name.as_str()) {
        ("duration.subsref", "uminus" | "uplus") => {
            object.is_class(standard::DURATION)
                && !object.has_native_payload()
                && subsref.declaring_class.is(standard::DURATION)
        }
        ("calendarDuration.subsref", "uminus" | "uplus") => {
            // calendarDuration's indexing builtin reads no members, so
            // `c.uminus()` and `c.uplus()` are its declared unary methods.
            object.is_class(standard::CALENDAR_DURATION)
                && !object.has_native_payload()
                && subsref.declaring_class.is(standard::CALENDAR_DURATION)
        }
        ("matlab.buildtool.Plan.subsref", "run") => {
            // The stored Task indexing protocol cannot represent a method
            // invocation. Loaded Plans do carry a native source lease; the
            // normal declared method and program service validate that lease.
            object.is_class(standard::BUILD_PLAN)
                && subsref.declaring_class.is(standard::BUILD_PLAN)
                && object.property("run").is_none()
        }
        ("matlab.buildtool.io.FileCollection.subsref", "paths" | "replace") => {
            // fc.paths() and fc.replace(old, new) are declared method calls;
            // the collection's patterns are private and never index targets.
            (object.is_class(standard::BUILD_FILE_COLLECTION)
                || object.is_class(standard::BUILD_FILE)
                || object.is_class(standard::BUILD_GLOB))
                && subsref.declaring_class.is(standard::BUILD_FILE_COLLECTION)
        }
        ("optim.problemdef.OptimizationProblem.subsref", "solve") => {
            // The native property protocol reads Objective, Constraints and
            // the other stored members; prob.solve(...) is the solve method.
            object.is_class(standard::OPTIMIZATION_PROBLEM)
                && subsref.declaring_class.is(standard::OPTIMIZATION_PROBLEM)
                && object.property("solve").is_none()
        }
        _ => false,
    }
}

fn is_prefix(steps: &[ObjectSubscript]) -> bool {
    let (Some(member_step), Some(paren_step)) = (steps.first(), steps.get(1)) else {
        return false;
    };
    let (ObjectIndexSelector::Member(_), ObjectIndexSelector::IndexValues { .. }) =
        (member_step.selector(), paren_step.selector())
    else {
        return false;
    };
    member_step.kind() == ObjectIndexKind::Member
        && paren_step.kind() == ObjectIndexKind::Paren
        && matches!(
            (member_step.origin(), paren_step.origin()),
            (
                ObjectSubscriptOrigin::DottedInvokeMember,
                ObjectSubscriptOrigin::DottedInvokeArguments
            ) | (
                ObjectSubscriptOrigin::Ordinary,
                ObjectSubscriptOrigin::Ordinary
            )
        )
}

// The syntax is ambiguous until member resolution: `obj.data(:)` indexes a
// stored array, whereas a resolved method/function requires value arguments.
fn call_arguments(
    runtime: Option<&crate::context::RuntimeContext>,
    components: ExactArrayStorage<ObjectIndexComponent>,
) -> Result<crate::execution::RootedValues, RuntimeError> {
    if components.iter().any(|component| {
        matches!(
            component,
            ObjectIndexComponent::Colon | ObjectIndexComponent::End
        )
    }) {
        return Err(semantic_error(
            "InvalidDottedInvokeArgument",
            "colon is not a standalone dotted-invocation argument",
        ));
    }
    super::callable::component_arguments(runtime, components)
}
