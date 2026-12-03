//! Select methods before reserving their asynchronous execution state.
use super::{
    finalize_instance_method_result, selection, try_call_retained_builtin_sequence_async,
    try_call_retained_builtin_sequence_for_statement, undefined_builtin_error,
};
use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use crate::execution::rooted_continuation::RootedCompletion;
use crate::execution::{RootedValue, RootedValueSequence, RuntimeContinuationFuture};
use crate::RuntimeError;

/// A nonreceiver or absent method requires no continuation allocation and
/// cannot make ordinary builtin polling inherit method-execution frames.
#[inline(never)]
pub(super) fn select<'a>(
    method_name: &str,
    args: &'a BuiltinArguments,
    output_count: Option<usize>,
    context: Option<&RuntimeContext>,
) -> Result<Option<RuntimeContinuationFuture<'a, Option<RootedValueSequence>>>, RuntimeError> {
    select_with_output_use(
        method_name,
        args,
        OutputUse::Explicit(output_count),
        context,
        |result| Ok(result.flatten()),
    )
}

/// A miss declines instance dispatch. The successful outer result distinguishes
/// a declared no-output method from a required scalar method result.
pub(super) fn select_for_statement<'a>(
    method_name: &'a str,
    args: &'a BuiltinArguments,
    context: &'a RuntimeContext,
) -> Result<Option<RuntimeContinuationFuture<'a, Option<Option<RootedValue>>>>, RuntimeError> {
    select_with_output_use(
        method_name,
        args,
        OutputUse::AutomaticStatement,
        Some(context),
        move |result| {
            result
                .map(|values| {
                    values
                        .map(|values| {
                            super::compatibility_checked_builtin_sequence(
                                method_name,
                                args.view(),
                                values,
                            )?
                            .try_into_single()
                        })
                        .transpose()
                })
                .transpose()
        },
    )
}

#[derive(Clone, Copy)]
enum OutputUse {
    Explicit(Option<usize>),
    AutomaticStatement,
}

impl OutputUse {
    fn ordinary_count(self) -> Option<usize> {
        match self {
            Self::Explicit(count) => count,
            Self::AutomaticStatement => Some(1),
        }
    }
}

type MethodCompletion = Option<Option<RootedValueSequence>>;

fn select_with_output_use<'a, O: RootedCompletion + 'a>(
    method_name: &str,
    args: &'a BuiltinArguments,
    output_use: OutputUse,
    context: Option<&RuntimeContext>,
    project: impl FnOnce(MethodCompletion) -> Result<O, RuntimeError> + 'a,
) -> Result<Option<RuntimeContinuationFuture<'a, O>>, RuntimeError> {
    let selected = {
        let _entry = context.map(RuntimeContext::enter);
        selection::select_instance_method(method_name, args.view())?
    };
    let Some(selected) = selected else {
        return Ok(None);
    };
    Ok(Some(
        crate::execution::rooted_continuation::admit_rooted_future_with(
            context.cloned(),
            "instance method",
            crate::execution::rooted_continuation::semantic_control_error,
            move |context| async move {
                let result = invoke(selected, args, output_use, context.as_ref()).await?;
                project(result)
            },
        ),
    ))
}

async fn invoke(
    selected: selection::SelectedInstanceMethod,
    args: &BuiltinArguments,
    output_use: OutputUse,
    context: Option<&RuntimeContext>,
) -> Result<MethodCompletion, RuntimeError> {
    let receiver = args
        .get(selected.receiver_index)
        .expect("instance method has a receiver");
    let output_count = output_use.ordinary_count();
    let automatic = matches!(output_use, OutputUse::AutomaticStatement);
    // A statement `m(obj)` / `m(obj);` calls an authored method with
    // nargout = 0, as MATLAB does; its first output, when the body assigned
    // it, is the statement result. A method that returns nothing has none.
    let statement_result = |result: RootedValueSequence| -> MethodCompletion {
        Some((!result.value().is_empty()).then_some(result))
    };
    for route in selected.routes {
        match route {
            selection::InstanceMethodRoute::Selected(method) => {
                // A selected destructor invalidates its handle receiver
                // after it completes, as every other method route does.
                if automatic {
                    let _presentation = crate::output_context::push_output_count(0)?;
                    let result =
                        crate::object::protocol::invoke_resolved_object_method_for_statement(
                            context,
                            &method,
                            args.fork(),
                        )
                        .await;
                    return finalize_instance_method_result(
                        context,
                        &selected.method,
                        receiver,
                        result,
                    )
                    .map(statement_result);
                }
                let result = crate::object::protocol::invoke_resolved_object_method_retained(
                    context,
                    &method,
                    args.fork(),
                    output_count.unwrap_or(1),
                )
                .await;
                return finalize_instance_method_result(
                    context,
                    &selected.method,
                    receiver,
                    result,
                )
                .map(|result| Some(Some(result)));
            }
            selection::InstanceMethodRoute::Bound(binding) => {
                let requested = if automatic {
                    0
                } else {
                    output_count.unwrap_or(1)
                };
                let invoked = match context {
                    Some(runtime) => {
                        crate::user_functions::try_call_rooted_bound_function_with_environment_in_context(
                            runtime, binding, args.fork().into_supplied_function_arguments(context)?, requested, None,
                        )
                        .await
                    }
                    None => {
                        crate::user_functions::try_call_rooted_bound_function(binding, args.fork().into_supplied_function_arguments(context)?, requested)
                            .await
                    }
                };
                let result = invoked.ok_or_else(|| {
                    crate::runtime_error::semantic_error(
                        "UnavailableBoundFunction",
                        "registered instance method has no bound executor",
                    )
                })?;
                return finalize_instance_method_result(
                    context,
                    &selected.method,
                    receiver,
                    result,
                )
                .map(|result| {
                    if automatic {
                        statement_result(result)
                    } else {
                        Some(Some(result))
                    }
                });
            }
            selection::InstanceMethodRoute::SemanticName(name) => {
                if let std::ops::ControlFlow::Break(result) =
                    crate::user_functions::try_call_rooted_semantic_name_in_context(
                        context,
                        &name,
                        args.fork().into_supplied_function_arguments(context)?,
                        if automatic {
                            0
                        } else {
                            output_count.unwrap_or(1)
                        },
                    )
                    .await
                {
                    return finalize_instance_method_result(
                        context,
                        &selected.method,
                        receiver,
                        result,
                    )
                    .map(|result| {
                        if automatic {
                            statement_result(result)
                        } else {
                            Some(Some(result))
                        }
                    });
                }
            }
            selection::InstanceMethodRoute::BuiltinName(name) => {
                let suppress =
                    automatic && is_exact_void_method(receiver, &selected.method, &name)?;
                let result = if automatic && !suppress {
                    // A statement call (`start(t);`, `start(t)`) runs the
                    // selected builtin at nargout = 0, as the static builtin
                    // statement route does; only an output the builtin
                    // produces there becomes the statement result.
                    try_call_retained_builtin_sequence_for_statement(&name, args.fork(), context)
                        .await
                } else {
                    try_call_retained_builtin_sequence_async(
                        &name,
                        args.fork(),
                        if suppress { Some(0) } else { output_count },
                        context.cloned(),
                        None,
                    )
                    .await
                }
                .and_then(|result| result.ok_or_else(|| undefined_builtin_error(&name)));
                return finalize_instance_method_result(
                    context,
                    &selected.method,
                    receiver,
                    result,
                )
                .map(|result| {
                    let no_statement_result = suppress || (automatic && result.value().is_empty());
                    Some((!no_statement_result).then_some(result))
                });
            }
        }
    }
    Ok(None)
}

fn is_exact_void_method(
    receiver: &runmat_value::Value,
    member: &runmat_types::MethodName,
    selected_builtin: &str,
) -> Result<bool, RuntimeError> {
    // Reuse the selected method's exact registered declaration. The builtin
    // route sits after semantic/bound method attempts; a private/lexical body
    // with the same spelling gets its ordinary scalar request.
    if !runmat_builtins::builtin_declares_zero_outputs(selected_builtin) {
        return Ok(false);
    }
    let access = crate::object::protocol::ObjectAccessContext {
        caller_class: super::current_class_access_context().as_deref().cloned(),
        ..Default::default()
    };
    let Some(method) =
        crate::object::protocol::resolve_declared_object_method(receiver, member, &access)?
    else {
        return Ok(false);
    };
    use crate::object::protocol::ResolvedObjectMethodTarget;
    if !matches!(
        &method.target,
        ResolvedObjectMethodTarget::Named(runmat_types::CallableIdentity::Builtin(id))
        | ResolvedObjectMethodTarget::SelectedHost(_, id)
            if id.0 == selected_builtin
    ) {
        return Ok(false);
    }
    Ok(crate::object::protocol::automatic_method_output_count(&method)? == 0)
}
