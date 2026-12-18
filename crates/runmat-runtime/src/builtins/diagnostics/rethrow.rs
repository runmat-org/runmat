use runmat_builtins::{
    MEXCEPTION_ADD_CAUSE_DESCRIPTOR, MEXCEPTION_ADD_CAUSE_INPUT_ERROR,
    MEXCEPTION_ADD_CAUSE_OUTPUT_ERROR, MEXCEPTION_THROW_DESCRIPTOR, MEXCEPTION_THROW_INPUT_ERROR,
    MEXCEPTION_THROW_OUTPUT_ERROR, RETHROW_ACTIVE_CATCH_EXTENSION, RETHROW_ERROR_INVALID_ARITY,
    RETHROW_ERROR_NO_ACTIVE_CATCH, RETHROW_TEXT_EXTENSION,
};
use runmat_value::Value;

#[runmat_macros::runtime_builtin(
    name = "MException.throw",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::diagnostics::rethrow"
)]
pub async fn throw_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    raise(runtime, args, false)
}

#[runmat_macros::runtime_builtin(
    name = "MException.throwAsCaller",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::diagnostics::rethrow"
)]
pub async fn throw_as_caller_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    raise(runtime, args, true)
}

fn raise(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
    caller: bool,
) -> crate::BuiltinResult<Value> {
    let name = if caller { "throwAsCaller" } else { "throw" };
    crate::output_count::validate_bounded_outputs_in(
        &MEXCEPTION_THROW_DESCRIPTOR,
        &MEXCEPTION_THROW_OUTPUT_ERROR,
        name,
        runtime.as_ref(),
    )?;
    let (1, Some(Value::MException(exception))) = (args.len(), args.into_iter().next()) else {
        return Err(
            crate::build_runtime_error(MEXCEPTION_THROW_INPUT_ERROR.message)
                .with_builtin(name)
                .with_identifier(MEXCEPTION_THROW_INPUT_ERROR.identifier.expect("identifier"))
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .build(),
        );
    };
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        name,
        "there is no finite owner for the new error and its stack",
    )?;
    let error = crate::runtime_error::throw_exception(exception);
    Err(if caller {
        error.omit_throw_frame()
    } else {
        error
    })
}

#[runmat_macros::runtime_builtin(
    name = "MException.getReport",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::diagnostics::rethrow"
)]
pub async fn get_report_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let invalid = || {
        crate::build_runtime_error("Expected an exception, optional basic or extended style and optional Hyperlinks setting").with_builtin("getReport").build()
    };
    let Some(Value::MException(exception)) = args.first() else {
        return Err(invalid());
    };
    if args.len() > 4 || crate::output_count::current_output_count().unwrap_or(1) > 1 {
        return Err(invalid());
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "getReport",
        "formatting the report requires unbounded text storage",
    )?;
    let options = args
        .iter()
        .skip(1)
        .map(|arg| {
            super::warning::value_to_string("getReport", arg).map(|s| s.to_ascii_lowercase())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (basic, rest) = match options.first().map(String::as_str) {
        Some("basic") => (true, &options[1..]),
        Some("extended") => (false, &options[1..]),
        _ => (false, options.as_slice()),
    };
    if !rest.is_empty()
        && !matches!(rest,[key,value] if key=="hyperlinks" && matches!(value.as_str(),"on"|"off"|"default"))
    {
        return Err(invalid());
    }
    let mut report = String::new();
    let mut pending = vec![exception];
    while let Some(e) = pending.pop() {
        if !report.is_empty() {
            report.push_str("\nCaused by:\n");
        }
        report.push_str(e.message.as_str());
        if basic {
            break;
        }
        for (index, frame) in e.stack.iter().enumerate() {
            report.push_str("\nError in ");
            report.push_str(frame.as_str());
            if let Some((line, _)) = e
                .original()
                .and_then(|original| original.as_ref().context.call_frames.get(index))
                .and_then(|f| f.diagnostic_source.as_ref()?.line_column(f.span))
            {
                report.push_str(&format!(" (line {line})"));
            }
        }
        pending.extend(e.causes.as_slice().iter().rev());
    }
    Ok(Value::CharArray(runmat_value::CharArray::new_row(&report)))
}

#[runmat_macros::runtime_builtin(
    name = "MException.addCause",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::diagnostics::rethrow"
)]
pub async fn add_cause_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs_in(
        &MEXCEPTION_ADD_CAUSE_DESCRIPTOR,
        &MEXCEPTION_ADD_CAUSE_OUTPUT_ERROR,
        "addCause",
        runtime.as_ref(),
    )?;
    let (2, Some(Value::MException(base)), Some(Value::MException(cause))) =
        (args.len(), args.get(0), args.get(1))
    else {
        return Err(
            crate::build_runtime_error(MEXCEPTION_ADD_CAUSE_INPUT_ERROR.message)
                .with_identifier(
                    MEXCEPTION_ADD_CAUSE_INPUT_ERROR
                        .identifier
                        .expect("identifier"),
                )
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .build(),
        );
    };
    crate::runtime_error::add_exception_cause_in_context(runtime.as_ref(), base, cause)
        .map(Value::MException)
}

// A distinct method target prevents overload resolution from repeatedly
// dispatching the free function back to the same receiver.
#[runmat_macros::runtime_builtin(
    name = "MException.rethrow",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::diagnostics::rethrow"
)]
pub async fn rethrow_method(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    rethrow_builtin_registered(runtime, args).await
}

#[runmat_macros::runtime_builtin(
    name = "rethrow",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::diagnostics::rethrow"
)]
pub async fn rethrow_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    match args.len() {
        0 => {
            crate::compatibility::ensure_builtin_extension_enabled(
                &RETHROW_ACTIVE_CATCH_EXTENSION,
                "rethrow",
            )?;
            let exception = runtime
                .as_ref()
                .and_then(|runtime| runtime.active_catch_exception())
                .ok_or_else(|| {
                    crate::build_runtime_error(RETHROW_ERROR_NO_ACTIVE_CATCH.message)
                        .with_identifier(
                            RETHROW_ERROR_NO_ACTIVE_CATCH
                                .identifier
                                .expect("identifier"),
                        )
                        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                        .build()
                })?;
            Err(crate::runtime_error::error_from_exception(exception))
        }
        1 => match args.into_iter().next().expect("one rethrow argument") {
            e @ Value::MException(_) => crate::rethrow_builtin(e).await,
            e @ Value::String(_) => {
                crate::compatibility::ensure_builtin_extension_enabled(
                    &RETHROW_TEXT_EXTENSION,
                    "rethrow",
                )?;
                crate::rethrow_builtin(e).await
            }
            other => Err(crate::build_runtime_error(format!(
                "RunMat:error: {__vt_other}",
                __vt_other = crate::value_text!(other)
            ))
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build()),
        },
        _ => Err(
            crate::build_runtime_error(RETHROW_ERROR_INVALID_ARITY.message)
                .with_identifier(RETHROW_ERROR_INVALID_ARITY.identifier.expect("identifier"))
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .build(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::RuntimeExecutionService;
    use futures::executor::block_on;
    use runmat_value::MException;
    use std::rc::Rc;

    async fn rethrow_builtin_registered(
        runtime: Option<crate::context::RuntimeContext>,
        values: Vec<Value>,
    ) -> crate::BuiltinResult<Value> {
        let values = match runtime.as_ref() {
            Some(runtime) => crate::execution::RootedValues::in_context(values, runtime)?,
            None => crate::execution::RootedValues::new(values)
                .map_err(|error| error.into_runtime_error())?,
        };
        super::rethrow_builtin_registered(runtime, values.into()).await
    }

    fn runtime() -> crate::context::RuntimeContext {
        crate::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
    }

    #[test]
    fn shorthand_uses_active_catch_and_rejects_stale_context() {
        let runtime = runtime();
        runtime.set_runmat_extensions_enabled(true);
        block_on(runtime.scope(async {
            let original = MException::new("RunMat:original".into(), "original".into());
            let first = MException::new("RunMat:childOne".into(), "first".into());
            let second = MException::new("RunMat:childTwo".into(), "second".into());
            let append = |base: &MException, cause: &MException| {
                crate::runtime_error::add_exception_cause_in_context(Some(&runtime), base, cause)
                    .expect("stage the selected value append")
            };
            let selected =
                crate::object::dispatch::call_method_or_member_index_with_outputs_in_context(
                    &runtime,
                    Value::MException(first.clone()),
                    runmat_types::CallableIdentity::Method(runmat_types::MethodId(
                        "addCause".into(),
                    )),
                    vec![Value::MException(second.clone())],
                    1,
                    None,
                    runmat_types::CallableFallbackPolicy::None,
                )
                .await
                .expect("select an actual exception method through direct dispatch");
            let [Value::MException(nested)] = selected.as_slice() else {
                panic!("expected one typed exception result");
            };
            let nested = nested.clone();
            let with_causes = append(&append(&original, &nested), &second);
            let args = crate::builtins::common::test_support::builtin_arguments;
            let value = Value::MException(with_causes.clone());
            let report = get_report_builtin(Some(runtime.clone()), args(vec![value.clone()]))
                .await
                .unwrap();
            assert_eq!(
                report,
                Value::CharArray(runmat_value::CharArray::new_row(
                    "original\nCaused by:\nfirst\nCaused by:\nsecond\nCaused by:\nsecond"
                ))
            );
            let basic = get_report_builtin(
                Some(runtime.clone()),
                args(vec![value.clone(), Value::from("basic")]),
            )
            .await
            .unwrap();
            assert_eq!(
                basic,
                Value::CharArray(runmat_value::CharArray::new_row("original"))
            );
            let mut caller = throw_as_caller_builtin(Some(runtime.clone()), args(vec![value]))
                .await
                .unwrap_err();
            assert_eq!(caller.identifier(), Some("RunMat:original"));
            assert!(caller.take_omitted_throw_frame());
            assert!(!caller.take_omitted_throw_frame());
            assert!(!caller.permits_fallback_frame());
            assert!(!caller.exception_stack_is_preserved());
            let guard = runtime.enter_active_catch(Some(with_causes));
            let error = rethrow_builtin_registered(Some(runtime.clone()), vec![])
                .await
                .unwrap_err();
            assert_eq!(error.identifier(), Some("RunMat:original"));
            let recaught = crate::runtime_error::exception_from_error(error);
            let cause = crate::object::resolve::exception_property_value(
                Some(&runtime),
                &recaught,
                runmat_types::ExceptionProperty::Cause,
            )
            .expect("read the caught language causes");
            let Value::Cell(cell) = cause.value() else {
                panic!("expected a column cell of exception values");
            };
            assert_eq!((cell.rows, cell.cols), (2, 1));
            assert_eq!(
                cell.data(),
                &[Value::MException(nested), Value::MException(second)]
            );
            assert!(original.causes.as_slice().is_empty() && first.causes.as_slice().is_empty());
            drop(guard);
            let stale = rethrow_builtin_registered(Some(runtime.clone()), vec![])
                .await
                .unwrap_err();
            assert_eq!(stale.identifier(), Some("RunMat:rethrow:NoActiveCatch"));
        }));
    }

    #[test]
    fn extension_forms_are_gated_and_arity_is_stable() {
        let runtime = runtime();
        block_on(runtime.scope(async {
            let shorthand = rethrow_builtin_registered(Some(runtime.clone()), vec![])
                .await
                .unwrap_err();
            assert_eq!(
                shorthand.identifier(),
                Some("RunMat:compatibility:RethrowActiveCatchExtension")
            );
            let text = rethrow_builtin_registered(
                Some(runtime.clone()),
                vec![Value::String("new".into())],
            )
            .await
            .unwrap_err();
            assert_eq!(
                text.identifier(),
                Some("RunMat:compatibility:RethrowTextExtension")
            );
            let arity = rethrow_builtin_registered(
                Some(runtime.clone()),
                vec![Value::Num(1.0), Value::Num(2.0)],
            )
            .await
            .unwrap_err();
            assert_eq!(arity.identifier(), Some("RunMat:rethrow:InvalidArity"));
        }));
    }
}
