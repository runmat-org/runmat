use runmat_test::context::TestCommand;
use runmat_test::lifecycle::{ExecutionPhase, QualificationKind};
use runmat_test::result::{Diagnostic, DiagnosticDetail, DiagnosticSeverity};
use runmat_value::Value;

use crate::{build_runtime_error, BuiltinResult};

#[derive(Clone, Copy)]
pub enum BinaryPredicate {
    Equal,
    NotEqual,
    NumElements,
    Length,
    InstanceOf,
    Substring,
    Matches,
    GreaterThanOrEqual,
    LessThanOrEqual,
    WarningFree,
    ReturnsTrue,
    Size,
    Class,
    Error,
    Warning,
    GreaterThan,
    LessThan,
}

pub async fn qualify_binary(
    builtin: &'static str,
    qualification: QualificationKind,
    predicate: BinaryPredicate,
    receiver: Value,
    actual: Value,
    expected: Value,
    diagnostic_args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    validate_receiver(builtin, &receiver)?;
    let mut diagnostic_args = diagnostic_args;
    let mut mismatch = None;
    let passed = match predicate {
        BinaryPredicate::Equal | BinaryPredicate::NotEqual => {
            let invalid = |message: String| {
                build_runtime_error(message)
                    .with_builtin(builtin)
                    .with_identifier("RunMat:Testing:InvalidTolerance")
                    .build()
            };
            let mut absolute = None;
            let mut relative = None;
            let mut end = diagnostic_args.len();
            while end >= 2 {
                let Some(name) = diagnostic_args
                    .get(end - 2)
                    .and_then(crate::builtins::common::validation::value_text_scalar_string)
                else {
                    break;
                };
                let option = if name.eq_ignore_ascii_case("AbsTol") {
                    &mut absolute
                } else if name.eq_ignore_ascii_case("RelTol") {
                    &mut relative
                } else {
                    return Err(invalid(format!("Unknown comparison option '{name}'")));
                };
                if option.is_some() {
                    return Err(invalid(format!("Repeated comparison option '{name}'")));
                }
                *option = diagnostic_args.get(end - 1);
                end -= 2;
            }
            let equal = if absolute.is_some() || relative.is_some() {
                mismatch =
                    crate::testing::tolerance_mismatch(&actual, &expected, absolute, relative)
                        .map_err(invalid)?;
                diagnostic_args = diagnostic_args
                    .into_range(..end)
                    .map_err(|_| invalid("Invalid diagnostic argument range".into()))?;
                mismatch.is_none()
            } else {
                crate::testing::constraint_values_equal(&actual, &expected)
            };
            equal == matches!(predicate, BinaryPredicate::Equal)
        }
        BinaryPredicate::Size => {
            let size = crate::builtins::common::shape::value_dimensions(&actual).await?;
            match &expected {
                Value::Tensor(dims) if dims.shape() == [1, size.len()] => {
                    size.iter().enumerate().all(|(i, n)| {
                        dims.numeric_value_at(i)
                            .is_some_and(|dim| dim.materialize_f64() == *n as f64)
                    })
                }
                _ => false,
            }
        }
        BinaryPredicate::Class => crate::builtins::common::validation::value_text_scalar_string(
            &expected,
        )
        .is_some_and(|class| {
            class == crate::builtins::introspection::class_identity::class_name_for_value(&actual)
        }),
        BinaryPredicate::Length | BinaryPredicate::NumElements => {
            let size = crate::builtins::common::shape::value_dimensions(&actual).await?;
            let count = if matches!(predicate, BinaryPredicate::NumElements) {
                crate::builtins::common::shape::value_numel(&actual).await?
            } else if size.contains(&0) {
                0
            } else {
                size.into_iter().max().unwrap_or(0)
            };
            numeric_scalar(&expected) == Some(count as f64)
        }
        BinaryPredicate::InstanceOf => {
            crate::builtins::common::validation::value_text_scalar_string(&expected)
                .and_then(|name| runmat_types::ClassIdentity::new(name).ok())
                .is_some_and(|name| {
                    crate::builtins::introspection::class_identity::value_is_instance_of(
                        &actual, &name,
                    )
                })
        }
        BinaryPredicate::Substring | BinaryPredicate::Matches => {
            use crate::builtins::common::validation::value_text_scalar_string;
            match (
                value_text_scalar_string(&actual),
                value_text_scalar_string(&expected),
            ) {
                (Some(text), Some(pattern)) if matches!(predicate, BinaryPredicate::Matches) => {
                    let re = fancy_regex::Regex::new(&pattern).map_err(|e| {
                        build_runtime_error(e.to_string())
                            .with_builtin(builtin)
                            .build()
                    })?;
                    re.is_match(&text).map_err(|e| {
                        build_runtime_error(e.to_string())
                            .with_builtin(builtin)
                            .build()
                    })?
                }
                (Some(text), Some(pattern)) => text.contains(&pattern),
                _ => false,
            }
        }
        BinaryPredicate::GreaterThanOrEqual => compare_numeric(&actual, &expected, |a, b| a >= b),
        BinaryPredicate::LessThanOrEqual => compare_numeric(&actual, &expected, |a, b| a <= b),
        BinaryPredicate::Error
        | BinaryPredicate::Warning
        | BinaryPredicate::WarningFree
        | BinaryPredicate::ReturnsTrue => {
            let invalid = || {
                build_runtime_error(
                    "Expected a function handle and, when required, a text identifier",
                )
                .with_builtin(builtin)
                .with_identifier("RunMat:Testing:InvalidQualification")
                .build()
            };
            if !actual.is_function_handle() {
                return Err(invalid());
            }
            let identifier =
                if matches!(predicate, BinaryPredicate::Error | BinaryPredicate::Warning) {
                    crate::builtins::common::validation::value_text_scalar_string(&expected)
                        .ok_or_else(invalid)?
                } else {
                    String::new()
                };
            let runtime = crate::context::legacy::active();
            let target = crate::execution::RootedValue::new(actual.clone())
                .map_err(|e| e.into_runtime_error())?;
            let arguments = crate::call::BuiltinArguments::from_borrowed(&[], runtime.as_ref())?;
            let start = crate::warning_store::position();
            let result = Box::pin(crate::call::feval::invoke_rooted_target(
                runtime.as_ref(),
                target,
                arguments,
                usize::from(matches!(predicate, BinaryPredicate::ReturnsTrue)),
                None,
            ))
            .await;
            match result {
                Err(error) if runtime.as_ref().is_some_and(|rt| rt.is_cancelled()) => {
                    return Err(error)
                }
                Err(error) if matches!(predicate, BinaryPredicate::Error) => {
                    mismatch = Some(format!(
                        "Received error {}",
                        error.identifier().unwrap_or("<unidentified>")
                    ));
                    error.identifier() == Some(identifier.as_str())
                }
                Err(error) => return Err(error),
                Ok(_) if matches!(predicate, BinaryPredicate::Warning) => {
                    crate::warning_store::observed_since(start, &identifier)
                }
                Ok(result) if matches!(predicate, BinaryPredicate::ReturnsTrue) => {
                    logical_scalar(result.try_into_single()?.value()) == Some(true)
                }
                Ok(_) if matches!(predicate, BinaryPredicate::WarningFree) => {
                    crate::warning_store::position() == start
                }
                Ok(_) => false,
            }
        }
        BinaryPredicate::GreaterThan => compare_numeric(&actual, &expected, |a, b| a > b),
        BinaryPredicate::LessThan => compare_numeric(&actual, &expected, |a, b| a < b),
    };
    let mut message = format!("{builtin} {}", outcome(passed));
    if let Some(detail) = mismatch.filter(|_| !passed) {
        message.push_str(&format!(". {detail}"));
    }
    finish_qualification(
        builtin,
        qualification,
        passed,
        message,
        diagnostic_args,
        vec![
            DiagnosticDetail {
                label: "Actual".into(),
                value: bounded_value(&actual),
            },
            DiagnosticDetail {
                label: "Expected".into(),
                value: bounded_value(&expected),
            },
        ],
    )
    .await
}

pub async fn qualify_logical(
    builtin: &'static str,
    qualification: QualificationKind,
    expected: bool,
    receiver: Value,
    actual: Value,
    diagnostic_args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    validate_receiver(builtin, &receiver)?;
    let passed = logical_scalar(&actual).is_some_and(|actual| actual == expected);
    finish_qualification(
        builtin,
        qualification,
        passed,
        format!("{builtin} {}", outcome(passed)),
        diagnostic_args,
        vec![
            DiagnosticDetail {
                label: "Actual".into(),
                value: bounded_value(&actual),
            },
            DiagnosticDetail {
                label: "Expected".into(),
                value: expected.to_string(),
            },
        ],
    )
    .await
}

pub async fn qualify_empty(
    builtin: &'static str,
    qualification: QualificationKind,
    expected_empty: bool,
    receiver: Value,
    actual: Value,
    diagnostic_args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    validate_receiver(builtin, &receiver)?;
    let empty = crate::builtins::common::shape::value_numel(&actual).await? == 0;
    finish_qualification(
        builtin,
        qualification,
        empty == expected_empty,
        format!("{builtin} {}", outcome(empty == expected_empty)),
        diagnostic_args,
        vec![DiagnosticDetail {
            label: "ActualSize".into(),
            value: format!(
                "{:?}",
                crate::builtins::common::shape::value_dimensions(&actual).await?
            ),
        }],
    )
    .await
}

pub async fn qualify_that(
    builtin: &'static str,
    qualification: QualificationKind,
    receiver: Value,
    actual: Value,
    constraint: Value,
    diagnostic_args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    validate_receiver(builtin, &receiver)?;
    let (passed, label) = match &constraint {
        Value::HandleObject(handle)
            if handle
                .class_name
                .as_identity()
                .is(runmat_types::standard::UNIT_TEST_EVENTUALLY) =>
        {
            (
                poll_constraint(builtin, handle, &actual).await?,
                runmat_types::standard::UNIT_TEST_EVENTUALLY
                    .display_name()
                    .to_owned(),
            )
        }
        Value::Object(obj) => (
            satisfies(builtin, &actual, &constraint).await?,
            obj.class_name().display_name().to_owned(),
        ),
        _ => {
            return Err(build_runtime_error("Expected a test constraint")
                .with_identifier("RunMat:Testing:InvalidConstraint")
                .build())
        }
    };
    finish_qualification(
        builtin,
        qualification,
        passed,
        format!("{builtin} {} for {}", outcome(passed), label),
        diagnostic_args,
        vec![DiagnosticDetail {
            label: "Actual".into(),
            value: bounded_value(&actual),
        }],
    )
    .await
}

async fn satisfies(
    builtin: &'static str,
    actual: &Value,
    constraint: &Value,
) -> BuiltinResult<bool> {
    let Value::Object(constraint) = constraint else {
        return Err(build_runtime_error(format!(
            "{builtin}: expected a matlab.unittest.constraints.Constraint"
        ))
        .with_identifier("RunMat:Testing:InvalidConstraint")
        .with_builtin(builtin)
        .build());
    };
    if !crate::class_registry::is_class_or_subclass(
        constraint.class_name(),
        &runmat_types::standard::UNIT_TEST_CONSTRAINT.owned(),
    ) {
        return Err(build_runtime_error(format!(
            "{builtin}: '{}' is not a compatible Constraint",
            constraint.class_name()
        ))
        .with_identifier("RunMat:Testing:InvalidConstraint")
        .with_builtin(builtin)
        .build());
    }
    let name = |field: &str| {
        constraint
            .property(field)
            .and_then(crate::builtins::common::validation::value_text_scalar_string)
    };
    let passed = if constraint
        .class_name()
        .is(runmat_types::standard::UNIT_TEST_IS_FINITE)
    {
        crate::builtins::common::validation::value_is_finite_async(actual).await?
    } else if constraint
        .class_name()
        .is(runmat_types::standard::UNIT_TEST_IS_OF_CLASS)
    {
        name("Class").is_some_and(|expected| {
            expected == crate::builtins::introspection::class_identity::class_name_for_value(actual)
        })
    } else if constraint
        .class_name()
        .is(runmat_types::standard::UNIT_TEST_HAS_FIELD)
    {
        name("Field").is_some_and(|field| match actual {
            Value::Struct(s) => s.fields.get(field.as_str()).is_some(),
            Value::StructArray(a) => a.field_names().any(|n| n == field.as_str()),
            _ => false,
        })
    } else if constraint
        .class_name()
        .is(runmat_types::standard::UNIT_TEST_IS_EQUAL_TO)
    {
        constraint
            .properties()
            .get("Expected")
            .is_some_and(|expected| crate::testing::constraint_values_equal(actual, expected))
    } else if constraint
        .class_name()
        .is(runmat_types::standard::UNIT_TEST_IS_TRUE)
    {
        logical_scalar(actual) == Some(true)
    } else if constraint
        .class_name()
        .is(runmat_types::standard::UNIT_TEST_IS_FALSE)
    {
        logical_scalar(actual) == Some(false)
    } else {
        return Err(build_runtime_error(format!(
            "{builtin}: constraint '{}' requires an unsupported custom satisfaction hook",
            constraint.class_name()
        ))
        .with_identifier("RunMat:Testing:UnsupportedConstraint")
        .with_builtin(builtin)
        .build());
    };
    Ok(passed)
}

async fn poll_constraint(
    builtin: &'static str,
    handle: &runmat_value::HandleRef,
    actual: &Value,
) -> BuiltinResult<bool> {
    use std::time::Duration;
    let invalid = || {
        build_runtime_error("Invalid Eventually constraint")
            .with_identifier("RunMat:Testing:InvalidConstraint")
            .build()
    };
    if !crate::is_handle_valid(handle) {
        return Err(invalid());
    }
    if !actual.is_function_handle() {
        return Ok(false);
    }
    let runtime = crate::context::legacy::active().ok_or_else(invalid)?;
    let Value::Object(obj) = runmat_gc::gc_clone_value(&handle.target).map_err(|_| invalid())?
    else {
        return Err(invalid());
    };
    let expected = obj.property("Constraint").ok_or_else(invalid)?;
    let timeout = Duration::try_from_secs_f64(
        obj.property("Timeout")
            .and_then(numeric_scalar)
            .ok_or_else(invalid)?,
    )
    .map_err(|_| invalid())?;
    let timing = runtime.service_ports().timing()?.clone();
    let start = timing.monotonic_elapsed();
    loop {
        let target = crate::execution::RootedValue::in_context(actual.clone(), &runtime)?;
        let arguments = crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime))?;
        let value = Box::pin(crate::call::feval::invoke_rooted_target(
            Some(&runtime),
            target,
            arguments,
            1,
            None,
        ))
        .await?
        .try_into_single()?;
        let passed = satisfies(builtin, value.value(), expected).await?;
        let remaining = timeout.saturating_sub(timing.monotonic_elapsed().saturating_sub(start));
        if passed || remaining.is_zero() {
            runmat_gc::gc_with_value_mut(&handle.target, |target| -> BuiltinResult<()> {
                let Value::Object(object) = target else {
                    return Err(invalid());
                };
                runmat_gc::gc_record_handle_write(&handle.target, value.value());
                crate::execution::object::replacement::replace_property(
                    Some(&runtime),
                    object,
                    "FinalReturnValue",
                    value.value().clone(),
                    |message, source| {
                        crate::context::host_allocation::host_allocation_runtime_error(
                            Some(&runtime),
                            "RunMat:Testing:InvalidConstraint",
                            message,
                            source,
                        )
                    },
                    |_| invalid(),
                )?;
                Ok(())
            })
            .map_err(|_| invalid())??;
            return Ok(passed);
        }
        #[cfg(feature = "plot-core")]
        crate::builtins::plotting::drawnow::drawnow_builtin(
            Some(runtime.clone()),
            Some(0),
            crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime))?,
        )
        .await?;
        runtime
            .cpu_cooperation()
            .await_cancellable(timing.sleep(remaining.min(Duration::from_millis(10))))
            .await
            .map_err(crate::execution::ExecutionServiceError::into_runtime_error)??;
    }
}

async fn finish_qualification(
    builtin: &'static str,
    qualification: QualificationKind,
    passed: bool,
    default_message: String,
    diagnostic_args: crate::call::BuiltinArguments,
    details: Vec<DiagnosticDetail>,
) -> BuiltinResult<Value> {
    if passed && !crate::testing::wants_passing_diagnostics() {
        return empty_value();
    }
    let selected = if let Some(argument) = diagnostic_args.first() {
        let runtime = crate::context::legacy::active();
        crate::testing::evaluate_selected_figure_diagnostic(runtime.as_ref(), argument).await?
    } else {
        None
    };
    let (user_message, artifact_receipt) = match selected {
        Some(selected) => (Some(selected.message), selected.artifact_receipt),
        None => (diagnostic_message(diagnostic_args.view(), builtin)?, None),
    };
    let phase = crate::testing::active_test_context()
        .map(|context| context.phase)
        .unwrap_or(ExecutionPhase::TestBody);
    let identifier = if passed {
        qualification.passing_identifier()
    } else {
        qualification_identifier(qualification)
    };
    let mut diagnostic = Diagnostic {
        identifier: identifier.into(),
        message: String::new(),
        severity: if passed {
            DiagnosticSeverity::Information
        } else {
            DiagnosticSeverity::Error
        },
        phase,
        source: crate::testing::current_diagnostic_source(),
        details,
    };
    diagnostic.set_qualification_messages(default_message, user_message);
    if let Some(receipt) = artifact_receipt {
        diagnostic.set_local_artifact_receipt(receipt);
    }
    if passed {
        // Hitting the protocol's diagnostic cap cannot turn a passing
        // qualification into a failed test.
        crate::testing::record_passing_diagnostic(diagnostic);
        return empty_value();
    }
    crate::testing::evaluate_active_failure_callbacks(
        &mut diagnostic,
        qualification == QualificationKind::AssumptionFailed,
    )
    .await;
    // Aborting qualifications return an error and stop in the VM. A
    // verification records its result and returns normally, so stop here.
    let line = diagnostic
        .source
        .as_ref()
        .map_or(0, |src| u64::from(src.span.start_line));
    let message = diagnostic.message.clone();
    let recorded = crate::testing::record_test_command(TestCommand::Qualify {
        qualification,
        diagnostic,
    })
    .is_ok();
    if recorded && !qualification.aborts_test() {
        if crate::context::legacy::active().is_some_and(|rt| rt.stops_on_test_failure()) {
            use crate::debug_context::{request_debugger_input, DebuggerInput};
            if matches!(request_debugger_input(line).await?, DebuggerInput::Quit) {
                return Err(crate::runtime_error::control_cancellation_error(
                    "ExecutionCancelled",
                    "Execution cancelled by user",
                ));
            }
        }
        return empty_value();
    }
    Err(build_runtime_error(message)
        .with_identifier(identifier)
        .with_builtin(builtin)
        .build())
}

fn outcome(passed: bool) -> &'static str {
    if passed {
        "passed"
    } else {
        "failed"
    }
}

fn validate_receiver(builtin: &'static str, receiver: &Value) -> BuiltinResult<()> {
    crate::testing::ensure_testing_classes();
    let class_name = match receiver {
        Value::Object(object) => object.class_name(),
        Value::HandleObject(handle) => &*handle.class_name,
        _ => {
            return Err(build_runtime_error(format!(
                "{builtin}: first argument must be a matlab.unittest.TestCase"
            ))
            .with_identifier("RunMat:Testing:InvalidTestCase")
            .with_builtin(builtin)
            .build())
        }
    };
    if crate::class_registry::is_class_or_subclass(
        class_name,
        &crate::testing::TEST_CASE_CLASS.owned(),
    ) {
        Ok(())
    } else {
        Err(build_runtime_error(format!(
            "{builtin}: receiver class '{class_name}' is not a matlab.unittest.TestCase"
        ))
        .with_identifier("RunMat:Testing:InvalidTestCase")
        .with_builtin(builtin)
        .build())
    }
}

fn compare_numeric(
    actual: &Value,
    expected: &Value,
    compare: impl FnOnce(f64, f64) -> bool,
) -> bool {
    numeric_scalar(actual)
        .zip(numeric_scalar(expected))
        .is_some_and(|(actual, expected)| compare(actual, expected))
}

fn numeric_scalar(value: &Value) -> Option<f64> {
    match value {
        Value::Num(value) => Some(*value),
        Value::Int(value) => Some(value.to_f64()),
        Value::Bool(value) => Some(if *value { 1.0 } else { 0.0 }),
        Value::Tensor(tensor) if tensor.len() == 1 => tensor.materialize_f64().first().copied(),
        _ => None,
    }
}

fn logical_scalar(value: &Value) -> Option<bool> {
    match value {
        Value::Bool(value) => Some(*value),
        Value::LogicalArray(array) if array.data.len() == 1 => {
            array.data.first().map(|value| *value != 0)
        }
        _ => None,
    }
}

fn diagnostic_message(
    values: crate::call::FunctionArgumentView<'_>,
    builtin: &'static str,
) -> BuiltinResult<Option<String>> {
    match values.first() {
        None => Ok(None),
        Some(Value::String(runmat_value::StringElement::Text(message))) => {
            Ok(Some(message.as_str().to_owned()))
        }
        Some(Value::CharArray(chars)) if chars.rows <= 1 => {
            crate::builtins::common::text::decode_utf16_with_error(chars.data(), || {
                build_runtime_error("diagnostic message is not valid UTF-16 text")
                    .with_identifier("RunMat:Testing:InvalidDiagnostic")
                    .with_builtin(builtin)
                    .build()
            })
            .map(Some)
        }
        Some(Value::Object(object))
            if crate::class_registry::is_class_or_subclass(
                object.class_name(),
                &runmat_types::standard::UNIT_TEST_DIAGNOSTIC.owned(),
            ) =>
        {
            Ok(object.property("Message").and_then(|value| match value {
                Value::String(runmat_value::StringElement::Text(message)) => {
                    Some(message.as_str().to_owned())
                }
                _ => None,
            }))
        }
        _ => Ok(None),
    }
}

fn bounded_value(value: &Value) -> String {
    let mut rendered = value.to_string();
    if rendered.len() > 4_096 {
        let mut end = 4_096;
        while !rendered.is_char_boundary(end) {
            end -= 1;
        }
        rendered.truncate(end);
        rendered.push('…');
    }
    rendered
}

fn qualification_identifier(qualification: QualificationKind) -> &'static str {
    match qualification {
        QualificationKind::VerificationFailed => "RunMat:Test:VerificationFailed",
        QualificationKind::AssumptionFailed => "RunMat:Test:AssumptionFailed",
        QualificationKind::AssertionFailed => "RunMat:Test:AssertionFailed",
        QualificationKind::FatalAssertionFailed => "RunMat:Test:FatalAssertionFailed",
    }
}

fn empty_value() -> BuiltinResult<Value> {
    runmat_value::Tensor::new(Vec::new(), vec![0, 0])
        .map(Value::Tensor)
        .map_err(|error| build_runtime_error(error).build())
}

#[cfg(test)]
mod tests {
    use runmat_test::context::TestExecutionContext;
    use runmat_test::descriptor::FixtureScope;
    use runmat_test::identity::{RunId, TestId};
    use runmat_test::lifecycle::FixtureScopeKey;
    use runmat_test::protocol::ProtocolLimits;
    use runmat_value::ObjectInstance;

    use super::*;
    use futures::executor::block_on;

    fn context() -> crate::testing::TestContextGuard {
        crate::testing::install_test_context(
            crate::testing::ActiveTestContext {
                execution: TestExecutionContext {
                    run_id: RunId::derive("revision", "run"),
                    test_id: TestId::derive(&runmat_test::identity::TestIdentityInput {
                        owner_identity: "owner",
                        relative_source_identity: "test.m",
                        semantic_scheme: "function",
                        semantic_item_path: "test",
                        parameter_identity: "",
                        fixture_identity: "",
                    }),
                    attempt: 1,
                    random_seed: 7,
                },
                phase: ExecutionPhase::TestBody,
                scope: FixtureScopeKey {
                    scope: FixtureScope::Test,
                    identity: "test".into(),
                },
            },
            ProtocolLimits::default(),
        )
    }

    #[test]
    fn concrete_string_diagnostic_is_accepted_as_custom_failure_message() {
        crate::testing::ensure_testing_classes();
        let mut diagnostic = runmat_value::UnboundedObjectBuilder::new(
            runmat_types::standard::UNIT_TEST_STRING_DIAGNOSTIC,
        );
        diagnostic.insert("Message".into(), Value::String("specific failure".into()));
        assert_eq!(
            diagnostic_message(
                crate::call::FunctionArgumentView::from_slice(&[Value::Object(
                    diagnostic.finish()
                )]),
                "verifyEqual"
            )
            .unwrap(),
            Some("specific failure".into())
        );
    }

    #[test]
    fn failed_verification_records_and_continues() {
        let guard = context();
        futures::executor::block_on(qualify_binary(
            "verifyEqual",
            QualificationKind::VerificationFailed,
            BinaryPredicate::Equal,
            crate::testing::test_case_object("test", false),
            Value::Num(1.0),
            Value::Num(1.01),
            crate::execution::RootedValues::new(vec![Value::string("AbsTol"), Value::Num(0.1)])
                .unwrap()
                .into(),
        ))
        .unwrap();
        let value = futures::executor::block_on(qualify_binary(
            "verifyEqual",
            QualificationKind::VerificationFailed,
            BinaryPredicate::Equal,
            crate::testing::test_case_object("test", false),
            Value::Num(1.0),
            Value::Num(2.0),
            crate::execution::RootedValues::new(Vec::new())
                .unwrap()
                .into(),
        ))
        .unwrap();
        assert!(matches!(value, Value::Tensor(tensor) if tensor.is_empty()));
        assert!(matches!(
            guard.handle().commands().as_slice(),
            [TestCommand::Qualify {
                qualification: QualificationKind::VerificationFailed,
                ..
            }]
        ));
    }

    #[test]
    fn failed_assertion_records_and_aborts() {
        let guard = context();
        let error = futures::executor::block_on(qualify_logical(
            "assertTrue",
            QualificationKind::AssertionFailed,
            true,
            crate::testing::test_case_object("test", false),
            Value::Bool(false),
            crate::execution::RootedValues::new(Vec::new())
                .unwrap()
                .into(),
        ))
        .unwrap_err();
        assert_eq!(
            error.identifier.as_deref(),
            Some("RunMat:Test:AssertionFailed")
        );
        assert_eq!(guard.handle().commands().len(), 1);
    }

    #[test]
    fn equality_constraint_reads_its_public_expected_property() {
        let mut constraint = runmat_value::UnboundedObjectBuilder::new(
            runmat_types::standard::UNIT_TEST_IS_EQUAL_TO,
        );
        constraint.insert("Expected".into(), Value::Num(42.0));
        let outcome = block_on(qualify_that(
            "verifyThat",
            QualificationKind::VerificationFailed,
            crate::testing::test_case_object("test", false),
            Value::Num(42.0),
            Value::Object(constraint.finish()),
            crate::execution::RootedValues::new(vec![]).unwrap().into(),
        ))
        .unwrap();
        assert!(matches!(outcome, Value::Tensor(tensor) if tensor.is_empty()));
    }

    #[test]
    fn equality_qualification_records_wide_integer_and_class_mismatches() {
        let guard = context();
        for (actual, expected) in [
            (
                Value::Int(runmat_value::IntValue::U64(9_007_199_254_740_992)),
                Value::Int(runmat_value::IntValue::U64(9_007_199_254_740_993)),
            ),
            (Value::Num(1.0), Value::Int(runmat_value::IntValue::U64(1))),
        ] {
            let mut constraint = runmat_value::UnboundedObjectBuilder::new(
                runmat_types::standard::UNIT_TEST_IS_EQUAL_TO,
            );
            constraint.insert("Expected".into(), expected);
            block_on(qualify_that(
                "verifyThat",
                QualificationKind::VerificationFailed,
                crate::testing::test_case_object("test", false),
                actual,
                Value::Object(constraint.finish()),
                crate::execution::RootedValues::new(vec![]).unwrap().into(),
            ))
            .unwrap();
        }
        assert_eq!(guard.handle().commands().len(), 2);
    }

    #[test]
    fn boolean_constraints_require_logical_scalars() {
        for (class, actual) in [
            (runmat_types::standard::UNIT_TEST_IS_TRUE, Value::Bool(true)),
            (
                runmat_types::standard::UNIT_TEST_IS_FALSE,
                Value::Bool(false),
            ),
        ] {
            let outcome = block_on(qualify_that(
                "verifyThat",
                QualificationKind::VerificationFailed,
                crate::testing::test_case_object("test", false),
                actual,
                Value::Object(ObjectInstance::new(class)),
                crate::execution::RootedValues::new(vec![]).unwrap().into(),
            ))
            .unwrap();
            assert!(matches!(outcome, Value::Tensor(tensor) if tensor.is_empty()));
        }
        let guard = context();
        block_on(qualify_that(
            "verifyThat",
            QualificationKind::VerificationFailed,
            crate::testing::test_case_object("test", false),
            Value::Num(1.0),
            Value::Object(ObjectInstance::new(
                runmat_types::standard::UNIT_TEST_IS_TRUE,
            )),
            crate::execution::RootedValues::new(vec![]).unwrap().into(),
        ))
        .unwrap();
        assert_eq!(guard.handle().commands().len(), 1);
    }
}
