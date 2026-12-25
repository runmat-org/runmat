use runmat_test::context::TestCommand;
use runmat_test::lifecycle::ExecutionPhase;
use runmat_test::result::{Diagnostic, DiagnosticDetail, DiagnosticSeverity};
use runmat_value::Value;

use crate::testing::TestVerbosity;
use crate::BuiltinResult;

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::qualifications::diagnostics"
)]
fn test_case_constructor(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    let runtime = runtime.as_ref();
    crate::testing::ensure_testing_classes();
    if !args.is_empty() {
        return Err(crate::build_runtime_error(
            "matlab.unittest.TestCase: too many input arguments",
        )
        .with_identifier("RunMat:Testing:InvalidInput")
        .with_builtin("matlab.unittest.TestCase")
        .build());
    }
    crate::testing::test_case_object_in_context(runtime, "".into(), false)
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.diagnostics.StringDiagnostic",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::qualifications::diagnostics"
)]
fn string_diagnostic(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    let runtime = runtime.as_ref();
    crate::testing::ensure_testing_classes();
    let message = match &value {
        Value::String(_) => crate::call::argument_text::convert(&value, runtime)?,
        Value::CharArray(chars) if chars.rows == 0 => "".into(),
        Value::CharArray(chars) if chars.rows == 1 => {
            crate::call::argument_text::convert(&value, runtime)?
        }
        _ => {
            return Err(
                crate::build_runtime_error("StringDiagnostic: expected scalar text")
                    .with_identifier("RunMat:Testing:InvalidDiagnostic")
                    .with_builtin("StringDiagnostic")
                    .build(),
            )
        }
    };
    let fields = [
        ("Identifier", Value::String("".into())),
        (
            "Message",
            Value::String(runmat_value::StringElement::Text(message.clone())),
        ),
        (
            "DiagnosticText",
            Value::String(runmat_value::StringElement::Text(message)),
        ),
    ];
    crate::execution::object::construct_object_from_borrowed_fields(
        runtime,
        runmat_types::standard::UNIT_TEST_STRING_DIAGNOSTIC.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
    )
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.diagnostics.FigureDiagnostic",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::qualifications::diagnostics"
)]
fn figure_diagnostic(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    const NAME: &str = "matlab.unittest.diagnostics.FigureDiagnostic";
    crate::output_count::validate_bounded_outputs_in(
        &runmat_builtins::FIGURE_DIAGNOSTIC_DESCRIPTOR,
        &runmat_builtins::FIGURE_DIAGNOSTIC_OUTPUT_ERROR,
        NAME,
        runtime.as_ref(),
    )?;
    let runtime = runtime.as_ref().ok_or_else(|| {
        crate::build_runtime_error("FigureDiagnostic requires a selected Runtime invocation")
            .with_builtin(NAME)
            .with_identifier("RunMat:Testing:InvalidFigureDiagnostic")
            .build()
    })?;
    crate::testing::construct_figure_diagnostic(runtime, args)
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.diagnostics.FigureDiagnostic.diagnose",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::qualifications::diagnostics"
)]
async fn diagnose_figure(
    runtime: Option<crate::context::RuntimeContext>,
    diagnostic: Value,
) -> BuiltinResult<Value> {
    const NAME: &str = "matlab.unittest.diagnostics.FigureDiagnostic.diagnose";
    crate::output_count::validate_bounded_outputs_in(
        &runmat_builtins::DIAGNOSE_FIGURE_DESCRIPTOR,
        &runmat_builtins::DIAGNOSE_FIGURE_OUTPUT_ERROR,
        NAME,
        runtime.as_ref(),
    )?;
    let runtime = runtime.as_ref().ok_or_else(|| {
        crate::build_runtime_error("diagnose requires a selected Runtime invocation")
            .with_builtin(NAME)
            .with_identifier("RunMat:Testing:InvalidFigureDiagnostic")
            .build()
    })?;
    crate::testing::diagnose_figure(runtime, &diagnostic).await?;
    Ok(Value::output_list(Vec::new()))
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.log",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::qualifications::diagnostics"
)]
async fn log(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs_in(
        &runmat_builtins::TEST_CASE_LOG_DESCRIPTOR,
        &runmat_builtins::TEST_CASE_LOG_OUTPUT_ERROR,
        "matlab.unittest.TestCase.log",
        runtime.as_ref(),
    )?;
    let (receiver, level, diagnostic) = match args.len() {
        2 => (&args[0], 2, &args[1]),
        3 => (&args[0], log_verbosity(&args[1])?, &args[2]),
        _ => {
            return Err(testing_diagnostic_error(
                "log: expected a TestCase, optional verbosity, and diagnostic",
            ))
        }
    };
    validate_test_case(receiver)?;
    let selected =
        crate::testing::evaluate_selected_figure_diagnostic(runtime.as_ref(), diagnostic).await?;
    let (message, artifact_receipt) = match selected {
        Some(selected) => (selected.message, selected.artifact_receipt),
        None => (diagnostic_message(diagnostic)?, None),
    };
    let phase = crate::testing::active_test_context()
        .map(|context| context.phase)
        .unwrap_or(ExecutionPhase::TestBody);
    let mut diagnostic = Diagnostic {
        identifier: "RunMat:Test:Log".into(),
        message,
        severity: DiagnosticSeverity::Information,
        phase,
        source: crate::testing::current_diagnostic_source(),
        details: vec![DiagnosticDetail {
            label: "Verbosity".into(),
            value: level.to_string(),
        }],
    };
    if let Some(receipt) = artifact_receipt {
        diagnostic.set_local_artifact_receipt(receipt);
    }
    let epoch_millis = runtime.as_ref().and_then(|runtime| {
        runtime
            .service_ports()
            .physical_observation_clock(crate::context::RuntimeObservationClockMode::Performance)
            .ok()
            .flatten()?
            .observe()?
            .epoch_since_unix()
            .as_millis()
            .try_into()
            .ok()
    });
    if let Some(epoch_millis) = epoch_millis {
        diagnostic.set_log_epoch_millis(epoch_millis);
    }
    crate::testing::record_test_command(TestCommand::RecordDiagnostic { diagnostic })
        .map_err(testing_diagnostic_error)?;
    Ok(Value::output_list(Vec::new()))
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.onFailure",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::qualifications::diagnostics"
)]
fn on_failure(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = runtime.as_ref();
    let error = |message| {
        crate::build_runtime_error(message)
            .with_identifier("RunMat:Testing:InvalidFailureDiagnostic")
            .with_builtin("matlab.unittest.TestCase.onFailure")
            .build()
    };
    crate::output_count::validate_bounded_outputs_in(
        &runmat_builtins::TEST_CASE_ON_FAILURE_DESCRIPTOR,
        &runmat_builtins::TEST_CASE_ON_FAILURE_OUTPUT_ERROR,
        "matlab.unittest.TestCase.onFailure",
        runtime,
    )?;
    if !runmat_builtins::TEST_CASE_ON_FAILURE_DESCRIPTOR.accepts_input_count(args.len()) {
        return Err(error(
            "expected TestCase, diagnostic, and optional IncludingAssumptionFailures",
        ));
    }
    let include_assumptions = if args.len() == 4 {
        if !matches!(
            &args[2],
            Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
        ) || !crate::call::argument_text::convert(&args[2], runtime)?
            .as_str()
            .eq_ignore_ascii_case("IncludingAssumptionFailures")
        {
            return Err(error("expected IncludingAssumptionFailures"));
        }
        match &args[3] {
            Value::Bool(value) => *value,
            _ => {
                return Err(error(
                    "IncludingAssumptionFailures requires a scalar logical value",
                ))
            }
        }
    } else {
        false
    };
    if matches!(
        &args[1],
        Value::Closure(_)
            | Value::FunctionHandle(_)
            | Value::ExternalFunctionHandle(_)
            | Value::MethodFunctionHandle(_)
            | Value::BoundFunctionHandle(_)
    ) {
        crate::testing::register_failure_callback(
            runtime,
            &args[0],
            args[1].clone(),
            include_assumptions,
        )?;
        return Ok(Value::output_list(Vec::new()));
    }
    if crate::testing::try_register_failure_figure(
        runtime,
        &args[0],
        &args[1],
        include_assumptions,
    )? {
        return Ok(Value::output_list(Vec::new()));
    }
    let supported = |value: &Value| -> BuiltinResult<runmat_value::Utf8Text> {
        match value {
            Value::String(runmat_value::StringElement::Text(text)) => Ok(text.clone()),
            Value::CharArray(chars) if chars.rows <= 1 => {
                if chars.data().is_empty() {
                    Ok("".into())
                } else {
                    crate::call::argument_text::convert(value, runtime)
                }
            }
            Value::Object(object)
                if object.is_class(runmat_types::standard::UNIT_TEST_STRING_DIAGNOSTIC)
                    && object.selected_class().is_none() =>
            {
                match object.property("DiagnosticText") {
                    Some(Value::String(runmat_value::StringElement::Text(text))) => {
                        Ok(text.clone())
                    }
                    _ => Err(error("StringDiagnostic has no text result")),
                }
            }
            _ => Err(error(
                "onFailure requires text, a function handle, or a supported Diagnostic",
            )),
        }
    };
    let limits = runmat_test::protocol::ProtocolLimits::default();
    let messages = match &args[1] {
        Value::StringArray(strings) => {
            if strings.data().len() > limits.max_diagnostics_per_attempt as usize {
                return Err(error("onFailure exceeded the diagnostic item budget"));
            }
            let mut messages = Vec::with_capacity(strings.data().len());
            let mut bytes = 0usize;
            for string in strings.data() {
                let text = string
                    .as_str()
                    .ok_or_else(|| error("missing failure diagnostic string"))?;
                bytes = bytes.saturating_add(text.len());
                if bytes > limits.max_output_bytes_per_attempt as usize {
                    return Err(error("onFailure exceeded the diagnostic text budget"));
                }
                messages.push(text.to_owned());
            }
            messages
        }
        value => {
            let text = supported(value)?;
            if text.as_str().len() > limits.max_output_bytes_per_attempt as usize {
                return Err(error("onFailure exceeded the diagnostic text budget"));
            }
            vec![text.as_str().to_owned()]
        }
    };
    crate::testing::register_failure_text(runtime, &args[0], messages, include_assumptions)
        .map_err(error)?;
    Ok(Value::output_list(Vec::new()))
}

macro_rules! diagnostic_record_selection {
    ($function:ident, $name:literal, $descriptor:ident, $kind:ident) => {
        #[runmat_macros::runtime_builtin(
                            name = $name,
                            binding_variant = "default",
                            context = true,
                            builtin_path = "crate::builtins::testing::qualifications::diagnostics"
                        )]
        fn $function(
            runtime: Option<crate::context::RuntimeContext>,
            records: Value,
        ) -> BuiltinResult<crate::execution::RootedValue> {
            crate::output_count::validate_bounded_outputs_in(
                &runmat_builtins::$descriptor,
                &runmat_builtins::DIAGNOSTIC_RECORD_SELECTION_OUTPUT_ERROR,
                $name,
                runtime.as_ref(),
            )?;
            crate::testing::select_diagnostic_records(
                runtime.as_ref(),
                records,
                crate::testing::RecordSelection::$kind,
            )
        }
    };
}

diagnostic_record_selection!(
    select_failed_records,
    "matlab.unittest.plugins.diagnosticrecord.DiagnosticRecord.selectFailed",
    SELECT_FAILED_RECORDS_DESCRIPTOR,
    Failed
);
diagnostic_record_selection!(
    select_incomplete_records,
    "matlab.unittest.plugins.diagnosticrecord.DiagnosticRecord.selectIncomplete",
    SELECT_INCOMPLETE_RECORDS_DESCRIPTOR,
    Incomplete
);
diagnostic_record_selection!(
    select_logged_records,
    "matlab.unittest.plugins.diagnosticrecord.DiagnosticRecord.selectLogged",
    SELECT_LOGGED_RECORDS_DESCRIPTOR,
    Logged
);
diagnostic_record_selection!(
    select_passed_records,
    "matlab.unittest.plugins.diagnosticrecord.DiagnosticRecord.selectPassed",
    SELECT_PASSED_RECORDS_DESCRIPTOR,
    Passed
);

fn validate_test_case(receiver: &Value) -> BuiltinResult<()> {
    crate::testing::ensure_testing_classes();
    let class_name = match receiver {
        Value::Object(object) => Some(object.class_name()),
        Value::HandleObject(handle) => Some(&*handle.class_name),
        _ => None,
    };
    if class_name.is_some_and(|identity| {
        crate::class_registry::is_class_or_subclass(
            identity,
            &crate::testing::TEST_CASE_CLASS.owned(),
        )
    }) {
        Ok(())
    } else {
        Err(testing_diagnostic_error(
            "log: first argument must be a TestCase",
        ))
    }
}

fn log_verbosity(level: &Value) -> BuiltinResult<u8> {
    let level = match level {
        Value::String(runmat_value::StringElement::Text(level)) => TestVerbosity::from_name(level),
        Value::CharArray(chars) if chars.rows <= 1 => {
            let text =
                crate::builtins::common::text::decode_utf16_with_error(chars.data(), || {
                    testing_diagnostic_error("log: verbosity is not valid UTF-16 text")
                })?;
            TestVerbosity::from_name(&text)
        }
        Value::Object(object) => TestVerbosity::from_enum(object),
        _ => TestVerbosity::from_numeric_scalar(level),
    };
    level
        .filter(|level| *level != TestVerbosity::None)
        .map(|level| level as u8)
        .ok_or_else(|| testing_diagnostic_error("log: verbosity must be a level from 1 to 4, its name, or a matching Verbosity member"))
}

fn diagnostic_message(value: &Value) -> BuiltinResult<String> {
    match value {
        Value::String(runmat_value::StringElement::Text(message)) => {
            Ok(message.as_str().to_owned())
        }
        Value::CharArray(chars) if chars.rows <= 1 => {
            crate::builtins::common::text::decode_utf16_with_error(chars.data(), || {
                testing_diagnostic_error("log: diagnostic message is not valid UTF-16 text")
            })
        }
        Value::Object(object)
            if crate::class_registry::is_class_or_subclass(
                object.class_name(),
                &runmat_types::standard::UNIT_TEST_DIAGNOSTIC.owned(),
            ) =>
        {
            object
                .properties()
                .get("Message")
                .and_then(|value| match value {
                    Value::String(runmat_value::StringElement::Text(message)) => {
                        Some(message.as_str().to_owned())
                    }
                    _ => None,
                })
                .ok_or_else(|| testing_diagnostic_error("log: diagnostic has no text Message"))
        }
        _ => Err(testing_diagnostic_error(
            "log: diagnostic must be scalar text or a Diagnostic object",
        )),
    }
}

fn testing_diagnostic_error(message: impl Into<String>) -> crate::RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:Testing:InvalidDiagnostic")
        .with_builtin("log")
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_case_constructor(
        runtime: Option<crate::context::RuntimeContext>,
        args: Vec<Value>,
    ) -> BuiltinResult<crate::execution::RootedValue> {
        super::test_case_constructor(
            runtime,
            crate::execution::RootedValues::new(args)
                .map_err(|error| error.into_runtime_error())?
                .into(),
        )
    }

    fn log(args: Vec<Value>) -> BuiltinResult<Value> {
        futures::executor::block_on(super::log(
            None,
            crate::execution::RootedValues::new(args)
                .map_err(|error| error.into_runtime_error())?
                .into(),
        ))
    }
    use crate::testing::ActiveTestContext;
    use runmat_test::context::TestExecutionContext;
    use runmat_test::descriptor::FixtureScope;
    use runmat_test::identity::{RunId, TestId, TestIdentityInput};
    use runmat_test::lifecycle::FixtureScopeKey;
    use runmat_test::protocol::ProtocolLimits;

    #[test]
    fn string_diagnostic_retains_its_concrete_class_and_text() {
        let diagnostic = string_diagnostic(None, Value::String("ready".into())).unwrap();
        let Value::Object(object) = diagnostic.value() else {
            panic!("StringDiagnostic must return an object");
        };
        assert!(object
            .class_name()
            .is(runmat_types::standard::UNIT_TEST_STRING_DIAGNOSTIC));
        assert_eq!(
            object.properties().get("DiagnosticText"),
            Some(&Value::String("ready".into()))
        );
        assert_eq!(
            object.properties().get("Message"),
            Some(&Value::String("ready".into()))
        );
        assert!(string_diagnostic(None, Value::Num(4.0)).is_err());
    }

    #[test]
    fn log_accepts_default_and_explicit_verbosity_and_records_commands() {
        let guard = crate::testing::install_test_context(
            ActiveTestContext {
                execution: TestExecutionContext {
                    run_id: RunId::derive("diagnostics", "run"),
                    test_id: TestId::derive(&TestIdentityInput {
                        owner_identity: "diagnostics",
                        relative_source_identity: "diagnostics.m",
                        semantic_scheme: "function",
                        semantic_item_path: "log",
                        parameter_identity: "",
                        fixture_identity: "",
                    }),
                    attempt: 1,
                    random_seed: 1,
                },
                phase: ExecutionPhase::TestBody,
                scope: FixtureScopeKey {
                    scope: FixtureScope::Test,
                    identity: "diagnostics".into(),
                },
            },
            ProtocolLimits::default(),
        );
        let receiver = test_case_constructor(None, Vec::new()).unwrap();
        log(vec![
            receiver.value().clone(),
            Value::String("default".into()),
        ])
        .unwrap();
        log(vec![
            receiver.value().clone(),
            Value::String("Verbose".into()),
            Value::String("explicit".into()),
        ])
        .unwrap();
        let diagnostic =
            string_diagnostic(None, Value::String("object diagnostic".into())).unwrap();
        log(vec![receiver.value().clone(), diagnostic.value().clone()]).unwrap();
        let commands = guard.handle().commands();
        assert_eq!(commands.len(), 3);
        let TestCommand::RecordDiagnostic {
            diagnostic: default,
        } = &commands[0]
        else {
            panic!("expected recorded diagnostic")
        };
        let TestCommand::RecordDiagnostic {
            diagnostic: explicit,
        } = &commands[1]
        else {
            panic!("expected recorded diagnostic")
        };
        assert_eq!(default.message, "default");
        assert_eq!(default.details[0].value, "2");
        assert_eq!(default.log_epoch_millis(), None);
        assert_eq!(explicit.message, "explicit");
        assert_eq!(explicit.details[0].value, "4");
        assert_eq!(explicit.severity, DiagnosticSeverity::Information);
        let TestCommand::RecordDiagnostic { diagnostic: object } = &commands[2] else {
            panic!("expected recorded object diagnostic")
        };
        assert_eq!(object.message, "object diagnostic");
    }

    #[test]
    fn log_verbosity_accepts_scalar_tensors_without_rounding_wide_integers() {
        let double = runmat_value::Tensor::new(vec![3.0], vec![1, 1]).unwrap();
        assert_eq!(log_verbosity(&Value::Tensor(double)).unwrap(), 3);
        let integer = runmat_value::Tensor::new_integer(
            runmat_value::IntegerStorage::U16(vec![4]),
            vec![1, 1],
        )
        .unwrap();
        assert_eq!(log_verbosity(&Value::Tensor(integer)).unwrap(), 4);
        let wide = runmat_value::Tensor::new_integer(
            runmat_value::IntegerStorage::U64(vec![(1_u64 << 53) + 1]),
            vec![1, 1],
        )
        .unwrap();
        assert!(log_verbosity(&Value::Tensor(wide)).is_err());
        assert!(log_verbosity(&Value::Tensor(
            runmat_value::Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap()
        ))
        .is_err());
    }

    #[test]
    fn invalid_log_calls_do_not_record_commands() {
        assert!(log(vec![]).is_err());
        assert!(log(vec![Value::Num(1.0), Value::String("x".into())]).is_err());
        for level in [
            Value::Num(0.0),
            Value::Num(2.5),
            Value::Num(f64::NAN),
            Value::String("trace".into()),
        ] {
            assert!(log(vec![Value::Num(1.0), level, Value::String("x".into())]).is_err());
        }
    }
}
