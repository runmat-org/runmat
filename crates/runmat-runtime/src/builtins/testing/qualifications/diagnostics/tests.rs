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
    let diagnostic = string_diagnostic(None, Value::String("object diagnostic".into())).unwrap();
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
    let integer =
        runmat_value::Tensor::new_integer(runmat_value::IntegerStorage::U16(vec![4]), vec![1, 1])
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
