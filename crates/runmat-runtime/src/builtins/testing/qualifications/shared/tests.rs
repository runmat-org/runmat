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
            crate::call::FunctionArgumentView::from_slice(&[Value::Object(diagnostic.finish())]),
            "verifyEqual"
        )
        .unwrap(),
        Some("specific failure".into())
    );
}

#[test]
fn failed_verification_records_and_continues() {
    let guard = context();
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
    let mut constraint =
        runmat_value::UnboundedObjectBuilder::new(runmat_types::standard::UNIT_TEST_IS_EQUAL_TO);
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
