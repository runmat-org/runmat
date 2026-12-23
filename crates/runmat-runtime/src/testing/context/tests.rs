use runmat_test::descriptor::FixtureScope;
use runmat_test::identity::{RunId, TestId};
use runmat_test::lifecycle::QualificationKind;
use runmat_test::result::{Diagnostic, DiagnosticSeverity};

use super::*;

fn active(phase: ExecutionPhase) -> ActiveTestContext {
    ActiveTestContext {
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
        phase,
        scope: FixtureScopeKey {
            scope: FixtureScope::Test,
            identity: "test".into(),
        },
    }
}

#[test]
fn fixture_preflight_rejects_absent_and_teardown_lifecycles() {
    assert_eq!(
        ensure_runtime_teardown_available(),
        Err("addTeardown requires an active test lifecycle context")
    );
    let teardown = install_test_context(
        active(ExecutionPhase::TestTeardown),
        ProtocolLimits::default(),
    );
    assert_eq!(
        ensure_runtime_teardown_available(),
        Err("addTeardown cannot be registered from a teardown phase")
    );
    drop(teardown);
    let test = install_test_context(active(ExecutionPhase::TestBody), ProtocolLimits::default());
    assert_eq!(ensure_runtime_teardown_available(), Ok(()));
    drop(test);
}

#[test]
fn selected_case_context_checks_managed_instance_through_retirement() {
    runmat_gc::gc_test_context(|| {
        use crate::execution::RootedValue;
        use runmat_value::Value;

        let runtime = crate::context::RuntimeContext::new(Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let _active = runtime.enter();
        let new_handle = || {
            RootedValue::new(
                futures::executor::block_on(crate::new_handle_object_builtin("handle".into()))
                    .unwrap(),
            )
            .unwrap()
        };
        let original = new_handle();
        let other = new_handle();
        let original_identity = original.value().clone();
        let ctx = install_test_context_in(
            &runtime,
            active(ExecutionPhase::TestSetup),
            ProtocolLimits::default(),
        );
        ctx.handle().bind_selected_case_receiver(original);

        let selected = |candidate: &Value| {
            selected_case_context(Some(&runtime), candidate, "inactive", "unselected").map(|_| ())
        };
        assert_eq!(selected(&original_identity), Ok(()));
        assert_eq!(selected(other.value()), Err("unselected"));
        futures::executor::block_on(crate::call_builtin_async_with_outputs_in_context(
            &runtime,
            "delete",
            std::slice::from_ref(&original_identity),
            0,
        ))
        .unwrap();
        assert_eq!(selected(&original_identity), Err("unselected"));
        drop(ctx);
        assert_eq!(selected(&original_identity), Err("inactive"));
    });
}

#[test]
fn scoped_context_records_bounded_domain_commands() {
    let runtime = crate::context::RuntimeContext::new(Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    let _active = runtime.enter();
    let guard = install_test_context_in(
        &runtime,
        ActiveTestContext {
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
    );
    record_test_command(TestCommand::Qualify {
        qualification: QualificationKind::VerificationFailed,
        diagnostic: Diagnostic {
            identifier: "RunMat:VerificationFailed".into(),
            message: "nope".into(),
            severity: DiagnosticSeverity::Error,
            phase: ExecutionPhase::TestBody,
            source: None,
            details: Vec::new(),
        },
    })
    .unwrap();
    assert_eq!(guard.handle().commands().len(), 1);

    crate::testing::ensure_testing_classes();
    use crate::object::indexing::{ObjectSubscript, ObjectSubscriptPath};
    use crate::object::protocol::{
        read_subscript_path_for_statement_in_context, ObjectAccessContext,
    };
    let path = ObjectSubscriptPath::new(
        ObjectSubscript::dotted_invoke("log", vec![runmat_value::Value::string("selected log")])
            .to_vec(),
    )
    .unwrap();
    let outcome = futures::executor::block_on(read_subscript_path_for_statement_in_context(
        &runtime,
        crate::testing::test_case_object("selected", false),
        path,
        ObjectAccessContext::default(),
    ))
    .unwrap();
    assert!(
        outcome.is_none(),
        "declared log must not produce an ans value"
    );
    let unqualified = crate::call::BuiltinArguments::from_borrowed(
        &[
            crate::testing::test_case_object("selected", false),
            runmat_value::Value::string("unqualified log"),
        ],
        Some(&runtime),
    )
    .unwrap();
    use crate::call::descriptor::{
        execute_retained_callable_for_statement_in_context, CallableCallKind, CallableDescriptor,
    };
    let descriptor = CallableDescriptor::resolved(
        runmat_types::CallableIdentity::DynamicName(runmat_types::SymbolName("log".into())),
        Vec::new(),
        1,
        runmat_types::CallableFallbackPolicy::RuntimeNameResolution,
        CallableCallKind::Direct,
    )
    .with_retained_arguments(unqualified)
    .unwrap();
    let outcome = futures::executor::block_on(execute_retained_callable_for_statement_in_context(
        &runtime, descriptor,
    ))
    .unwrap();
    assert!(
        outcome.is_none(),
        "an unqualified declared log has no result"
    );
    let explicit =
        futures::executor::block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
            &runtime,
            "matlab.unittest.TestCase.log",
            &[
                crate::testing::test_case_object("selected", false),
                runmat_value::Value::string("must not record"),
            ],
            1,
        ))
        .expect_err("an explicit result is invalid for log");
    assert_eq!(
        explicit.identifier(),
        Some("RunMat:Testing:TooManyLogOutputs")
    );
    let commands = guard.handle().commands();
    assert_eq!(commands.len(), 3);
    assert!(matches!(
        commands.get(1),
        Some(TestCommand::RecordDiagnostic { diagnostic }) if diagnostic.message == "selected log"
    ));
    assert!(matches!(
        commands.get(2),
        Some(TestCommand::RecordDiagnostic { diagnostic }) if diagnostic.message == "unqualified log"
    ));

    drop(guard);
    assert!(active_test_context().is_none());
}
