mod common;

use std::{future::Future, pin::Pin};

use common::{execute, lifecycle_case, procedure, scope, step, FakeExecutor};
use runmat_test::context::{TestCommand, TestExecutionContext};
use runmat_test::descriptor::FixtureScope;
use runmat_test::event::{RedactionPolicy, SequencedEventSink, TestEventPayload};
use runmat_test::executor::{ExecutionFailure, ExecutionFault, ExecutionResponse};
use runmat_test::lifecycle::{
    CancellationProbe, FixtureScopeKey, LifecycleEngine, NeverCancelled, QualificationKind,
    RunTestMethodHook, TestMethodContinuation,
};
use runmat_test::result::{Diagnostic, DiagnosticSeverity, ResultState, TerminalDisposition};

#[test]
fn successful_case_runs_dynamic_lifo_before_declared_teardowns() {
    let class_scope = scope(FixtureScope::Class, "class");
    let test_scope = scope(FixtureScope::Test, "test");
    let response = ExecutionResponse {
        commands: vec![
            TestCommand::AddTeardown {
                scope: test_scope.clone(),
                procedure: procedure("dynamic-1"),
            },
            TestCommand::AddTeardown {
                scope: test_scope.clone(),
                procedure: procedure("dynamic-2"),
            },
        ],
        output: "visible secret".into(),
    };
    let case = lifecycle_case(
        vec![
            step(class_scope.clone(), "class-setup"),
            step(test_scope.clone(), "test-setup"),
        ],
        "body",
        vec![
            step(test_scope, "test-teardown"),
            step(class_scope, "class-teardown"),
        ],
    );
    let mut executor = FakeExecutor::default().responding("body", Ok(response.clone()));
    let (outcome, events) = execute(&case, &mut executor);

    assert_eq!(
        executor.calls,
        [
            "class-setup",
            "test-setup",
            "body",
            "dynamic-2",
            "dynamic-1",
            "test-teardown",
            "class-teardown"
        ]
    );
    assert_eq!(outcome.attempt.state, ResultState::PASSED);
    assert_eq!(outcome.attempt.output, "visible [REDACTED]");
    assert!(events
        .windows(2)
        .all(|pair| pair[1].sequence == pair[0].sequence + 1));

    // Drive the same fixture through the timer-free scheduler port. An
    // override error after delegation must retain the actual test attempt and
    // execute its method/outer cleanup once. A skipped delegation must not
    // run any class instance or its teardown.
    struct Around<'a> {
        expected: &'a TestExecutionContext,
        delegates: bool,
    }
    impl RunTestMethodHook for Around<'_> {
        fn run<'a>(
            &'a mut self,
            context: &'a TestExecutionContext,
            method: TestMethodContinuation<'a>,
        ) -> Pin<Box<dyn Future<Output = Result<(), ExecutionFault>> + 'a>> {
            assert_eq!(context, self.expected);
            Box::pin(async move {
                if self.delegates {
                    let result = method.execute().await;
                    assert_eq!(&result.test_id, &context.test_id);
                    assert_eq!(result.attempt, context.attempt);
                    assert_eq!(result.state, ResultState::PASSED);
                    assert_eq!(result.output, "visible [REDACTED]");
                    Err(ExecutionFault::Uncaught(
                        "override failed after super".into(),
                    ))
                } else {
                    Ok(())
                }
            })
        }
    }
    for delegates in [false, true] {
        let mut hook = Around {
            expected: &case.context,
            delegates,
        };
        let mut hooked_executor = FakeExecutor::default().responding("body", Ok(response.clone()));
        let existing_engine = LifecycleEngine::new(RedactionPolicy::new(["secret".into()], 1024));
        let mut events = Vec::new();
        let mut events = SequencedEventSink::new(case.context.run_id.clone(), &mut events);
        let hooked = futures::executor::block_on(existing_engine.execute_with_run_test_method(
            &case,
            &mut hooked_executor,
            &NeverCancelled,
            &mut events,
            Some(&mut hook),
        ));
        assert_eq!(&hooked.attempt.test_id, &case.context.test_id);
        assert_eq!(hooked.attempt.attempt, case.context.attempt);
        assert!(hooked.attempt.state.failed);
        assert!(hooked.attempt.state.incomplete);
        let failure = if delegates {
            assert_eq!(hooked_executor.calls, executor.calls);
            assert_eq!(hooked.attempt.output, outcome.attempt.output);
            "override failed after super"
        } else {
            assert_eq!(hooked_executor.calls, ["class-setup", "class-teardown"]);
            assert!(hooked.attempt.output.is_empty());
            "TestRunnerPlugin.runTest returned before its superclass completed"
        };
        assert!(hooked
            .attempt
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.message == failure));
    }
}

#[test]
fn equal_level_fixture_scopes_unwind_by_activation_order_with_exact_scope_context() {
    let outer = FixtureScopeKey {
        scope: FixtureScope::Test,
        identity: "z-outer".into(),
    };
    let inner = FixtureScopeKey {
        scope: FixtureScope::Test,
        identity: "a-inner".into(),
    };
    let case = lifecycle_case(
        vec![
            step(outer.clone(), "outer-setup"),
            step(inner.clone(), "inner-setup"),
        ],
        "body",
        vec![
            step(inner.clone(), "inner-teardown"),
            step(outer.clone(), "outer-teardown"),
        ],
    );
    let mut executor = FakeExecutor::default().responding(
        "inner-setup",
        Ok(ExecutionResponse {
            commands: vec![TestCommand::AddTeardown {
                scope: inner.clone(),
                procedure: procedure("inner-dynamic"),
            }],
            output: String::new(),
        }),
    );
    let (outcome, _) = execute(&case, &mut executor);

    assert_eq!(
        executor.calls,
        [
            "outer-setup",
            "inner-setup",
            "body",
            "inner-dynamic",
            "inner-teardown",
            "outer-teardown"
        ]
    );
    assert_eq!(
        executor.scopes,
        [
            outer.clone(),
            inner.clone(),
            FixtureScopeKey {
                scope: FixtureScope::Test,
                identity: case.context.test_id.as_str().to_owned(),
            },
            inner.clone(),
            inner,
            outer,
        ]
    );
    assert_eq!(outcome.attempt.state, ResultState::PASSED);
}

#[test]
fn setup_failure_skips_body_but_runs_current_and_outer_teardown() {
    let class_scope = scope(FixtureScope::Class, "class");
    let test_scope = scope(FixtureScope::Test, "test");
    let case = lifecycle_case(
        vec![
            step(class_scope.clone(), "class-setup"),
            step(test_scope.clone(), "test-setup"),
        ],
        "body",
        vec![
            step(test_scope, "test-teardown"),
            step(class_scope, "class-teardown"),
        ],
    );
    let mut executor = FakeExecutor::default().responding(
        "test-setup",
        Err(ExecutionFailure {
            fault: ExecutionFault::Uncaught("setup failed".into()),
            partial: ExecutionResponse {
                commands: vec![
                    TestCommand::AddTeardown {
                        scope: test_scope_for_failure(),
                        procedure: procedure("partial-cleanup"),
                    },
                    TestCommand::RegisterFailureText {
                        messages: vec!["registered context".into()],
                        include_assumptions: false,
                    },
                    TestCommand::RegisterFailureCallback {
                        id: 12,
                        include_assumptions: false,
                    },
                    TestCommand::UncaughtFailureCallbacks {
                        results: vec![(12, "artifact was saved".into())],
                        artifact_receipts: vec![
                            (12, "exact-local-receipt".into()),
                            (40, "unregistered-receipt".into()),
                        ],
                    },
                ],
                output: String::new(),
            },
        }),
    );
    let (outcome, _) = execute(&case, &mut executor);

    assert_eq!(
        executor.calls,
        [
            "class-setup",
            "test-setup",
            "partial-cleanup",
            "test-teardown",
            "class-teardown"
        ]
    );
    assert_eq!(
        outcome.attempt.state,
        ResultState {
            failed: true,
            incomplete: true,
            disposition: TerminalDisposition::Failed,
        }
    );
    let fault = outcome
        .attempt
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.identifier == "runmat:test:UncaughtError")
        .expect("original fault survives the diagnostic");
    assert_eq!(fault.message, "setup failed");
    assert_eq!(
        fault.failure_diagnostics().collect::<Vec<_>>(),
        ["registered context", "artifact was saved"],
    );
    assert_eq!(fault.additional_artifact_receipt(0), None);
    assert_eq!(
        fault.additional_artifact_receipt(1),
        Some("exact-local-receipt")
    );
    assert_eq!(fault.additional_artifact_receipt(2), None);
    assert!(fault.additional_visible_details().next().is_none());
}

fn test_scope_for_failure() -> runmat_test::lifecycle::FixtureScopeKey {
    scope(FixtureScope::Test, "test")
}

#[test]
fn verification_records_failure_without_aborting_later_phases() {
    let test_scope = scope(FixtureScope::Test, "test");
    let case = lifecycle_case(
        vec![step(test_scope.clone(), "setup")],
        "body",
        vec![step(test_scope, "teardown")],
    );
    let mut executor = FakeExecutor::default().responding(
        "setup",
        Ok(qualification(QualificationKind::VerificationFailed)),
    );
    let (outcome, _) = execute(&case, &mut executor);

    assert_eq!(executor.calls, ["setup", "body", "teardown"]);
    assert!(outcome.attempt.state.failed);
    assert!(!outcome.attempt.state.incomplete);
}

#[test]
fn class_cleanup_failure_settles_every_selected_method_after_cleanup() {
    let class = scope(FixtureScope::Class, "selected-class");
    let first = lifecycle_case(
        vec![step(class.clone(), "class-setup")],
        "first",
        vec![step(class.clone(), "class-teardown")],
    );
    let mut second = first.clone();
    second.context.attempt += 1;
    second.body = procedure("second");
    let cases = [first, second];
    let mut executor = FakeExecutor::default().faulting(
        "class-teardown",
        ExecutionFault::Uncaught("selected class cleanup failed".into()),
    );
    let engine = LifecycleEngine::new(RedactionPolicy::new(Vec::<String>::new(), 1024));
    let mut events = Vec::new();
    let mut sink = SequencedEventSink::new(cases[0].context.run_id.clone(), &mut events);
    let outcomes = futures::executor::block_on(engine.execute_admitted_class_group(
        &cases,
        &mut executor,
        &NeverCancelled,
        &mut sink,
        &class,
        Ok(()),
        |_, _| {},
    ))
    .unwrap();
    assert_eq!(
        executor.calls,
        ["class-setup", "first", "second", "class-teardown"]
    );
    assert_eq!(outcomes.len(), 2);
    assert!(outcomes.iter().all(|outcome| outcome.attempt.state.failed));
    assert!(outcomes
        .iter()
        .all(|outcome| outcome.attempt.state.incomplete));
    assert_eq!(outcomes[0].attempt.diagnostics.len(), 1);
    assert!(outcomes[1].attempt.diagnostics.is_empty());
    for (event, case) in events[events.len() - 2..].iter().zip(&cases) {
        assert!(matches!(
            &event.payload,
            TestEventPayload::TestFinished { result } if result.attempt == case.context.attempt
        ));
    }

    let mut executor = FakeExecutor::default().responding(
        "first",
        Ok(qualification(QualificationKind::FatalAssertionFailed)),
    );
    let mut events = Vec::new();
    let mut sink = SequencedEventSink::new(cases[0].context.run_id.clone(), &mut events);
    let aborted = futures::executor::block_on(engine.execute_admitted_class_group(
        &cases,
        &mut executor,
        &NeverCancelled,
        &mut sink,
        &class,
        Ok(()),
        |_, _| {},
    ))
    .unwrap();
    assert_eq!(executor.calls, ["class-setup", "first", "class-teardown"]);
    assert_eq!(aborted.len(), 2);
    assert!(aborted[0].attempt.abort_run);
    assert_eq!(aborted[1].attempt.attempt, cases[1].context.attempt);
    assert_eq!(
        aborted[1].attempt.state.disposition,
        TerminalDisposition::Cancelled
    );
}

#[test]
fn teardown_fault_does_not_hide_primary_timeout_or_skip_outer_teardown() {
    let class_scope = scope(FixtureScope::Class, "class");
    let test_scope = scope(FixtureScope::Test, "test");
    let case = lifecycle_case(
        vec![
            step(class_scope.clone(), "class-setup"),
            step(test_scope.clone(), "test-setup"),
        ],
        "body",
        vec![
            step(test_scope, "test-teardown"),
            step(class_scope, "class-teardown"),
        ],
    );
    let mut executor = FakeExecutor::default()
        .faulting("body", ExecutionFault::TimedOut("deadline".into()))
        .faulting("test-teardown", ExecutionFault::Uncaught("cleanup".into()));
    let (outcome, _) = execute(&case, &mut executor);

    assert_eq!(
        executor.calls,
        [
            "class-setup",
            "test-setup",
            "body",
            "test-teardown",
            "class-teardown"
        ]
    );
    assert_eq!(
        outcome.attempt.state.disposition,
        TerminalDisposition::TimedOut
    );
    assert_eq!(outcome.attempt.diagnostics.len(), 2);
}

#[test]
fn cooperative_cancellation_skips_setup_and_body_but_runs_safe_test_teardown() {
    let test_scope = scope(FixtureScope::Test, "test");
    let case = lifecycle_case(
        vec![step(test_scope.clone(), "setup")],
        "body",
        vec![step(test_scope, "teardown")],
    );
    let mut executor = FakeExecutor::default();
    let mut events = Vec::new();
    let mut sink =
        runmat_test::event::SequencedEventSink::new(case.context.run_id.clone(), &mut events);
    let outcome = futures::executor::block_on(
        LifecycleEngine::new(runmat_test::event::RedactionPolicy::new(
            Vec::<String>::new(),
            1024,
        ))
        .execute(&case, &mut executor, &AlwaysCancelled, &mut sink),
    );

    assert_eq!(executor.calls, ["teardown"]);
    assert_eq!(
        outcome.attempt.state.disposition,
        TerminalDisposition::Cancelled
    );
    assert!(!outcome.attempt.state.failed);
    assert!(outcome.attempt.state.incomplete);
}

struct AlwaysCancelled;

impl CancellationProbe for AlwaysCancelled {
    fn is_cancelled(&self) -> bool {
        true
    }
}

fn qualification(kind: QualificationKind) -> ExecutionResponse {
    ExecutionResponse {
        commands: vec![TestCommand::Qualify {
            qualification: kind,
            diagnostic: Diagnostic {
                identifier: "qualification".into(),
                message: "failed".into(),
                severity: DiagnosticSeverity::Error,
                phase: runmat_test::lifecycle::ExecutionPhase::TestBody,
                source: None,
                details: Vec::new(),
            },
        }],
        output: String::new(),
    }
}
