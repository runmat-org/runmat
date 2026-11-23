use std::collections::BTreeSet;
use std::{future::Future, pin::Pin};

use serde::{Deserialize, Serialize};

use crate::context::{TestCommand, TestExecutionContext};
use crate::descriptor::{FixtureScope, ProcedureDescriptor};
use crate::event::{EventSink, RedactionPolicy, SequencedEventSink, TestEventPayload};
use crate::executor::{ExecutionFault, ExecutionRequest, ExecutionResponse, TestExecutor};
use crate::result::{Artifact, AttemptResult, Diagnostic, DiagnosticSeverity};

use super::{
    state::LifecycleState, CancellationProbe, ExecutionPhase, FixtureScopeKey, LifecycleOutcome,
    LifecycleStep, RegisteredTeardown,
};

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LifecycleCase {
    pub context: TestExecutionContext,
    #[serde(default)]
    pub setups: Vec<LifecycleStep>,
    pub body: ProcedureDescriptor,
    #[serde(default)]
    pub declared_teardowns: Vec<LifecycleStep>,
}

pub struct LifecycleEngine {
    redaction: RedactionPolicy,
}

/// Local runner hook around one Test method lifecycle. This port never leaves
/// the scheduler or the selected invocation. The supplied method operation is
/// linear and borrows the very same case state, executor, and event sink.
pub trait RunTestMethodHook {
    fn run<'a>(
        &'a mut self,
        context: &'a TestExecutionContext,
        method: TestMethodContinuation<'a>,
    ) -> Pin<Box<dyn Future<Output = Result<(), ExecutionFault>> + 'a>>;
}

pub struct TestMethodContinuation<'a> {
    work: Pin<Box<dyn Future<Output = AttemptResult> + 'a>>,
}

impl TestMethodContinuation<'_> {
    /// Resumes the selected Test method's setup, body and teardown once, then
    /// exposes their settled attempt to the owning hook. Outer teardown and
    /// any later callback fault can still change the final published result.
    pub async fn execute(self) -> AttemptResult {
        self.work.await
    }
}

#[derive(Default)]
struct CaseProgress {
    state: LifecycleState,
    diagnostics: Vec<Diagnostic>,
    artifacts: Vec<Artifact>,
    output: String,
    dynamic_teardowns: Vec<RegisteredTeardown>,
    next_teardown_order: u64,
    active_scopes: Vec<FixtureScopeKey>,
    active_keys: BTreeSet<FixtureScopeKey>,
    executed: Vec<String>,
}

impl CaseProgress {
    fn admit_scope(&mut self, scope: &FixtureScopeKey) {
        if self.active_keys.insert(scope.clone()) {
            self.active_scopes.push(scope.clone());
        }
    }

    fn into_outcome(self, case: &LifecycleCase) -> LifecycleOutcome {
        LifecycleOutcome {
            attempt: AttemptResult {
                test_id: case.context.test_id.clone(),
                attempt: case.context.attempt,
                state: self.state.result,
                diagnostics: self.diagnostics,
                artifacts: self.artifacts,
                output: self.output,
                abort_run: self.state.abort_run,
            },
            executed_procedures: self.executed,
        }
    }
}

impl LifecycleEngine {
    pub fn new(redaction: RedactionPolicy) -> Self {
        Self { redaction }
    }

    pub async fn execute<E, S, C>(
        &self,
        case: &LifecycleCase,
        executor: &mut E,
        cancellation: &C,
        events: &mut SequencedEventSink<'_, S>,
    ) -> LifecycleOutcome
    where
        E: TestExecutor,
        S: EventSink,
        C: CancellationProbe,
    {
        self.execute_with_run_test_method(case, executor, cancellation, events, None)
            .await
    }

    /// The standard lifecycle with an optional, invocation-local protected
    /// around-hook. Shared and class setup finish first, and surviving outer
    /// scopes always retire after the hook settles.
    pub async fn execute_with_run_test_method<E, S, C>(
        &self,
        case: &LifecycleCase,
        executor: &mut E,
        cancellation: &C,
        events: &mut SequencedEventSink<'_, S>,
        hook: Option<&mut dyn RunTestMethodHook>,
    ) -> LifecycleOutcome
    where
        E: TestExecutor,
        S: EventSink,
        C: CancellationProbe,
    {
        self.execute_selected(case, executor, cancellation, events, hook)
            .await
    }

    /// Execute one contiguous activation of the already constructed class.
    /// The caller keeps the exact selected receiver alive through this call.
    /// Class events are emitted once under the first case's original context;
    /// method events retain their own contexts and exact suite order.
    #[allow(clippy::too_many_arguments)]
    pub async fn execute_admitted_class_group<E, S, C>(
        &self,
        cases: &[LifecycleCase],
        executor: &mut E,
        cancellation: &C,
        events: &mut SequencedEventSink<'_, S>,
        class_scope: &FixtureScopeKey,
        admission: Result<(), ExecutionFault>,
        mut observe: impl FnMut(&TestExecutionContext, bool),
    ) -> Result<Vec<LifecycleOutcome>, crate::TestDomainError>
    where
        E: TestExecutor,
        S: EventSink,
        C: CancellationProbe,
    {
        let Some(first) = cases.first() else {
            return Ok(Vec::new());
        };
        let class_steps = |steps: &[LifecycleStep]| {
            steps
                .iter()
                .filter(|step| step.scope == *class_scope)
                .cloned()
                .collect::<Vec<_>>()
        };
        let class_setups = class_steps(&first.setups);
        let class_teardowns = class_steps(&first.declared_teardowns);
        let mut selected_attempts = BTreeSet::new();
        if class_scope.scope != FixtureScope::Class
            || cases.iter().any(|case| {
                case.context.run_id != first.context.run_id
                    || case.context.attempt == 0
                    || !selected_attempts.insert((&case.context.test_id, case.context.attempt))
                    || case
                        .setups
                        .iter()
                        .chain(&case.declared_teardowns)
                        .any(|step| {
                            step.scope != *class_scope && step.scope.scope != FixtureScope::Test
                        })
                    || class_steps(&case.setups) != class_setups
                    || class_steps(&case.declared_teardowns) != class_teardowns
            })
        {
            return Err(crate::TestDomainError::InvalidField {
                field: "class fixture group",
                reason: "class steps do not match the selected class scope".into(),
            });
        }
        let mut class = CaseProgress::default();
        observe(&first.context, true);
        emit_started(first, events);
        match admission {
            Ok(()) => {
                class.admit_scope(class_scope);
                self.execute_setups(
                    first,
                    &class_setups,
                    executor,
                    cancellation,
                    events,
                    &mut class,
                )
                .await;
            }
            Err(fault) => {
                let sequence = events.next_sequence();
                let allow_original = self.record_fault(
                    first,
                    ExecutionPhase::ClassSetup,
                    Some(class_scope),
                    fault,
                    &mut class.state,
                    &mut class.diagnostics,
                    events,
                );
                executor.observe_fault_event(sequence, allow_original);
            }
        }

        let mut methods = Vec::with_capacity(cases.len());
        let mut method_requested_abort = false;
        for (index, case) in cases.iter().enumerate() {
            if index != 0 {
                observe(&case.context, true);
                emit_started(case, events);
            }
            let mut method = CaseProgress {
                state: class.state.method_after_class_setup(),
                ..Default::default()
            };
            if index == 0 {
                method.diagnostics = std::mem::take(&mut class.diagnostics);
                method.artifacts = std::mem::take(&mut class.artifacts);
                method.output = std::mem::take(&mut class.output);
                method.executed = std::mem::take(&mut class.executed);
            }
            if !method.state.abort_test && (method_requested_abort || cancellation.is_cancelled()) {
                let reason = if method_requested_abort {
                    "an earlier class method requested run abort"
                } else {
                    "cancelled before the selected test method"
                };
                self.record_fault(
                    case,
                    ExecutionPhase::TestBody,
                    None,
                    ExecutionFault::Cancelled(reason.into()),
                    &mut method.state,
                    &mut method.diagnostics,
                    events,
                );
            } else if !method.state.abort_test {
                let test_scope = FixtureScopeKey {
                    scope: FixtureScope::Test,
                    identity: case.context.test_id.as_str().to_owned(),
                };
                method.admit_scope(&test_scope);
                let method_setups = case
                    .setups
                    .iter()
                    .filter(|setup| setup.scope.scope == FixtureScope::Test)
                    .cloned()
                    .collect::<Vec<_>>();
                self.execute_setups(
                    case,
                    &method_setups,
                    executor,
                    cancellation,
                    events,
                    &mut method,
                )
                .await;
                self.execute_body(
                    case,
                    &test_scope,
                    executor,
                    cancellation,
                    events,
                    &mut method,
                )
                .await;
                self.execute_teardowns(case, executor, events, &mut method, |scope| {
                    scope == FixtureScope::Test
                })
                .await;
            }
            observe(&case.context, false);
            method_requested_abort |= method.state.abort_run && !class.state.abort_run;
            methods.push(method);
        }

        observe(&first.context, true);
        self.execute_teardowns(first, executor, events, &mut class, |scope| {
            scope == FixtureScope::Class
        })
        .await;
        observe(&first.context, false);
        let mut first_class = Some(class.into_outcome(first));
        let class_result = first_class.as_ref().expect("settled class");
        let class_terminal = class_result.attempt.state;
        let class_abort_run = class_result.attempt.abort_run;
        let mut settled = Vec::with_capacity(methods.len());
        for (case, mut method) in cases.iter().zip(methods) {
            method.state.merge_class_state(&LifecycleState {
                result: class_terminal,
                abort_run: class_abort_run,
                ..Default::default()
            });
            let mut outcome = method.into_outcome(case);
            if let Some(class) = first_class.take() {
                // Physical class output, artifacts and fault events each
                // have one owner. Sibling method statuses reflect the class
                // fault without manufacturing extra procedure executions.
                outcome
                    .attempt
                    .diagnostics
                    .extend(class.attempt.diagnostics);
                outcome.attempt.artifacts.extend(class.attempt.artifacts);
                let available = self
                    .redaction
                    .max_text_bytes
                    .saturating_sub(outcome.attempt.output.len());
                let mut end = class.attempt.output.len().min(available);
                while !class.attempt.output.is_char_boundary(end) {
                    end -= 1;
                }
                outcome
                    .attempt
                    .output
                    .push_str(&class.attempt.output[..end]);
                outcome
                    .executed_procedures
                    .extend(class.executed_procedures);
            }
            events.emit(TestEventPayload::TestFinished {
                result: outcome.attempt.clone(),
            });
            settled.push(outcome);
        }
        Ok(settled)
    }

    async fn execute_selected<E, S, C>(
        &self,
        case: &LifecycleCase,
        executor: &mut E,
        cancellation: &C,
        events: &mut SequencedEventSink<'_, S>,
        hook: Option<&mut dyn RunTestMethodHook>,
    ) -> LifecycleOutcome
    where
        E: TestExecutor,
        S: EventSink,
        C: CancellationProbe,
    {
        let test_scope = FixtureScopeKey {
            scope: FixtureScope::Test,
            identity: case.context.test_id.as_str().to_owned(),
        };
        let mut progress = CaseProgress::default();
        emit_started(case, events);

        if let Some(hook) = hook {
            let first_method_setup = case
                .setups
                .iter()
                .position(|step| step.scope.scope == FixtureScope::Test)
                .unwrap_or(case.setups.len());
            let (outer, method_setups) = case.setups.split_at(first_method_setup);
            if method_setups
                .iter()
                .any(|step| step.scope.scope != FixtureScope::Test)
            {
                self.record_fault(
                    case,
                    ExecutionPhase::TestSetup,
                    None,
                    ExecutionFault::Uncaught(
                        "Test method setup must follow outer fixture setup".into(),
                    ),
                    &mut progress.state,
                    &mut progress.diagnostics,
                    events,
                );
            } else {
                self.execute_setups(case, outer, executor, cancellation, events, &mut progress)
                    .await;
                if !progress.state.abort_test && cancellation.is_cancelled() {
                    self.record_fault(
                        case,
                        ExecutionPhase::TestBody,
                        None,
                        ExecutionFault::Cancelled("cancelled before test method hook".into()),
                        &mut progress.state,
                        &mut progress.diagnostics,
                        events,
                    );
                }
                if !progress.state.abort_test {
                    let mut completed = false;
                    let method = TestMethodContinuation {
                        work: Box::pin(async {
                            progress.admit_scope(&test_scope);
                            self.execute_setups(
                                case,
                                method_setups,
                                executor,
                                cancellation,
                                events,
                                &mut progress,
                            )
                            .await;
                            self.execute_body(
                                case,
                                &test_scope,
                                executor,
                                cancellation,
                                events,
                                &mut progress,
                            )
                            .await;
                            self.execute_teardowns(
                                case,
                                executor,
                                events,
                                &mut progress,
                                |scope| scope == FixtureScope::Test,
                            )
                            .await;
                            completed = true;
                            AttemptResult {
                                test_id: case.context.test_id.clone(),
                                attempt: case.context.attempt,
                                state: progress.state.result,
                                diagnostics: progress.diagnostics.clone(),
                                artifacts: progress.artifacts.clone(),
                                output: progress.output.clone(),
                                abort_run: progress.state.abort_run,
                            }
                        }),
                    };
                    let failure = match hook.run(&case.context, method).await {
                        Ok(()) if completed => None,
                        Ok(()) => Some(ExecutionFault::Uncaught(
                            "TestRunnerPlugin.runTest returned before its superclass completed"
                                .into(),
                        )),
                        Err(fault) => Some(fault),
                    };
                    if let Some(fault) = failure {
                        self.record_fault(
                            case,
                            ExecutionPhase::TestBody,
                            None,
                            fault,
                            &mut progress.state,
                            &mut progress.diagnostics,
                            events,
                        );
                    }
                }
            }
        } else {
            progress.admit_scope(&test_scope);
            self.execute_setups(
                case,
                &case.setups,
                executor,
                cancellation,
                events,
                &mut progress,
            )
            .await;
            self.execute_body(
                case,
                &test_scope,
                executor,
                cancellation,
                events,
                &mut progress,
            )
            .await;
        }
        // The method scope removed only the Test scopes it actually retired.
        // If the hook never resumed, still release any registered cleanup and
        // the previously admitted outer scopes using the existing ordering.
        self.execute_teardowns(case, executor, events, &mut progress, |_| true)
            .await;

        let outcome = progress.into_outcome(case);
        events.emit(TestEventPayload::TestFinished {
            result: outcome.attempt.clone(),
        });
        outcome
    }

    async fn execute_setups<E: TestExecutor, S: EventSink, C: CancellationProbe>(
        &self,
        case: &LifecycleCase,
        setups: &[LifecycleStep],
        executor: &mut E,
        cancellation: &C,
        events: &mut SequencedEventSink<'_, S>,
        progress: &mut CaseProgress,
    ) {
        for step in setups {
            if cancellation.is_cancelled() {
                self.record_fault(
                    case,
                    setup_phase(step.scope.scope),
                    None,
                    ExecutionFault::Cancelled("cancelled before setup invocation".into()),
                    &mut progress.state,
                    &mut progress.diagnostics,
                    events,
                );
                break;
            }
            progress.admit_scope(&step.scope);
            self.invoke_step(
                case,
                setup_phase(step.scope.scope),
                &step.scope,
                &step.procedure,
                executor,
                events,
                progress,
            )
            .await;
            if progress.state.abort_test {
                break;
            }
        }
    }

    async fn execute_body<E: TestExecutor, S: EventSink, C: CancellationProbe>(
        &self,
        case: &LifecycleCase,
        scope: &FixtureScopeKey,
        executor: &mut E,
        cancellation: &C,
        events: &mut SequencedEventSink<'_, S>,
        progress: &mut CaseProgress,
    ) {
        if !progress.state.abort_test {
            if cancellation.is_cancelled() {
                self.record_fault(
                    case,
                    ExecutionPhase::TestBody,
                    None,
                    ExecutionFault::Cancelled("cancelled before test body".into()),
                    &mut progress.state,
                    &mut progress.diagnostics,
                    events,
                );
            } else {
                self.invoke_step(
                    case,
                    ExecutionPhase::TestBody,
                    scope,
                    &case.body,
                    executor,
                    events,
                    progress,
                )
                .await;
            }
        }
    }

    async fn execute_teardowns<E: TestExecutor, S: EventSink>(
        &self,
        case: &LifecycleCase,
        executor: &mut E,
        events: &mut SequencedEventSink<'_, S>,
        progress: &mut CaseProgress,
        mut select: impl FnMut(FixtureScope) -> bool,
    ) {
        let scopes = std::mem::take(&mut progress.active_scopes);
        let (mut retiring, remaining): (Vec<_>, Vec<_>) =
            scopes.into_iter().partition(|scope| select(scope.scope));
        progress.active_scopes = remaining;
        retiring.sort_by_key(|scope| scope.scope);
        for scope in retiring.iter().rev() {
            while let Some(index) = progress
                .dynamic_teardowns
                .iter()
                .enumerate()
                .filter(|(_, teardown)| teardown.scope == *scope)
                .max_by_key(|(_, teardown)| teardown.registration_order)
                .map(|(index, _)| index)
            {
                let teardown = progress.dynamic_teardowns.remove(index);
                self.invoke_step(
                    case,
                    ExecutionPhase::DynamicTeardown,
                    &teardown.scope,
                    &teardown.procedure,
                    executor,
                    events,
                    progress,
                )
                .await;
            }
            for teardown in case
                .declared_teardowns
                .iter()
                .filter(|teardown| teardown.scope == *scope)
            {
                self.invoke_step(
                    case,
                    teardown_phase(scope.scope),
                    &teardown.scope,
                    &teardown.procedure,
                    executor,
                    events,
                    progress,
                )
                .await;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn invoke_step<E: TestExecutor, S: EventSink>(
        &self,
        case: &LifecycleCase,
        phase: ExecutionPhase,
        scope: &FixtureScopeKey,
        procedure: &ProcedureDescriptor,
        executor: &mut E,
        events: &mut SequencedEventSink<'_, S>,
        progress: &mut CaseProgress,
    ) {
        self.invoke(
            case,
            phase,
            scope,
            procedure,
            executor,
            events,
            &mut progress.state,
            &mut progress.diagnostics,
            &mut progress.artifacts,
            &mut progress.output,
            &mut progress.dynamic_teardowns,
            &mut progress.next_teardown_order,
            &mut progress.executed,
        )
        .await;
    }

    #[allow(clippy::too_many_arguments)]
    async fn invoke<E: TestExecutor, S: EventSink>(
        &self,
        case: &LifecycleCase,
        phase: ExecutionPhase,
        scope: &FixtureScopeKey,
        procedure: &ProcedureDescriptor,
        executor: &mut E,
        events: &mut SequencedEventSink<'_, S>,
        state: &mut LifecycleState,
        diagnostics: &mut Vec<Diagnostic>,
        artifacts: &mut Vec<Artifact>,
        output: &mut String,
        dynamic_teardowns: &mut Vec<RegisteredTeardown>,
        next_teardown_order: &mut u64,
        executed: &mut Vec<String>,
    ) -> bool {
        let procedure_identity = procedure.semantic_path.clone();
        events.emit(TestEventPayload::PhaseStarted {
            test_id: case.context.test_id.clone(),
            attempt: case.context.attempt,
            phase,
            procedure: procedure_identity.clone(),
        });
        executed.push(procedure_identity.clone());
        let request = ExecutionRequest {
            context: case.context.clone(),
            phase,
            scope: scope.clone(),
            procedure: procedure.clone(),
        };
        let response = executor.execute(&request).await;
        let completed = match response {
            Ok(response) => {
                self.apply_response(
                    case,
                    phase,
                    scope,
                    response,
                    events,
                    state,
                    diagnostics,
                    artifacts,
                    output,
                    dynamic_teardowns,
                    next_teardown_order,
                );
                true
            }
            Err(failure) => {
                self.apply_response(
                    case,
                    phase,
                    scope,
                    failure.partial,
                    events,
                    state,
                    diagnostics,
                    artifacts,
                    output,
                    dynamic_teardowns,
                    next_teardown_order,
                );
                let sequence = events.next_sequence();
                let allow_original = self.record_fault(
                    case,
                    phase,
                    Some(scope),
                    failure.fault,
                    state,
                    diagnostics,
                    events,
                );
                executor.observe_fault_event(sequence, allow_original);
                false
            }
        };
        events.emit(TestEventPayload::PhaseFinished {
            test_id: case.context.test_id.clone(),
            attempt: case.context.attempt,
            phase,
            procedure: procedure_identity,
        });
        completed
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_response<S: EventSink>(
        &self,
        case: &LifecycleCase,
        phase: ExecutionPhase,
        scope: &FixtureScopeKey,
        response: ExecutionResponse,
        events: &mut SequencedEventSink<'_, S>,
        state: &mut LifecycleState,
        diagnostics: &mut Vec<Diagnostic>,
        artifacts: &mut Vec<Artifact>,
        output: &mut String,
        dynamic_teardowns: &mut Vec<RegisteredTeardown>,
        next_teardown_order: &mut u64,
    ) {
        if !response.output.is_empty() {
            let remaining = self.redaction.max_text_bytes.saturating_sub(output.len());
            let redacted = self
                .redaction
                .redact_with_limit(&response.output, remaining);
            output.push_str(&redacted.text);
            events.emit(TestEventPayload::Output {
                test_id: case.context.test_id.clone(),
                attempt: case.context.attempt,
                text: redacted.text,
                truncated: redacted.truncated,
            });
        }
        for command in response.commands {
            match command {
                TestCommand::AddTeardown {
                    scope: teardown_scope,
                    procedure,
                } => {
                    if phase.is_teardown() {
                        self.record_fault(
                            case,
                            phase,
                            Some(scope),
                            ExecutionFault::Uncaught(
                                "addTeardown cannot be registered from a teardown phase".into(),
                            ),
                            state,
                            diagnostics,
                            events,
                        );
                    } else {
                        dynamic_teardowns.push(RegisteredTeardown {
                            scope: teardown_scope,
                            procedure,
                            registration_order: *next_teardown_order,
                        });
                        *next_teardown_order += 1;
                    }
                }
                TestCommand::Qualify {
                    qualification,
                    mut diagnostic,
                } => {
                    diagnostic.phase = phase;
                    state.apply_qualification(qualification);
                    let (callbacks, receipts) = diagnostic.take_failure_callback_results();
                    state.failure_diagnostics.append(
                        scope,
                        qualification == super::QualificationKind::AssumptionFailed,
                        &mut diagnostic,
                        &self.redaction,
                        callbacks,
                        receipts,
                    );
                    diagnostics.push(diagnostic.clone());
                    events.emit(TestEventPayload::Qualification {
                        test_id: case.context.test_id.clone(),
                        attempt: case.context.attempt,
                        kind: qualification,
                        diagnostic,
                    });
                }
                TestCommand::RecordDiagnostic { mut diagnostic } => {
                    diagnostic.phase = phase;
                    diagnostics.push(diagnostic.clone());
                    events.emit(TestEventPayload::Diagnostic {
                        test_id: case.context.test_id.clone(),
                        attempt: case.context.attempt,
                        diagnostic,
                    });
                }
                TestCommand::RegisterFailureText {
                    messages,
                    include_assumptions,
                } => {
                    if let Err(error) = state.failure_diagnostics.register(
                        scope.clone(),
                        messages,
                        include_assumptions,
                        &self.redaction,
                    ) {
                        self.record_fault(
                            case,
                            phase,
                            Some(scope),
                            ExecutionFault::Uncaught(error.into()),
                            state,
                            diagnostics,
                            events,
                        );
                    }
                }
                TestCommand::RegisterFailureCallback {
                    id,
                    include_assumptions,
                } => {
                    if let Err(error) = state.failure_diagnostics.register_callback(
                        scope.clone(),
                        id,
                        include_assumptions,
                    ) {
                        self.record_fault(
                            case,
                            phase,
                            Some(scope),
                            ExecutionFault::Uncaught(error.into()),
                            state,
                            diagnostics,
                            events,
                        );
                    }
                }
                TestCommand::UncaughtFailureCallbacks {
                    results,
                    artifact_receipts,
                } => {
                    state
                        .failure_diagnostics
                        .set_uncaught_callbacks(results, artifact_receipts);
                }
                TestCommand::AttachArtifact { artifact } => {
                    artifacts.push(artifact.clone());
                    events.emit(TestEventPayload::Artifact {
                        test_id: case.context.test_id.clone(),
                        attempt: case.context.attempt,
                        artifact,
                    });
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_fault<S: EventSink>(
        &self,
        case: &LifecycleCase,
        phase: ExecutionPhase,
        scope: Option<&FixtureScopeKey>,
        fault: ExecutionFault,
        state: &mut LifecycleState,
        diagnostics: &mut Vec<Diagnostic>,
        events: &mut SequencedEventSink<'_, S>,
    ) -> bool {
        let (identifier, message) = match &fault {
            ExecutionFault::Uncaught(message) => ("runmat:test:UncaughtError", message),
            ExecutionFault::TimedOut(message) => ("runmat:test:Timeout", message),
            ExecutionFault::Cancelled(message) => ("runmat:test:Cancelled", message),
            ExecutionFault::WorkerCrashed(message) => ("runmat:test:WorkerCrash", message),
        };
        state.apply_fault(&fault);
        let redacted = self.redaction.redact(message);
        let allow_original = !redacted.truncated && self.redaction.allows_local_original();
        let mut diagnostic = Diagnostic {
            identifier: identifier.into(),
            message: redacted.text,
            severity: if matches!(fault, ExecutionFault::Cancelled(_)) {
                DiagnosticSeverity::Information
            } else {
                DiagnosticSeverity::Error
            },
            phase,
            source: None,
            details: Vec::new(),
        };
        let (callbacks, receipts) = state.failure_diagnostics.take_uncaught_callbacks();
        if let Some(scope) = scope.filter(|_| matches!(fault, ExecutionFault::Uncaught(_))) {
            state.failure_diagnostics.append(
                scope,
                false,
                &mut diagnostic,
                &self.redaction,
                callbacks,
                receipts,
            );
        }
        diagnostics.push(diagnostic.clone());
        events.emit(TestEventPayload::Diagnostic {
            test_id: case.context.test_id.clone(),
            attempt: case.context.attempt,
            diagnostic,
        });
        allow_original
    }
}

fn emit_started<S: EventSink>(case: &LifecycleCase, events: &mut SequencedEventSink<'_, S>) {
    events.emit(TestEventPayload::TestStarted {
        test_id: case.context.test_id.clone(),
        attempt: case.context.attempt,
    });
}

fn setup_phase(scope: FixtureScope) -> ExecutionPhase {
    match scope {
        FixtureScope::Run => ExecutionPhase::RunSetup,
        FixtureScope::Suite => ExecutionPhase::SuiteSetup,
        FixtureScope::Class => ExecutionPhase::ClassSetup,
        FixtureScope::Test => ExecutionPhase::TestSetup,
    }
}

fn teardown_phase(scope: FixtureScope) -> ExecutionPhase {
    match scope {
        FixtureScope::Run => ExecutionPhase::RunTeardown,
        FixtureScope::Suite => ExecutionPhase::SuiteTeardown,
        FixtureScope::Class => ExecutionPhase::ClassTeardown,
        FixtureScope::Test => ExecutionPhase::TestTeardown,
    }
}
