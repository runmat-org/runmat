use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use runmat_runtime::execution::RootedValue;
use runmat_runtime::runtime_error::RuntimeErrorOwner;
use runmat_runtime::testing::{
    finish_failure_diagnostic_capture, install_test_context_in, ActiveTestContext,
    FailureCallbackRegistry, FailureDiagnosticAction, LocalDiagnostic, LocalTestArtifacts,
    RuntimeTeardownAction, RuntimeTeardownInvocation,
};
use runmat_test::context::TestCommand;
use runmat_test::descriptor::{
    FixtureDescriptor, FixtureScope, ParameterDescriptor, ProcedureDescriptor, ProcedureKind,
    SourceDescriptor,
};
use runmat_test::executor::{
    ExecutionFailure, ExecutionFault, ExecutionFuture, ExecutionRequest, ExecutionResponse,
    TestExecutor,
};
use runmat_test::identity::TestId;
use runmat_test::lifecycle::FixtureScopeKey;
use runmat_test::protocol::ProtocolLimits;

use crate::session::RetainedTestClassExecution;
use crate::{ExecutableUnit, InvocationControl, ProcedureInvocation, RunError, RunMatSession};

use super::source_catalog::TestSourceCatalog;

#[derive(Clone)]
struct RegisteredRuntimeTeardown {
    unit: ExecutableUnit,
    invocation: RuntimeTeardownInvocation,
}

#[allow(clippy::large_enum_variant)]
enum RetainedTestCallbackRoute {
    OwnedProcedure,
    Runtime {
        runtime: runmat_runtime::context::RuntimeContext,
        callable: runmat_runtime::call::descriptor::RepeatableCallable,
    },
}

enum TestProcedureInvocation<'a> {
    Ordinary(ProcedureInvocation),
    Class {
        selected: &'a RetainedTestClassExecution,
        receiver: &'a RootedValue,
        parameters: &'a [ParameterDescriptor],
    },
    ClassCallback {
        selected: &'a RetainedTestClassExecution,
        callback: RootedValue,
        arguments: runmat_runtime::call::BuiltinArguments,
    },
}

struct RetainedDiagnosticCallbacks {
    registry: FailureCallbackRegistry,
    units: BTreeMap<u64, ExecutableUnit>,
}

/// Core's adapter from the portable lifecycle protocol to exact RunMat
/// executable units. It owns no lifecycle policy: it only compiles, caches,
/// invokes, and translates runtime side effects into protocol responses.
pub struct CoreTestExecutor<'a> {
    session: &'a mut RunMatSession,
    catalog: TestSourceCatalog,
    parameters: BTreeMap<TestId, Vec<ParameterDescriptor>>,
    units: BTreeMap<String, ExecutableUnit>,
    runtime_teardowns: HashMap<String, RegisteredRuntimeTeardown>,
    control: InvocationControl,
    limits: ProtocolLimits,
    exceptions: Option<BTreeMap<u64, RuntimeErrorOwner>>,
    pending_exception: Option<RuntimeErrorOwner>,
    failure_callbacks: Option<RetainedDiagnosticCallbacks>,
    class_callbacks: Option<RetainedDiagnosticCallbacks>,
    class_scope: Option<FixtureScopeKey>,
    local_artifacts: Option<LocalTestArtifacts>,
    pub(super) stop_on_failure: bool,
    record_passing: bool,
    shared_fixture_receivers: Rc<[RootedValue]>,
    selected_class: Option<Box<RetainedTestClassExecution>>,
}

impl<'a> CoreTestExecutor<'a> {
    pub(super) fn new(
        session: &'a mut RunMatSession,
        catalog: TestSourceCatalog,
        parameters: BTreeMap<TestId, Vec<ParameterDescriptor>>,
        control: InvocationControl,
    ) -> Self {
        Self {
            session,
            catalog,
            parameters,
            units: BTreeMap::new(),
            runtime_teardowns: HashMap::new(),
            control,
            limits: ProtocolLimits::default(),
            exceptions: None,
            pending_exception: None,
            failure_callbacks: None,
            class_callbacks: None,
            class_scope: None,
            local_artifacts: None,
            stop_on_failure: false,
            record_passing: false,
            shared_fixture_receivers: Rc::default(),
            selected_class: None,
        }
    }

    pub(super) fn retain_exceptions(&mut self) {
        self.exceptions = Some(BTreeMap::new());
    }

    pub(super) fn enable_passing_diagnostics(&mut self) {
        self.record_passing = true;
    }

    pub(super) fn bind_local_artifacts(&mut self, artifacts: LocalTestArtifacts) {
        self.local_artifacts = Some(artifacts);
    }

    pub(super) fn bind_shared_fixture_receivers(&mut self, fixtures: Rc<[RootedValue]>) {
        self.shared_fixture_receivers = fixtures;
    }

    pub(super) async fn prepare_class_case(
        &mut self,
        class_source: Option<&SourceDescriptor>,
        scope: &FixtureScopeKey,
    ) -> Result<(), ExecutionFailure> {
        self.retire_class_case();
        let Some(class_source) = class_source else {
            return Ok(());
        };
        match self.construct_class_case(class_source).await {
            Ok(selected) => {
                self.selected_class = Some(Box::new(selected));
                self.class_scope = Some(scope.clone());
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    pub(super) fn retire_class_case(&mut self) {
        self.failure_callbacks = None;
        self.class_callbacks = None;
        self.class_scope = None;
        self.selected_class = None;
    }

    pub(super) fn order_class_fixtures(
        &self,
        fixtures: &mut [&FixtureDescriptor],
    ) -> Result<(), ExecutionFailure> {
        self.selected_class
            .as_ref()
            .ok_or_else(|| uncaught("class fixture ordering requires the admitted TestCase"))?
            .order_fixture_methods(fixtures)
            .map_err(run_error_failure)
    }

    async fn construct_class_case(
        &mut self,
        source: &SourceDescriptor,
    ) -> Result<RetainedTestClassExecution, ExecutionFailure> {
        let class = runmat_types::ClassIdentity::new(&source.semantic_path)
            .map_err(|source| uncaught(source.to_string()))?;
        let executable = self.catalog.executable_source(source).map_err(uncaught)?;
        let unit = self
            .session
            .compile_test_class_executable_unit(executable, source, self.catalog.snapshot(), &class)
            .await
            .map_err(run_error_failure)?;
        self.units
            .entry(format!(
                "{}:{}",
                source.owner_identity, source.relative_path
            ))
            .or_insert_with(|| unit.clone());
        self.session
            .construct_retained_test_class(unit, class, &self.control)
            .await
            .map_err(run_error_failure)
    }

    pub(super) fn take_exceptions(&mut self) -> BTreeMap<u64, RuntimeErrorOwner> {
        self.exceptions.take().unwrap_or_default()
    }

    fn failure_with_partial(
        &mut self,
        error: RunError,
        partial: ExecutionResponse,
    ) -> ExecutionFailure {
        let fault = classify_run_failure(&error);
        if self.exceptions.is_some() && matches!(fault, ExecutionFault::Uncaught(_)) {
            if let RunError::Runtime(error) = error {
                self.pending_exception = Some(RuntimeErrorOwner::new(error));
            }
        }
        ExecutionFailure { fault, partial }
    }

    pub(super) fn coverage_fragments(
        &self,
        counts: &BTreeMap<u64, u64>,
    ) -> Vec<runmat_test::coverage::CoverageFragment> {
        let program_revision = self.catalog.revision().canonical_identity();
        // Test units, then the path functions the tests called (the source
        // files a coverage report is usually for).
        let dynamic = self.session.dynamic_coverage_plans();
        let mut seen = std::collections::BTreeSet::new();
        self.units
            .values()
            .map(|unit| unit.coverage_plan())
            .chain(dynamic.iter().map(|plan| plan.as_ref()))
            .filter(|plan| seen.insert(plan.revision()))
            .map(|plan| {
                let unit_counts = plan
                    .sites()
                    .iter()
                    .filter_map(|site| {
                        counts
                            .get(&site.counter_key)
                            .copied()
                            .map(|count| (site.counter_key, count))
                    })
                    .collect();
                plan.fragment(program_revision.clone(), unit_counts)
            })
            .collect()
    }

    async fn execute_request(
        &mut self,
        request: &ExecutionRequest,
    ) -> Result<ExecutionResponse, ExecutionFailure> {
        if let Some(teardown) = self
            .runtime_teardowns
            .remove(&request.procedure.semantic_path)
        {
            return self.execute_runtime_teardown(request, teardown).await;
        }

        if let Some(mut selected) = self.selected_class.take() {
            let outcome = self.execute_class_phase(request, &mut selected).await;
            self.selected_class = Some(selected);
            return outcome;
        }

        let unit = self.unit_for(&request.procedure).await?;
        let parameters = self
            .parameters
            .get(&request.context.test_id)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let (invocation, failure_receiver) = super::procedure::invocation_for(
            self.session.runtime_context(),
            &unit,
            &request.procedure,
            parameters,
        )
        .map_err(|error| run_error_failure(RunError::Runtime(error)))?;
        self.execute_invocation(
            request,
            unit,
            TestProcedureInvocation::Ordinary(invocation),
            failure_receiver,
        )
        .await
    }

    async fn execute_class_phase(
        &mut self,
        request: &ExecutionRequest,
        selected: &mut RetainedTestClassExecution,
    ) -> Result<ExecutionResponse, ExecutionFailure> {
        let receiver = selected
            .receiver(request.scope.scope == FixtureScope::Class, &request.context)
            .map_err(run_error_failure)?;
        let parameters = self
            .parameters
            .get(&request.context.test_id)
            .cloned()
            .unwrap_or_default();
        self.execute_invocation(
            request,
            selected.unit().clone(),
            TestProcedureInvocation::Class {
                selected,
                receiver: &receiver,
                parameters: &parameters,
            },
            Some(receiver.clone()),
        )
        .await
    }

    async fn unit_for(
        &mut self,
        procedure: &ProcedureDescriptor,
    ) -> Result<ExecutableUnit, ExecutionFailure> {
        let span_only = procedure.kind == ProcedureKind::ScriptSection;
        let key = if span_only {
            format!(
                "{}:{}:{}-{}",
                procedure.source.owner_identity,
                procedure.source.relative_path,
                procedure.source.span.start_byte,
                procedure.source.span.end_byte
            )
        } else {
            format!(
                "{}:{}",
                procedure.source.owner_identity, procedure.source.relative_path
            )
        };
        if let Some(unit) = self.units.get(&key) {
            return Ok(unit.clone());
        }
        let source = self
            .catalog
            .executable_source(&procedure.source)
            .map_err(uncaught)?;
        let unit = self
            .session
            .compile_test_executable_unit(
                source,
                &procedure.source,
                self.catalog.snapshot(),
                span_only,
            )
            .await
            .map_err(run_error_failure)?;
        self.units.insert(key, unit.clone());
        Ok(unit)
    }

    async fn execute_invocation(
        &mut self,
        request: &ExecutionRequest,
        unit: ExecutableUnit,
        invocation: TestProcedureInvocation<'_>,
        failure_receiver: Option<RootedValue>,
    ) -> Result<ExecutionResponse, ExecutionFailure> {
        let runtime = self.session.runtime_context().clone();
        let guard = install_test_context_in(
            &runtime,
            ActiveTestContext {
                execution: request.context.clone(),
                phase: request.phase,
                scope: request.scope.clone(),
            },
            self.limits,
        );
        let handle = guard.handle();
        if self.stop_on_failure {
            handle.enable_failure_stops();
        }
        if self.record_passing {
            handle.enable_passing_diagnostics();
        }
        let callbacks = self.failure_callbacks_for(request)?.registry.clone();
        let previous_callbacks = callbacks.registration_count();
        handle.bind_failure_callbacks(callbacks.clone());
        if let Some(artifacts) = &self.local_artifacts {
            handle.bind_local_artifacts(artifacts.clone());
        }
        if let Some(receiver) = failure_receiver {
            handle.bind_selected_case_receiver(receiver);
            handle.bind_shared_fixture_receivers(Rc::clone(&self.shared_fixture_receivers));
        }
        let active_class = match &invocation {
            TestProcedureInvocation::Class { selected, .. }
            | TestProcedureInvocation::ClassCallback { selected, .. } => Some(*selected),
            TestProcedureInvocation::Ordinary(_) => None,
        };
        reset_console_output(&runtime);
        let result = match invocation {
            TestProcedureInvocation::Ordinary(invocation) => {
                self.session
                    .invoke_executable(&unit, invocation, &self.control)
                    .await
            }
            TestProcedureInvocation::Class {
                selected,
                receiver,
                parameters,
            } => {
                selected
                    .invoke(
                        self.session,
                        &request.procedure,
                        receiver,
                        parameters,
                        &self.control,
                    )
                    .await
            }
            TestProcedureInvocation::ClassCallback {
                selected,
                callback,
                arguments,
            } => {
                selected
                    .invoke_callback(self.session, callback, arguments, &self.control)
                    .await
            }
        };
        for id in previous_callbacks..callbacks.registration_count() {
            self.failure_callbacks_for(request)?
                .units
                .insert(id as u64, unit.clone());
        }
        let mut commands = handle.take_commands();
        if result.as_ref().is_err_and(|error| {
            !qualification_already_recorded(&commands, error)
                && matches!(classify_run_failure(error), ExecutionFault::Uncaught(_))
        }) {
            let evaluated = self
                .evaluate_uncaught_failure_callbacks(request, &runtime, &callbacks, active_class)
                .await;
            if !evaluated.is_empty() {
                let mut results = Vec::with_capacity(evaluated.len());
                let mut artifact_receipts = Vec::new();
                for (id, evaluated) in evaluated {
                    results.push((id, evaluated.message));
                    if let Some(receipt) = evaluated.artifact_receipt {
                        artifact_receipts.push((id, receipt));
                    }
                }
                commands.push(TestCommand::UncaughtFailureCallbacks {
                    results,
                    artifact_receipts,
                });
            }
        }
        for invocation in handle.take_runtime_teardowns() {
            self.runtime_teardowns.insert(
                invocation.semantic_path.clone(),
                RegisteredRuntimeTeardown {
                    unit: unit.clone(),
                    invocation,
                },
            );
        }
        drop(guard);
        let output = take_console_output(&runtime);
        let response = ExecutionResponse { commands, output };
        match result {
            Ok(_) => Ok(response),
            Err(error) if qualification_already_recorded(&response.commands, &error) => {
                Ok(response)
            }
            Err(error) => Err(self.failure_with_partial(error, response)),
        }
    }

    async fn evaluate_uncaught_failure_callbacks(
        &mut self,
        request: &ExecutionRequest,
        runtime: &runmat_runtime::context::RuntimeContext,
        callbacks: &FailureCallbackRegistry,
        active_class: Option<&RetainedTestClassExecution>,
    ) -> Vec<(u64, LocalDiagnostic)> {
        let Some(selected) = callbacks.select(&request.context, &request.scope, false) else {
            return Vec::new();
        };
        let mut remaining = self.limits.max_output_bytes_per_attempt as usize;
        let mut results = Vec::new();
        for (id, action) in &selected.calls {
            if runtime.is_cancelled() || remaining == 0 {
                break;
            }
            let callable = match action {
                FailureDiagnosticAction::Figure(figure) => {
                    let result = figure
                        .evaluate(runtime, self.local_artifacts.as_ref())
                        .await;
                    remaining = remaining.saturating_sub(result.message.len());
                    results.push((*id, result));
                    continue;
                }
                FailureDiagnosticAction::Callable(callable) => callable,
            };
            let capture = {
                let _scope = runtime.enter();
                runmat_runtime::console::begin_capture()
            };
            let Ok(capture) = capture else { break };
            let did_fail = if let Some(class) = active_class {
                let Ok(arguments) =
                    runmat_runtime::call::BuiltinArguments::from_borrowed(&[], Some(runtime))
                else {
                    break;
                };
                class
                    .invoke_callback(self.session, callable.clone(), arguments, &self.control)
                    .await
                    .is_err()
            } else {
                let Some(unit) = self
                    .failure_callbacks_for(request)
                    .ok()
                    .and_then(|callbacks| callbacks.units.get(id).cloned())
                else {
                    break;
                };
                self.invoke_failure_callback(&unit, callable.clone())
                    .await
                    .is_err()
            };
            if runtime.is_cancelled() {
                break;
            }
            let text = finish_failure_diagnostic_capture(capture, remaining, did_fail);
            remaining -= text.len();
            results.push((*id, LocalDiagnostic::from_text(text)));
        }
        results
    }

    fn failure_callbacks_for(
        &mut self,
        request: &ExecutionRequest,
    ) -> Result<&mut RetainedDiagnosticCallbacks, ExecutionFailure> {
        let fresh = || RetainedDiagnosticCallbacks {
            registry: FailureCallbackRegistry::new(request.context.clone()),
            units: BTreeMap::new(),
        };
        if self.class_scope.as_ref() == Some(&request.scope) {
            let callbacks = self.class_callbacks.get_or_insert_with(fresh);
            if !callbacks.registry.belongs_to(&request.context) {
                return Err(uncaught(
                    "class diagnostics changed their selected setup context",
                ));
            }
            return Ok(callbacks);
        }
        if self
            .failure_callbacks
            .as_ref()
            .is_none_or(|callbacks| !callbacks.registry.belongs_to(&request.context))
        {
            let selected = match (&self.class_scope, &self.class_callbacks) {
                (Some(scope), Some(class)) => RetainedDiagnosticCallbacks {
                    registry: class
                        .registry
                        .fork_class_callbacks(scope, request.context.clone())
                        .ok_or_else(|| {
                            uncaught("class diagnostics have no selected method scope")
                        })?,
                    units: class.units.clone(),
                },
                _ => fresh(),
            };
            self.failure_callbacks = Some(selected);
        }
        Ok(self
            .failure_callbacks
            .as_mut()
            .expect("selected test attempt"))
    }

    async fn invoke_failure_callback(
        &mut self,
        unit: &ExecutableUnit,
        callback: runmat_runtime::execution::RootedValue,
    ) -> Result<(), ()> {
        let route = self
            .retained_callback_route(unit, callback.clone())
            .map_err(|_| ())?;
        match route {
            RetainedTestCallbackRoute::OwnedProcedure => {
                let arguments = runmat_runtime::call::BuiltinArguments::from_borrowed(
                    &[],
                    Some(self.session.runtime_context()),
                )
                .map_err(|_| ())?;
                self.session
                    .invoke_executable(
                        unit,
                        ProcedureInvocation::retained_callable(callback, arguments),
                        &self.control,
                    )
                    .await
                    .map(|_| ())
                    .map_err(|_| ())
            }
            RetainedTestCallbackRoute::Runtime { runtime, callable } => {
                let arguments =
                    runmat_runtime::call::BuiltinArguments::from_borrowed(&[], Some(&runtime))
                        .map_err(|_| ())?;
                runtime
                    .scope(callable.invoke_retained(Some(&runtime), arguments, 0))
                    .await
                    .map(|_| ())
                    .map_err(|_| ())
            }
        }
    }

    fn retained_callback_route(
        &self,
        unit: &ExecutableUnit,
        callback: runmat_runtime::execution::RootedValue,
    ) -> Result<RetainedTestCallbackRoute, ExecutionFailure> {
        let runtime = self
            .session
            .execution_runtime_context(unit.revision().program_revision.clone());
        let runtime = unit.bind_runtime_sources(runtime).map_err(uncaught)?;
        let bytecode = unit.runtime_bytecode(&runtime).map_err(uncaught)?;
        let callable =
            crate::callable_selection::select(&runtime, &bytecode.function_registry, callback)
                .map_err(|error| uncaught(error.to_string()))?;
        // This is a routing hint, not execution admission. The executable
        // branch selects and authenticates the original target again after
        // its actual Admission and source binding. Other callable families
        // retain the canonical runtime callback dispatch instead.
        if crate::executable::callback::owned_function(
            unit,
            &bytecode.function_registry,
            callable.selected_target(),
        )
        .is_some()
        {
            Ok(RetainedTestCallbackRoute::OwnedProcedure)
        } else {
            Ok(RetainedTestCallbackRoute::Runtime { runtime, callable })
        }
    }

    async fn execute_runtime_teardown(
        &mut self,
        request: &ExecutionRequest,
        teardown: RegisteredRuntimeTeardown,
    ) -> Result<ExecutionResponse, ExecutionFailure> {
        let (callback, arguments) = match teardown.invocation.action {
            RuntimeTeardownAction::Callable {
                callback,
                arguments,
            } => (callback, arguments),
            RuntimeTeardownAction::RestorePath(restore) => {
                return match restore.complete(self.session.runtime_context()) {
                    Ok(()) => Ok(ExecutionResponse::default()),
                    Err(error) => Err(self.failure_with_partial(
                        RunError::Runtime(error),
                        ExecutionResponse::default(),
                    )),
                };
            }
        };
        if let Some(mut selected) = self.selected_class.take() {
            let outcome = match selected
                .receiver(request.scope.scope == FixtureScope::Class, &request.context)
            {
                Ok(receiver) => {
                    self.execute_invocation(
                        request,
                        teardown.unit,
                        TestProcedureInvocation::ClassCallback {
                            selected: &selected,
                            callback,
                            arguments,
                        },
                        Some(receiver),
                    )
                    .await
                }
                Err(error) => Err(run_error_failure(error)),
            };
            self.selected_class = Some(selected);
            return outcome;
        }
        let route = self.retained_callback_route(&teardown.unit, callback.clone())?;
        let RetainedTestCallbackRoute::Runtime { runtime, callable } = route else {
            return self
                .execute_invocation(
                    request,
                    teardown.unit,
                    TestProcedureInvocation::Ordinary(ProcedureInvocation::retained_callable(
                        callback, arguments,
                    )),
                    None,
                )
                .await;
        };
        reset_console_output(&runtime);
        match runtime
            .scope(callable.invoke_retained(Some(&runtime), arguments, 0))
            .await
        {
            Ok(_) => Ok(ExecutionResponse {
                commands: Vec::new(),
                output: take_console_output(&runtime),
            }),
            Err(error) => Err(self.failure_with_partial(
                RunError::Runtime(error),
                ExecutionResponse {
                    commands: Vec::new(),
                    output: take_console_output(&runtime),
                },
            )),
        }
    }
}

impl TestExecutor for CoreTestExecutor<'_> {
    fn execute<'a>(&'a mut self, request: &'a ExecutionRequest) -> ExecutionFuture<'a> {
        Box::pin(async move { self.execute_request(request).await })
    }

    fn observe_fault_event(&mut self, sequence: u64, allow_original: bool) {
        if let (true, Some(exceptions), Some(error)) = (
            allow_original,
            &mut self.exceptions,
            self.pending_exception.take(),
        ) {
            exceptions.insert(sequence, error);
        }
    }
}

fn reset_console_output(runtime: &runmat_runtime::context::RuntimeContext) {
    let _context = runtime.enter();
    runmat_runtime::console::reset_thread_buffer();
}

fn take_console_output(runtime: &runmat_runtime::context::RuntimeContext) -> String {
    let _context = runtime.enter();
    runmat_runtime::console::take_thread_buffer()
        .into_iter()
        .filter(|entry| entry.stream != runmat_runtime::console::ConsoleStream::ClearScreen)
        .fold(String::new(), |mut output, entry| {
            output.push_str(entry.text.as_str());
            output
        })
}

fn qualification_already_recorded(commands: &[TestCommand], error: &RunError) -> bool {
    let identifier = match error {
        RunError::Runtime(error) => error.identifier(),
        _ => None,
    };
    identifier.is_some_and(|identifier| {
        identifier.starts_with("RunMat:Test:")
            && commands
                .iter()
                .any(|command| matches!(command, TestCommand::Qualify { .. }))
    })
}

fn uncaught(message: impl Into<String>) -> ExecutionFailure {
    ExecutionFault::Uncaught(message.into()).into()
}

fn run_error_failure(error: RunError) -> ExecutionFailure {
    classify_run_failure(&error).into()
}

fn classify_run_failure(error: &RunError) -> ExecutionFault {
    match error {
        RunError::Runtime(error)
            if error
                .identifier()
                .is_some_and(|id| id.contains("Cancelled") || id.contains("Interrupt")) =>
        {
            ExecutionFault::Cancelled(error.to_string())
        }
        RunError::Runtime(error)
            if error
                .identifier()
                .is_some_and(|id| id.contains("Deadline") || id.contains("Timeout")) =>
        {
            ExecutionFault::TimedOut(error.to_string())
        }
        _ => ExecutionFault::Uncaught(error.to_string()),
    }
}
