use std::cell::RefCell;
use std::rc::Rc;

use runmat_test::context::{TestCommand, TestExecutionContext};
use runmat_test::descriptor::{ProcedureDescriptor, ProcedureKind, SourceDescriptor, SourceSpan};
use runmat_test::lifecycle::{ExecutionPhase, FixtureScopeKey};
use runmat_test::protocol::ProtocolLimits;
use runmat_types::{SourceId, Span};

#[derive(Clone, Debug)]
pub struct ActiveTestContext {
    pub execution: TestExecutionContext,
    pub phase: ExecutionPhase,
    pub scope: FixtureScopeKey,
}

#[derive(Clone, Debug)]
pub struct RuntimeTeardownInvocation {
    pub semantic_path: String,
    pub action: RuntimeTeardownAction,
}

#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum RuntimeTeardownAction {
    Callable {
        callback: crate::execution::RootedValue,
        arguments: crate::call::BuiltinArguments,
    },
    RestorePath(RuntimeFixturePathRestore),
}

#[derive(Clone, Debug)]
pub struct RuntimeFixturePathRestore {
    issuer: crate::context::RuntimeContextLocalId,
    scope: Rc<RefCell<Option<crate::builtins::common::path_state::TestPathFixtureScope>>>,
}

impl RuntimeFixturePathRestore {
    pub fn complete(self, runtime: &crate::context::RuntimeContext) -> crate::BuiltinResult<()> {
        let error = |message: &str| {
            crate::build_runtime_error(message)
                .with_builtin("applyFixture")
                .with_identifier("RunMat:Testing:InvalidFixture")
                .build()
        };
        let mut current = self.scope.borrow_mut();
        let scope = current
            .as_ref()
            .ok_or_else(|| error("test fixture path was already restored"))?;
        if runtime.local_identity() != self.issuer
            || !runtime
                .search_path()
                .is_some_and(|path| scope.belongs_to(path))
        {
            return Err(error("test fixture path belongs to a different session"));
        }
        let scope = current.take().expect("matched live fixture path");
        drop(current);
        scope.restore().map_err(|source| error(&source.to_string()))
    }
}

#[derive(Debug)]
pub(crate) struct ContextState {
    active: ActiveTestContext,
    limits: ProtocolLimits,
    commands: Vec<TestCommand>,
    runtime_teardowns: Vec<RuntimeTeardownInvocation>,
    selected_case_receiver: Option<crate::execution::RootedValue>,
    shared_fixture_receivers: Rc<[crate::execution::RootedValue]>,
    failure_callbacks: Option<super::FailureCallbackRegistry>,
    local_artifacts: Option<super::LocalTestArtifacts>,
    stop_on_failure: bool,
    record_passing: bool,
    passing_commands: usize,
    diagnostic_instruction: Option<(SourceId, Span)>,
}

#[derive(Clone, Debug)]
pub struct TestContextHandle {
    state: Rc<RefCell<ContextState>>,
}

impl TestContextHandle {
    pub fn active(&self) -> ActiveTestContext {
        self.state.borrow().active.clone()
    }

    /// Bind the actual case object supplied to a selected compiled procedure.
    /// Later language calls cannot select equivalent or foreign case objects.
    pub fn bind_selected_case_receiver(&self, receiver: crate::execution::RootedValue) {
        self.state.borrow_mut().selected_case_receiver = Some(receiver);
    }

    pub fn bind_shared_fixture_receivers(&self, fixtures: Rc<[crate::execution::RootedValue]>) {
        self.state.borrow_mut().shared_fixture_receivers = fixtures;
    }

    pub fn bind_failure_callbacks(&self, callbacks: super::FailureCallbackRegistry) {
        let mut state = self.state.borrow_mut();
        if callbacks.belongs_to(&state.active.execution) {
            state.failure_callbacks = Some(callbacks);
        }
    }

    pub fn bind_local_artifacts(&self, artifacts: super::LocalTestArtifacts) {
        self.state.borrow_mut().local_artifacts = Some(artifacts);
    }

    pub fn enable_failure_stops(&self) {
        self.state.borrow_mut().stop_on_failure = true;
    }
    pub fn enable_passing_diagnostics(&self) {
        self.state.borrow_mut().record_passing = true;
    }

    pub fn commands(&self) -> Vec<TestCommand> {
        self.state.borrow().commands.clone()
    }

    pub fn take_commands(&self) -> Vec<TestCommand> {
        let mut state = self.state.borrow_mut();
        state.passing_commands = 0;
        std::mem::take(&mut state.commands)
    }

    pub fn runtime_teardowns(&self) -> Vec<RuntimeTeardownInvocation> {
        self.state.borrow().runtime_teardowns.clone()
    }

    pub fn take_runtime_teardowns(&self) -> Vec<RuntimeTeardownInvocation> {
        std::mem::take(&mut self.state.borrow_mut().runtime_teardowns)
    }
}

#[derive(Debug)]
pub struct TestContextGuard {
    state: Rc<RefCell<ContextState>>,
    context: Option<Rc<crate::context::RuntimeContextState>>,
}

impl TestContextGuard {
    pub fn handle(&self) -> TestContextHandle {
        TestContextHandle {
            state: Rc::clone(&self.state),
        }
    }
}

impl Drop for TestContextGuard {
    fn drop(&mut self) {
        if let Some(context) = &self.context {
            let popped = context.test_contexts.borrow_mut().pop();
            debug_assert!(popped
                .as_ref()
                .is_some_and(|state| Rc::ptr_eq(state, &self.state)));
        } else {
            TEST_CONTEXT_STACK.with(|stack| {
                let popped = stack.borrow_mut().pop();
                debug_assert!(popped
                    .as_ref()
                    .is_some_and(|state| Rc::ptr_eq(state, &self.state)));
            });
        }
    }
}

thread_local! {
    static TEST_CONTEXT_STACK: RefCell<Vec<Rc<RefCell<ContextState>>>> =
        const { RefCell::new(Vec::new()) };
}

pub fn install_test_context(active: ActiveTestContext, limits: ProtocolLimits) -> TestContextGuard {
    let context = crate::context::legacy::active().map(|context| Rc::clone(context.state()));
    install_test_context_for_state(context, active, limits)
}

/// Install lifecycle state into a specific session-owned runtime context.
///
/// Hosts that are about to enter a known context must use this form so the
/// lifecycle state follows the invocation instead of relying on the legacy
/// ambient stack.
pub fn install_test_context_in(
    context: &crate::context::RuntimeContext,
    active: ActiveTestContext,
    limits: ProtocolLimits,
) -> TestContextGuard {
    install_test_context_for_state(Some(Rc::clone(context.state())), active, limits)
}

fn install_test_context_for_state(
    context: Option<Rc<crate::context::RuntimeContextState>>,
    active: ActiveTestContext,
    limits: ProtocolLimits,
) -> TestContextGuard {
    let state = Rc::new(RefCell::new(ContextState {
        active,
        limits,
        commands: Vec::new(),
        runtime_teardowns: Vec::new(),
        selected_case_receiver: None,
        shared_fixture_receivers: Rc::default(),
        failure_callbacks: None,
        local_artifacts: None,
        stop_on_failure: false,
        record_passing: false,
        passing_commands: 0,
        diagnostic_instruction: None,
    }));
    if let Some(context) = &context {
        context.test_contexts.borrow_mut().push(Rc::clone(&state));
    } else {
        TEST_CONTEXT_STACK.with(|stack| stack.borrow_mut().push(Rc::clone(&state)));
    }
    TestContextGuard { state, context }
}

fn current_test_context_state() -> Option<Rc<RefCell<ContextState>>> {
    if let Some(context) = crate::context::legacy::active() {
        return context.state().test_contexts.borrow().last().cloned();
    }
    TEST_CONTEXT_STACK.with(|stack| stack.borrow().last().cloned())
}

pub(crate) async fn evaluate_selected_figure_diagnostic(
    runtime: Option<&crate::context::RuntimeContext>,
    value: &runmat_value::Value,
) -> crate::BuiltinResult<Option<super::figure_diagnostic::LocalDiagnostic>> {
    let Some(runtime) = runtime else {
        return Ok(None);
    };
    let Some(request) = super::figure_diagnostic::FigureDiagnostic::from_value(runtime, value)?
    else {
        return Ok(None);
    };
    let artifacts = selected_test_artifacts(runtime);
    Ok(Some(request.evaluate(runtime, artifacts.as_ref()).await))
}

pub(super) fn selected_test_artifacts(
    runtime: &crate::context::RuntimeContext,
) -> Option<super::LocalTestArtifacts> {
    if let Some(worker) = runtime.state().test_worker_artifacts.borrow().clone() {
        return Some(worker);
    }
    runtime
        .state()
        .test_contexts
        .borrow()
        .last()
        .and_then(|state| state.borrow().local_artifacts.clone())
}

pub(super) fn owns_declared_fixture_receiver(
    runtime: &crate::context::RuntimeContext,
    receiver: &runmat_value::HandleRef,
) -> bool {
    use runmat_test::lifecycle::ExecutionPhase;
    runtime.state().test_contexts.borrow().last().is_some_and(|state| {
        let state = state.borrow();
        matches!(state.active.phase, ExecutionPhase::ClassSetup | ExecutionPhase::ClassTeardown
            | ExecutionPhase::TestSetup | ExecutionPhase::TestTeardown)
            && state.selected_case_receiver.as_ref().is_some_and(|value| {
                matches!(value.value(), runmat_value::Value::HandleObject(selected)
                    if selected.class_name == receiver.class_name && selected.target == receiver.target)
            })
    })
}

pub fn record_runtime_teardown(
    runtime: Option<&crate::context::RuntimeContext>,
    callback: runmat_value::Value,
    arguments: crate::call::BuiltinArguments,
) -> Result<(), crate::RuntimeError> {
    // Source provenance helpers read the poll scope. Install only the caller's
    // explicit context for this synchronous registration, then restore it.
    let _runtime_scope = runtime.map(crate::context::RuntimeContext::enter);
    {
        let lifecycle_error = |message| {
            crate::build_runtime_error(message)
                .with_builtin("addTeardown")
                .build()
        };
        let state = runtime_teardown_context_in(runtime).map_err(lifecycle_error)?;
        validate_runtime_teardown_state(&state.borrow()).map_err(lifecycle_error)?;
        let callback_name = match &callback {
            runmat_value::Value::FunctionHandle(name)
            | runmat_value::Value::ExternalFunctionHandle(name)
            | runmat_value::Value::MethodFunctionHandle(name) => name.clone().into_text_owner(),
            runmat_value::Value::BoundFunctionHandle(handle) => handle.name.clone(),
            runmat_value::Value::Closure(closure) => closure.function_name.clone(),
            _ => {
                return Err(lifecycle_error(
                    "addTeardown callback must be a function handle",
                ))
            }
        };
        let callback = crate::execution::RootedValue::in_optional_context(callback, runtime)?;
        record_teardown(
            &mut state.borrow_mut(),
            callback_name.into_string_unbounded(),
            RuntimeTeardownAction::Callable {
                callback,
                arguments,
            },
        )
        .map_err(lifecycle_error)?;
        Ok(())
    }
}

pub(crate) fn record_runtime_path_restore(
    runtime: &crate::context::RuntimeContext,
    scope: crate::builtins::common::path_state::TestPathFixtureScope,
) -> crate::BuiltinResult<()> {
    let _runtime_scope = runtime.enter();
    let error = |message| {
        crate::build_runtime_error(message)
            .with_builtin("applyFixture")
            .with_identifier("RunMat:Testing:InvalidFixture")
            .build()
    };
    let state = runtime_teardown_context_in(Some(runtime)).map_err(error)?;
    record_teardown(
        &mut state.borrow_mut(),
        "restore PathFixture".into(),
        RuntimeTeardownAction::RestorePath(RuntimeFixturePathRestore {
            issuer: runtime.local_identity(),
            scope: Rc::new(RefCell::new(Some(scope))),
        }),
    )
    .map_err(error)?;
    Ok(())
}

fn record_teardown(
    state: &mut ContextState,
    display_name: String,
    action: RuntimeTeardownAction,
) -> Result<(), &'static str> {
    validate_runtime_teardown_state(state)?;
    let semantic_path = format!(
        "runtime-teardown:{}:{}:{:?}:{}:{}",
        state.active.execution.test_id.as_str(),
        state.active.execution.attempt,
        state.active.phase,
        state.active.scope.identity,
        state.runtime_teardowns.len()
    );
    let source = crate::source_context::current_source_info();
    let relative_path = source
        .as_ref()
        .map(|source| {
            source
                .fullpath_name
                .as_deref()
                .unwrap_or(source.name.as_ref())
                .to_string()
        })
        .unwrap_or_default();
    let procedure = ProcedureDescriptor {
        semantic_path: semantic_path.clone(),
        display_name,
        kind: ProcedureKind::Teardown,
        source: SourceDescriptor {
            owner_identity: "runtime:test-context".into(),
            semantic_path: semantic_path.clone(),
            relative_path,
            span: SourceSpan {
                start_byte: 0,
                end_byte: 0,
                start_line: 1,
                start_column: 1,
                end_line: 1,
                end_column: 1,
            },
        },
    };
    let scope = state.active.scope.clone();
    state
        .commands
        .push(TestCommand::AddTeardown { scope, procedure });
    state.runtime_teardowns.push(RuntimeTeardownInvocation {
        semantic_path,
        action,
    });
    Ok(())
}

/// Check lifecycle admission before a fixture mutates the path or filesystem.
/// The final registration still checks again after any suspension.
pub fn ensure_runtime_teardown_available() -> Result<(), &'static str> {
    let state = runtime_teardown_context()?;
    let result = validate_runtime_teardown_state(&state.borrow());
    result
}

pub fn ensure_runtime_teardown_available_in(
    runtime: Option<&crate::context::RuntimeContext>,
) -> Result<(), &'static str> {
    let state = runtime_teardown_context_in(runtime)?;
    let result = validate_runtime_teardown_state(&state.borrow());
    result
}

fn runtime_teardown_context_in(
    runtime: Option<&crate::context::RuntimeContext>,
) -> Result<Rc<RefCell<ContextState>>, &'static str> {
    match runtime {
        Some(runtime) => runtime.state().test_contexts.borrow().last().cloned(),
        None => TEST_CONTEXT_STACK.with(|stack| stack.borrow().last().cloned()),
    }
    .ok_or("addTeardown requires an active test lifecycle context")
}

fn runtime_teardown_context() -> Result<Rc<RefCell<ContextState>>, &'static str> {
    current_test_context_state().ok_or("addTeardown requires an active test lifecycle context")
}

fn validate_runtime_teardown_state(state: &ContextState) -> Result<(), &'static str> {
    ensure_not_failure_callback(state)?;
    if state.active.phase.is_teardown() {
        return Err("addTeardown cannot be registered from a teardown phase");
    }
    if ordinary_command_limit_reached(state) {
        return Err("testing command limit exceeded");
    }
    Ok(())
}

impl crate::context::RuntimeContext {
    pub fn stops_on_test_failure(&self) -> bool {
        self.state()
            .test_contexts
            .borrow()
            .last()
            .is_some_and(|state| state.borrow().stop_on_failure)
    }
}

pub fn active_test_context() -> Option<ActiveTestContext> {
    current_test_context_state().map(|state| state.borrow().active.clone())
}

pub(crate) fn wants_passing_diagnostics() -> bool {
    current_test_context_state().is_some_and(|state| {
        let state = state.borrow();
        state.record_passing
            && state.passing_commands < state.limits.max_commands_per_invocation as usize
            && ensure_not_failure_callback(&state).is_ok()
    })
}

pub(crate) fn record_passing_diagnostic(diagnostic: runmat_test::result::Diagnostic) {
    if let Some(state) = current_test_context_state() {
        let mut state = state.borrow_mut();
        // Keep source order without consuming command slots needed by later
        // failures, teardowns or other lifecycle effects.
        if state.record_passing
            && state.passing_commands < state.limits.max_commands_per_invocation as usize
            && ensure_not_failure_callback(&state).is_ok()
        {
            state.passing_commands += 1;
            state
                .commands
                .push(TestCommand::RecordDiagnostic { diagnostic });
        }
    }
}

fn ordinary_command_limit_reached(state: &ContextState) -> bool {
    state.commands.len().saturating_sub(state.passing_commands)
        >= state.limits.max_commands_per_invocation as usize
}

/// The live testing event owner for a selected execution frame.
#[derive(Clone)]
pub struct TestDiagnosticInstructionScope(Rc<RefCell<ContextState>>);

impl TestDiagnosticInstructionScope {
    pub fn select(runtime: &crate::context::RuntimeContext) -> Option<Self> {
        runtime
            .state()
            .test_contexts
            .borrow()
            .last()
            .cloned()
            .map(Self)
    }

    /// An instruction's coordinates are visible only on its own polls.
    pub async fn observe<F: std::future::Future>(
        scope: Option<&Self>,
        runtime: &crate::context::RuntimeContext,
        source: Option<SourceId>,
        span: Option<Span>,
        mut future: std::pin::Pin<&mut F>,
    ) -> F::Output {
        struct Restore<'a>(&'a RefCell<ContextState>, Option<(SourceId, Span)>);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.borrow_mut().diagnostic_instruction = self.1;
            }
        }
        std::future::poll_fn(|context| {
            let instruction = source.zip(span.filter(|span| span.start < span.end));
            let _frame = crate::debug_context::instruction_scope(runtime, instruction);
            let _restore = scope.map(|scope| {
                let previous = std::mem::replace(
                    &mut scope.0.borrow_mut().diagnostic_instruction,
                    instruction,
                );
                Restore(&scope.0, previous)
            });
            future.as_mut().poll(context)
        })
        .await
    }
}

/// Observe the source of the active test diagnostic. A caller-expression
/// or instruction span must resolve through the selected runtime to an issued
/// source record.
pub(crate) fn current_diagnostic_source() -> Option<SourceDescriptor> {
    let runtime = crate::context::legacy::active()?;
    let state = current_test_context_state()?;
    let instruction = state.borrow().diagnostic_instruction;
    let (source_id, span) = instruction.or_else(|| {
        let callsite = crate::callsite::current_callsite()?;
        let span = callsite
            .arg_spans
            .iter()
            .copied()
            .filter(|span| span.start < span.end)
            .reduce(runmat_types::merge_span)?;
        Some((callsite.source_id?, span))
    })?;
    let source = crate::source_context::source_info_in_context(&runtime, source_id)?;
    let identity = source.portable_identity()?;
    if span.start >= span.end || span.end > source.text.len() {
        return None;
    }
    // Use byte offsets and one-based coordinates from the issued text.
    use crate::CallFrameDiagnosticSource;
    let (start_line, start_column) = CallFrameDiagnosticSource::line_column_from_text(
        &source.text,
        Some((span.start, span.end)),
    )?;
    let (end_line, end_column) =
        CallFrameDiagnosticSource::line_column_from_text(&source.text, Some((span.end, span.end)))?;
    Some(SourceDescriptor {
        owner_identity: identity.owner_identity.clone(),
        relative_path: identity.relative_path.clone(),
        semantic_path: crate::debug_context::function_name_at_source(&runtime, source_id)?,
        span: SourceSpan {
            start_byte: span.start.try_into().ok()?,
            end_byte: span.end.try_into().ok()?,
            start_line: start_line.try_into().ok()?,
            start_column: start_column.try_into().ok()?,
            end_line: end_line.try_into().ok()?,
            end_column: end_column.try_into().ok()?,
        },
    })
}

pub fn record_test_command(command: TestCommand) -> Result<(), &'static str> {
    {
        let state = current_test_context_state()
            .ok_or("testing command requires an active test lifecycle context")?;
        let mut state = state.borrow_mut();
        ensure_not_failure_callback(&state)?;
        if ordinary_command_limit_reached(&state) {
            return Err("testing command limit exceeded");
        }
        state.commands.push(command);
        Ok(())
    }
}

/// `runtests(Strict=true)`: record a verification failure for the warning a
/// running test issued. Outside a test lifecycle context this does nothing.
pub(crate) fn record_strict_warning_failure(warning: &crate::warning_store::RuntimeWarning) {
    let Some(state) = current_test_context_state() else {
        return;
    };
    let phase = state.borrow().active.phase;
    let identifier = if warning.identifier.is_empty() {
        String::new()
    } else {
        format!(" ({})", warning.identifier)
    };
    let _ = record_test_command(TestCommand::Qualify {
        qualification: runmat_test::lifecycle::QualificationKind::VerificationFailed,
        diagnostic: runmat_test::result::Diagnostic {
            identifier: "RunMat:Test:StrictWarning".into(),
            message: format!(
                "The test issued a warning while running with Strict=true{identifier}: {}",
                warning.message
            ),
            severity: runmat_test::result::DiagnosticSeverity::Error,
            phase,
            source: None,
            details: Vec::new(),
        },
    });
}

pub(crate) fn register_failure_text(
    runtime: Option<&crate::context::RuntimeContext>,
    receiver: &runmat_value::Value,
    messages: Vec<String>,
    include_assumptions: bool,
) -> Result<(), &'static str> {
    let state = selected_failure_context(runtime, receiver)?;
    let mut state = state.borrow_mut();
    ensure_not_failure_callback(&state)?;
    let bytes = messages
        .iter()
        .fold(0usize, |bytes, message| bytes.saturating_add(message.len()));
    if ordinary_command_limit_reached(&state)
        || messages.len() > state.limits.max_diagnostics_per_attempt as usize
        || bytes > state.limits.max_output_bytes_per_attempt as usize
    {
        return Err("onFailure exceeded the selected test's diagnostic budget");
    }
    state.commands.push(TestCommand::RegisterFailureText {
        messages,
        include_assumptions,
    });
    Ok(())
}

fn ensure_not_failure_callback(state: &ContextState) -> Result<(), &'static str> {
    if state
        .failure_callbacks
        .as_ref()
        .is_some_and(super::FailureCallbackRegistry::is_evaluating)
    {
        Err("a failure diagnostic cannot modify its test lifecycle")
    } else {
        Ok(())
    }
}

pub(crate) fn register_failure_callback(
    runtime: Option<&crate::context::RuntimeContext>,
    receiver: &runmat_value::Value,
    callback: runmat_value::Value,
    include_assumptions: bool,
) -> crate::BuiltinResult<()> {
    selected_failure_context(runtime, receiver).map_err(failure_diagnostic_error)?;
    let callback = crate::execution::RootedValue::in_optional_context(callback, runtime)?;
    register_failure_actions(
        runtime,
        receiver,
        std::iter::once(super::FailureDiagnosticAction::Callable(callback)),
        include_assumptions,
    )
}

pub(crate) fn try_register_failure_figure(
    runtime: Option<&crate::context::RuntimeContext>,
    receiver: &runmat_value::Value,
    diagnostic: &runmat_value::Value,
    include_assumptions: bool,
) -> crate::BuiltinResult<bool> {
    let Some(execution) = runtime else {
        return Ok(false);
    };
    use runmat_types::standard::UNIT_TEST_FIGURE_DIAGNOSTIC as EXPECTED;
    let diagnostics = match diagnostic {
        runmat_value::Value::HandleObject(handle) if handle.class_name == EXPECTED => {
            std::slice::from_ref(diagnostic)
        }
        runmat_value::Value::ObjectArray(array) if array.class_name().is(EXPECTED) => array.data(),
        _ => return Ok(false),
    };
    #[cfg(not(feature = "plot-core"))]
    {
        let _ = (execution, receiver, diagnostics, include_assumptions);
        Err(super::figure_diagnostic::graphics_unavailable())
    }
    #[cfg(feature = "plot-core")]
    {
        let error = failure_diagnostic_error;
        let selected = selected_failure_context(runtime, receiver).map_err(error)?;
        let maximum = selected.borrow().limits.max_diagnostics_per_attempt as usize;
        if diagnostics.len() > maximum {
            return Err(error(
                "onFailure exceeded the selected test's diagnostic item budget",
            ));
        }
        let mut actions = Vec::with_capacity(diagnostics.len());
        for member in diagnostics {
            let figure = super::figure_diagnostic::FigureDiagnostic::from_value(execution, member)?
                .ok_or_else(|| error("onFailure requires valid FigureDiagnostic array elements"))?;
            actions.push(super::FailureDiagnosticAction::Figure(figure));
        }
        register_failure_actions(runtime, receiver, actions.into_iter(), include_assumptions)?;
        Ok(true)
    }
}

fn failure_diagnostic_error(message: &'static str) -> crate::RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:Testing:InvalidFailureDiagnostic")
        .with_builtin("matlab.unittest.TestCase.onFailure")
        .build()
}

fn register_failure_actions(
    runtime: Option<&crate::context::RuntimeContext>,
    receiver: &runmat_value::Value,
    actions: impl ExactSizeIterator<Item = super::FailureDiagnosticAction>,
    include_assumptions: bool,
) -> crate::BuiltinResult<()> {
    let error = failure_diagnostic_error;
    let state = selected_failure_context(runtime, receiver).map_err(error)?;
    let mut state = state.borrow_mut();
    let used = state.commands.len().saturating_sub(state.passing_commands);
    if actions.len() > (state.limits.max_commands_per_invocation as usize).saturating_sub(used) {
        return Err(error(
            "onFailure exceeded the selected test's diagnostic budget",
        ));
    }
    let registry = state
        .failure_callbacks
        .as_ref()
        .ok_or_else(|| error("onFailure callback requires the selected executor"))?;
    let ids = registry
        .register(
            &state.active.execution,
            state.active.scope.clone(),
            actions,
            include_assumptions,
            state.limits.max_diagnostics_per_attempt as usize,
        )
        .map_err(error)?;
    state
        .commands
        .extend(ids.map(|id| TestCommand::RegisterFailureCallback {
            id,
            include_assumptions,
        }));
    Ok(())
}

fn selected_failure_context(
    runtime: Option<&crate::context::RuntimeContext>,
    receiver: &runmat_value::Value,
) -> Result<Rc<RefCell<ContextState>>, &'static str> {
    selected_case_context(
        runtime,
        receiver,
        "onFailure requires a selected test invocation",
        "onFailure requires the selected TestCase",
    )
}

pub(crate) fn selected_shared_fixture_receivers(
    runtime: &crate::context::RuntimeContext,
    receiver: &runmat_value::Value,
) -> Result<Rc<[crate::execution::RootedValue]>, &'static str> {
    let state = selected_case_context(
        Some(runtime),
        receiver,
        "getSharedTestFixtures requires a selected test invocation",
        "getSharedTestFixtures requires the selected TestCase",
    )?;
    let fixtures = state.borrow().shared_fixture_receivers.clone();
    Ok(fixtures)
}

fn selected_case_context(
    runtime: Option<&crate::context::RuntimeContext>,
    receiver: &runmat_value::Value,
    missing_context: &'static str,
    wrong_receiver: &'static str,
) -> Result<Rc<RefCell<ContextState>>, &'static str> {
    let runtime = runtime.ok_or(missing_context)?;
    let state = runtime
        .state()
        .test_contexts
        .borrow()
        .last()
        .cloned()
        .ok_or(missing_context)?;
    let selected = state.borrow().selected_case_receiver.clone();
    let matches = match (selected.as_ref().map(|root| root.value()), receiver) {
        (Some(runmat_value::Value::Object(selected)), runmat_value::Value::Object(receiver)) => {
            selected.shares_generation_with(receiver)
        }
        (
            Some(runmat_value::Value::HandleObject(selected)),
            runmat_value::Value::HandleObject(receiver),
        ) => {
            selected.class_name == receiver.class_name
                && selected.target == receiver.target
                && crate::is_handle_valid(receiver)
        }
        _ => false,
    };
    if !matches {
        return Err(wrong_receiver);
    }
    Ok(state)
}

pub(crate) async fn evaluate_active_failure_callbacks(
    diagnostic: &mut runmat_test::result::Diagnostic,
    assumption: bool,
) {
    let select = || {
        let runtime = crate::context::legacy::active()?;
        let state = runtime.state().test_contexts.borrow().last().cloned()?;
        let context = state.borrow();
        let callbacks = context.failure_callbacks.as_ref()?.select(
            &context.active.execution,
            &context.active.scope,
            assumption,
        )?;
        let artifacts = runtime
            .state()
            .test_worker_artifacts
            .borrow()
            .clone()
            .or_else(|| context.local_artifacts.clone());
        Some((
            runtime,
            callbacks,
            context.limits.max_output_bytes_per_attempt as usize,
            artifacts,
        ))
    };
    if let Some((runtime, callbacks, mut bytes_left, artifacts)) = select() {
        for (id, action) in &callbacks.calls {
            if bytes_left == 0 || runtime.is_cancelled() {
                break;
            }
            let (message, receipt) = match action {
                super::FailureDiagnosticAction::Callable(callback) => {
                    let Some(text) = super::failure_callbacks::evaluate_active(
                        &runtime,
                        callback.clone(),
                        bytes_left,
                    )
                    .await
                    else {
                        break;
                    };
                    (text, None)
                }
                super::FailureDiagnosticAction::Figure(figure) => {
                    let result = figure.evaluate(&runtime, artifacts.as_ref()).await;
                    (result.message, result.artifact_receipt)
                }
            };
            bytes_left = bytes_left.saturating_sub(message.len());
            diagnostic.append_failure_callback_result(*id, message, receipt);
        }
    }
}

#[cfg(test)]
mod tests {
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
        let test =
            install_test_context(active(ExecutionPhase::TestBody), ProtocolLimits::default());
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
                selected_case_context(Some(&runtime), candidate, "inactive", "unselected")
                    .map(|_| ())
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
            ObjectSubscript::dotted_invoke(
                "log",
                vec![runmat_value::Value::string("selected log")],
            )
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
            execute_retained_callable_for_statement_in_context, CallableCallKind,
            CallableDescriptor,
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
        let outcome = futures::executor::block_on(
            execute_retained_callable_for_statement_in_context(&runtime, descriptor),
        )
        .unwrap();
        assert!(
            outcome.is_none(),
            "an unqualified declared log has no result"
        );
        let explicit = futures::executor::block_on(
            crate::call_builtin_sequence_async_with_outputs_in_context(
                &runtime,
                "matlab.unittest.TestCase.log",
                &[
                    crate::testing::test_case_object("selected", false),
                    runmat_value::Value::string("must not record"),
                ],
                1,
            ),
        )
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
}
