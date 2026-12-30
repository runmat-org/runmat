use crate::*;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/anonymous_text.rs"]
mod anonymous_text;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/authored_class_values.rs"]
mod authored_class_values;
#[path = "tests/colon_growth.rs"]
mod colon_growth;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/data_family_forms.rs"]
mod data_family_forms;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/data_family_programs.rs"]
mod data_family_programs;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/dbstop_forms.rs"]
mod dbstop_forms;
#[path = "tests/distributed_preview.rs"]
mod distributed_preview;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/executable_roots.rs"]
mod executable_roots;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/function_workspace_names.rs"]
mod function_workspace_names;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/genetic_solver.rs"]
mod genetic_solver;
#[path = "tests/ignored_inputs.rs"]
mod ignored_inputs;
#[path = "tests/member_chain_indexing.rs"]
mod member_chain_indexing;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_arity.rs"]
mod native_arity;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_audio.rs"]
mod native_audio;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_data_session.rs"]
mod native_data_session;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_deal.rs"]
mod native_deal;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_debug_frames.rs"]
mod native_debug_frames;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_deep_learning.rs"]
mod native_deep_learning;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_definition_identity.rs"]
mod native_definition_identity;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_diary.rs"]
mod native_diary;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_mat_v73.rs"]
mod native_mat_v73;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_matrix_solve.rs"]
mod native_matrix_solve;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_max.rs"]
mod native_max;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_memmap.rs"]
mod native_memmap;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_method_expansion.rs"]
mod native_method_expansion;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_object_indexing.rs"]
mod native_object_indexing;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_optional_profile.rs"]
mod native_optional_profile;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_resolution_events.rs"]
mod native_resolution_events;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_semantic_suspension.rs"]
mod native_semantic_suspension;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_textlines.rs"]
mod native_textlines;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/native_workspace_reconciliation.rs"]
mod native_workspace_reconciliation;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/parfor_placement.rs"]
mod parfor_placement;
#[path = "tests/portable_entrypoint.rs"]
mod portable_entrypoint;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/private_product_attachment.rs"]
mod private_product_attachment;
mod product_settings;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/project_test_services.rs"]
mod project_test_services;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/runtime_contract_transfers.rs"]
mod runtime_contract_transfers;
#[cfg(not(target_arch = "wasm32"))]
#[path = "tests/summary_forms.rs"]
mod summary_forms;
#[path = "tests/timers.rs"]
mod timers;

use futures::executor::block_on;
use std::path::{Path, PathBuf};

fn assert_single_output(sequence: &runmat_value::ValueSequence, expected: runmat_value::Value) {
    assert_eq!(sequence.kind(), runmat_value::ValueSequenceKind::Single);
    assert_eq!(sequence.as_slice(), std::slice::from_ref(&expected));
}

fn assert_output_values(sequence: &runmat_value::ValueSequence, expected: &[runmat_value::Value]) {
    assert_eq!(
        sequence.kind(),
        runmat_value::ValueSequenceKind::CommaSeparated
    );
    assert_eq!(sequence.as_slice(), expected);
}

struct InProcessMultiLabExecutionService {
    serial: runmat_runtime::execution::RuntimeExecutionService,
    maximum_labs: u32,
    pool: std::sync::Mutex<Option<runmat_execution::PoolSnapshot>>,
    submitted_revisions: std::sync::Mutex<Vec<Option<runmat_execution::ProgramRevision>>>,
}

impl InProcessMultiLabExecutionService {
    fn new(maximum_labs: u32) -> Self {
        Self {
            serial: runmat_runtime::execution::RuntimeExecutionService::new(),
            maximum_labs,
            pool: std::sync::Mutex::new(None),
            submitted_revisions: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn submitted_revisions(&self) -> Vec<Option<runmat_execution::ProgramRevision>> {
        self.submitted_revisions
            .lock()
            .expect("test submission revisions poisoned")
            .clone()
    }
}

impl runmat_runtime::execution::RuntimeExecutionServices for InProcessMultiLabExecutionService {
    fn visit_retained_values(
        &self,
        visitor: &mut dyn FnMut(&runmat_value::Value) -> Option<()>,
    ) -> Option<()> {
        runmat_runtime::execution::RuntimeExecutionServices::visit_retained_values(
            &self.serial,
            visitor,
        )
    }

    fn scope_id(&self) -> runmat_execution::ExecutionScopeId {
        runmat_runtime::execution::RuntimeExecutionServices::scope_id(&self.serial)
    }

    fn current_pool(
        &self,
    ) -> Result<
        Option<runmat_execution::PoolSnapshot>,
        runmat_runtime::execution::ExecutionServiceError,
    > {
        Ok(self.pool.lock().expect("test pool state poisoned").clone())
    }

    fn ensure_pool(
        &self,
        request: runmat_execution::PoolRequest,
    ) -> Result<runmat_execution::PoolSnapshot, runmat_runtime::execution::ExecutionServiceError>
    {
        let workers = request.workers.unwrap_or(self.maximum_labs);
        if workers == 0 || workers > self.maximum_labs {
            return Err(runmat_runtime::execution::ExecutionServiceError::Failed(
                format!(
                    "test pool lab count must be between 1 and {}",
                    self.maximum_labs
                ),
            ));
        }
        let scope_id = self.scope_id();
        let snapshot = runmat_execution::PoolSnapshot {
            handle: runmat_execution::PoolHandle {
                id: runmat_execution::PoolId::derive(&[scope_id.bytes(), b"in-process-test"]),
                scope_id,
                generation: 1,
            },
            backend: runmat_execution::PoolBackend::LocalProcesses,
            workers,
            state: runmat_execution::PoolState::Ready,
        };
        *self.pool.lock().expect("test pool state poisoned") = Some(snapshot.clone());
        Ok(snapshot)
    }

    fn close_pool(
        &self,
        pool: &runmat_execution::PoolHandle,
    ) -> Result<(), runmat_runtime::execution::ExecutionServiceError> {
        let mut current = self.pool.lock().expect("test pool state poisoned");
        match current.as_ref() {
            Some(snapshot) if snapshot.handle == *pool => {
                *current = None;
                Ok(())
            }
            Some(snapshot) if snapshot.handle.scope_id != pool.scope_id => {
                Err(runmat_runtime::execution::ExecutionServiceError::ForeignScope)
            }
            _ => Err(runmat_runtime::execution::ExecutionServiceError::UnknownHandle),
        }
    }

    fn create_future(
        &self,
        call: runmat_runtime::execution::DeferredCall,
    ) -> Result<runmat_execution::FutureHandle, runmat_runtime::execution::ExecutionServiceError>
    {
        self.submitted_revisions
            .lock()
            .expect("test submission revisions poisoned")
            .push(call.program_revision.clone());
        runmat_runtime::execution::RuntimeExecutionServices::create_future(&self.serial, call)
    }

    fn spawn(
        &self,
        future: &runmat_execution::FutureHandle,
    ) -> Result<runmat_execution::TaskHandle, runmat_runtime::execution::ExecutionServiceError>
    {
        runmat_runtime::execution::RuntimeExecutionServices::spawn(&self.serial, future)
    }

    fn inspect_future(
        &self,
        future: &runmat_execution::FutureHandle,
    ) -> Result<
        runmat_execution::ExecutionHandleSnapshot,
        runmat_runtime::execution::ExecutionServiceError,
    > {
        runmat_runtime::execution::RuntimeExecutionServices::inspect_future(&self.serial, future)
    }

    fn inspect_task(
        &self,
        task: &runmat_execution::TaskHandle,
    ) -> Result<
        runmat_execution::ExecutionHandleSnapshot,
        runmat_runtime::execution::ExecutionServiceError,
    > {
        runmat_runtime::execution::RuntimeExecutionServices::inspect_task(&self.serial, task)
    }

    fn claim_next_task_result(
        &self,
        tasks: &[runmat_value::SharedTaskHandle],
    ) -> Result<runmat_execution::TaskResultClaim, runmat_runtime::execution::ExecutionServiceError>
    {
        runmat_runtime::execution::RuntimeExecutionServices::claim_next_task_result(
            &self.serial,
            tasks,
        )
    }

    fn mark_task_result_read(
        &self,
        task: &runmat_execution::TaskHandle,
    ) -> Result<(), runmat_runtime::execution::ExecutionServiceError> {
        runmat_runtime::execution::RuntimeExecutionServices::mark_task_result_read(
            &self.serial,
            task,
        )
    }

    fn begin_await(
        &self,
        value: runmat_value::Value,
    ) -> Result<
        runmat_runtime::execution::AwaitAction,
        runmat_runtime::execution::ExecutionServiceError,
    > {
        runmat_runtime::execution::RuntimeExecutionServices::begin_await(&self.serial, value)
    }

    fn complete_future(
        &self,
        future: runmat_runtime::execution::FutureCompletionRef<'_>,
        result: Result<
            runmat_runtime::execution::RootedValueSequence,
            runmat_runtime::execution::ExecutionServiceError,
        >,
    ) -> Result<(), runmat_runtime::execution::ExecutionServiceError> {
        runmat_runtime::execution::RuntimeExecutionServices::complete_future(
            &self.serial,
            future,
            result,
        )
    }

    fn cancel(
        &self,
        value: &runmat_value::Value,
        reason: runmat_execution::CancellationReason,
    ) -> Result<(), runmat_runtime::execution::ExecutionServiceError> {
        runmat_runtime::execution::RuntimeExecutionServices::cancel(&self.serial, value, reason)
    }

    fn drain_scope(&self, reason: runmat_execution::CancellationReason) {
        runmat_runtime::execution::RuntimeExecutionServices::drain_scope(&self.serial, reason);
    }
}

const DEEP_SEMANTIC_TEST_STACK_BYTES: usize = 32 * 1024 * 1024;
static TIMER_CORE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(crate) struct CwdGuard {
    original: PathBuf,
    // Changing the process working directory is global, so the change holds the
    // filesystem provider lock until the directory is restored (dropped after
    // `Drop::drop` has restored it).
    _filesystem: runmat_filesystem::ProviderOverrideGuard,
}

struct PathStateGuard {
    previous: String,
}

fn cwd_lock() -> runmat_filesystem::ProviderOverrideGuard {
    runmat_filesystem::provider_override_lock()
}

pub(crate) fn with_filesystem_and_gc<T>(test: impl FnOnce() -> T) -> T {
    // Keep the provider locked through the heap reset in GcTestGuard::drop.
    let _filesystem = cwd_lock();
    runmat_gc::gc_test_context(test)
}

impl Drop for CwdGuard {
    fn drop(&mut self) {
        let _ = std::env::set_current_dir(&self.original);
    }
}

impl Drop for PathStateGuard {
    fn drop(&mut self) {
        runmat_runtime::builtins::common::path_state::set_path_string(&self.previous)
            .expect("test search path update");
    }
}

pub(crate) fn push_cwd(path: &Path) -> CwdGuard {
    let filesystem = cwd_lock();
    let original = std::env::current_dir().expect("read cwd");
    std::env::set_current_dir(path).expect("set cwd");
    CwdGuard {
        original,
        _filesystem: filesystem,
    }
}

fn push_path_state(path: &str) -> PathStateGuard {
    let previous = runmat_runtime::builtins::common::path_state::current_path_string();
    runmat_runtime::builtins::common::path_state::set_path_string(path)
        .expect("test search path update");
    PathStateGuard { previous }
}

fn run_deep_semantic_test(f: impl FnOnce() + Send + 'static) {
    let handle = std::thread::Builder::new()
        .name("runmat-core-deep-semantic-test".to_string())
        .stack_size(DEEP_SEMANTIC_TEST_STACK_BYTES)
        .spawn(f)
        .expect("spawn deep semantic test thread");
    if let Err(panic) = handle.join() {
        std::panic::resume_unwind(panic);
    }
}

fn execute_text_request(
    session: &mut RunMatSession,
    source_text: &str,
) -> Result<runmat_runtime::execution::RootedResult<abi::ExecutionOutcome>, RunError> {
    execute_text_request_named_source(session, "<test>", source_text)
}

fn execute_text_request_named_source(
    session: &mut RunMatSession,
    source_name: &str,
    source_text: &str,
) -> Result<runmat_runtime::execution::RootedResult<abi::ExecutionOutcome>, RunError> {
    let request = abi::ExecutionRequest::for_source(
        abi::SourceInput::Text {
            name: source_name.into(),
            text: source_text.to_string(),
        },
        session.compat_mode(),
        abi::HostExecutionPolicy::default(),
        session.workspace_handle(),
    );
    block_on(session.execute_request(request)).result
}

fn execute_path_request(
    session: &mut RunMatSession,
    source_path: &str,
) -> Result<runmat_runtime::execution::RootedResult<abi::ExecutionOutcome>, RunError> {
    let request = abi::ExecutionRequest::for_source(
        abi::SourceInput::Path(source_path.to_string()),
        session.compat_mode(),
        abi::HostExecutionPolicy::default(),
        session.workspace_handle(),
    );
    block_on(session.execute_request(request)).result
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn system_executes_from_ordinary_core_without_a_tokio_caller() {
    assert!(tokio::runtime::Handle::try_current().is_err());
    let _serial = runmat_filesystem::provider_override_lock();
    let _native = runmat_filesystem::replace_provider(std::sync::Arc::new(
        runmat_filesystem::NativeFsProvider,
    ));
    let mut session = RunMatSession::with_options(false, false).expect("session");
    let outcome = execute_text_request(
        &mut session,
        "[status, output] = system('echo runmat'); assert(status == 0); assert(contains(output, 'runmat'));",
    )
    .expect("ordinary Core execution must drive native process I/O");
    assert!(outcome_has_named_upsert(
        &outcome,
        "status",
        &runmat_value::Value::Num(0.0)
    ));
}

/// `class` returns a 1-by-N char row.
fn class_char(name: &str) -> runmat_value::Value {
    runmat_value::Value::CharArray(runmat_value::CharArray::new_row(name))
}

fn outcome_has_named_upsert(
    outcome: &abi::ExecutionOutcome,
    name: &str,
    expected: &runmat_value::Value,
) -> bool {
    let matched = outcome
        .workspace_delta
        .upserts
        .iter()
        .any(|upsert| upsert.name.0 == name && upsert.value == *expected);
    if !matched {
        let actual = outcome
            .workspace_delta
            .upserts
            .iter()
            .find(|upsert| upsert.name.0 == name);
        eprintln!(
            "workspace assertion for {name}: expected {expected}, actual {:?}; diagnostics {:?}",
            actual.map(|upsert| upsert.value.to_string()),
            outcome
                .diagnostics
                .iter()
                .map(|diagnostic| (
                    &diagnostic.code,
                    &diagnostic.message,
                    &diagnostic.span,
                    &diagnostic.callstack,
                ))
                .collect::<Vec<_>>()
        );
    }
    matched
}

fn stdout_text(outcome: &abi::ExecutionOutcome) -> String {
    outcome
        .streams
        .iter()
        .filter(|entry| entry.stream == ExecutionStreamKind::Stdout)
        .map(|entry| entry.text.as_str())
        .collect::<String>()
}

fn is_external_function_call_multi(
    instr: &runmat_vm::Instr,
    expected_arg_count: usize,
    expected_output_count: usize,
) -> bool {
    matches!(
        instr,
        runmat_vm::Instr::CallFunctionMulti {
            identity: runmat_hir::CallableIdentity::ExternalFunction { .. },
            arg_count,
            out_count,
            ..
        } if *arg_count == expected_arg_count && *out_count == expected_output_count
    )
}

fn is_external_function_expand_multi(
    instr: &runmat_vm::Instr,
    expected_output_count: usize,
) -> bool {
    matches!(
        instr,
        runmat_vm::Instr::CallFunctionExpandMultiOutput {
            identity: runmat_hir::CallableIdentity::ExternalFunction { .. },
            out_count,
            ..
        } if *out_count == expected_output_count
    )
}

fn outcome_named_upsert_value<'a>(
    outcome: &'a abi::ExecutionOutcome,
    name: &str,
) -> Option<&'a runmat_value::Value> {
    outcome
        .workspace_delta
        .upserts
        .iter()
        .find(|upsert| upsert.name.0 == name)
        .map(|upsert| &upsert.value)
}

/// A MATLAB character row (`''` is 0x0), as `mfilename` and `class` return.
fn mfilename_char(text: &str) -> runmat_value::Value {
    runmat_value::Value::CharArray(runmat_value::CharArray::literal(text))
}

fn comparable_path_text(path: &str) -> String {
    let path = Path::new(path);
    let canonical = std::fs::canonicalize(path).ok().or_else(|| {
        let parent = std::fs::canonicalize(path.parent()?).ok()?;
        Some(parent.join(path.file_name()?))
    });
    let comparable = canonical.as_deref().unwrap_or(path);
    let mut text = comparable.to_string_lossy().replace('\\', "/");
    if let Some(stripped) = text.strip_prefix("//?/UNC/") {
        text = format!("//{stripped}");
    } else if let Some(stripped) = text.strip_prefix("//?/") {
        text = stripped.to_string();
    }
    while text.contains("/./") {
        text = text.replace("/./", "/");
    }
    #[cfg(windows)]
    {
        text.to_ascii_lowercase()
    }
    #[cfg(not(windows))]
    {
        text
    }
}

fn outcome_has_upsert_name(outcome: &abi::ExecutionOutcome, name: &str) -> bool {
    outcome
        .workspace_delta
        .upserts
        .iter()
        .any(|upsert| upsert.name.0 == name)
}

#[test]
fn captures_basic_workspace_assignments() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let result = execute_text_request(&mut session, "x = 42;").expect("exec succeeds");
    assert!(
        result.workspace_delta.upserts.iter().any(|upsert| {
            matches!(
                &upsert.key,
                abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "x"
            )
        }),
        "workspace snapshot should include assigned variable"
    );
}

#[test]
fn execute_outcome_exposes_runtime_flow() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(&mut session, "1 + 1").expect("exec succeeds");
    assert!(
        matches!(outcome.flow, abi::RuntimeFlow::Single(_)),
        "unsuppressed expression should adapt to a single-value ABI flow"
    );
    assert_eq!(outcome.display_events.len(), 1);
    assert!(outcome.diagnostics.is_empty());
}

#[test]
fn execute_outcome_exposes_workspace_upserts() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(&mut session, "x = 42;").expect("exec succeeds");
    let upsert = outcome
        .workspace_delta
        .upserts
        .iter()
        .find(|upsert| {
            matches!(
                &upsert.key,
                abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "x"
            )
        })
        .expect("ABI workspace delta should expose assigned x");
    assert_eq!(upsert.value, runmat_value::Value::Num(42.0));
}

#[test]
fn execute_text_request_accepts_function_arguments_block_syntax() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x (1,1) double
            end
            y = x * 2;
        end
        r = typed(3);
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(6.0)),
        "arguments block syntax should parse and execute function body"
    );
}

#[test]
fn execute_text_request_accepts_function_arguments_input_block_attribute() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments (Input)
                x (1,1) double
            end
            y = x * 2;
        end
        r = typed(3);
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(6.0)),
        "arguments (Input) block syntax should parse and execute function body"
    );
}

#[test]
fn execute_text_request_enforces_function_arguments_size_and_class() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x (1,1) double
            end
            y = x * 2;
        end
        a = typed(3);
        try, b = typed([1 2]); sid = 'BAD'; catch e, sid = e.identifier; end
        try, c = typed("x"); tid = 'BAD'; catch e, tid = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(6.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "sid",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationSize"
        ))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "tid",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationClass"
        ))
    ));
}

#[test]
fn execute_text_request_rejects_arguments_block_unknown_parameter_declaration() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                z (1,1) double
            end
            y = x * 2;
        end
        r = typed(3);
    "#;
    let err = execute_text_request(&mut session, source).expect_err("expected semantic failure");
    let RunError::Semantic(err) = err else {
        panic!("expected semantic error for invalid arguments declaration");
    };
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:FunctionArgumentValidationUnknown")
    );
}

#[test]
fn execute_text_request_enforces_arguments_must_be_finite_validator() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x (1,1) double mustBeFinite
            end
            y = x * 2;
        end
        a = typed(3);
        try, b = typed(0/0); fid = 'BAD'; catch e, fid = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(6.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "fid",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
}

#[test]
fn execute_text_request_treats_single_token_arguments_constraint_as_class_name() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x mustBeNope
            end
            y = 1;
        end
        try, typed(3); cid = 'BAD'; catch e, cid = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "cid",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationClass"
        ))
    ));
}

#[test]
fn execute_text_request_must_be_finite_accepts_char_and_logical() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x mustBeFinite
            end
            y = 1;
        end
        a = typed('hello');
        b = typed(true);
        try, typed(0/0); zid = 'BAD'; catch e, zid = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "zid",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
}

#[test]
fn execute_text_request_enforces_arguments_must_be_text_validator() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x mustBeText
            end
            y = 1;
        end
        a = typed("hello");
        b = typed('world');
        c = typed({'a', "b"});
        try, typed(3); tid = 'BAD'; catch e, tid = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "c",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "tid",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
}

#[test]
fn execute_text_request_enforces_arguments_must_be_nonempty_validator() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x mustBeNonempty
            end
            y = 1;
        end
        a = typed(3);
        b = typed("");
        try, typed([]); eid1 = 'BAD'; catch e, eid1 = e.identifier; end
        try, typed(''); eid2 = 'BAD'; catch e, eid2 = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "eid1",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "eid2",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
}

#[test]
fn execute_text_request_enforces_arguments_must_be_scalar_or_empty_validator() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x mustBeScalarOrEmpty
            end
            y = 1;
        end
        a = typed(3);
        b = typed([]);
        try, typed([1 2]); eid = 'BAD'; catch e, eid = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "eid",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
}

#[test]
fn execute_text_request_enforces_arguments_must_be_real_validator() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x mustBeReal
            end
            y = 1;
        end
        a = typed(3);
        b = typed(complex(1,0));
        try, typed(complex(1,2)); eid = 'BAD'; catch e, eid = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "eid",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
}

#[test]
fn execute_text_request_enforces_arguments_must_be_integer_validator() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x mustBeInteger
            end
            y = 1;
        end
        a = typed(3);
        b = typed(3.0);
        try, typed(3.5); eid = 'BAD'; catch e, eid = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "eid",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
}

#[test]
fn execute_text_request_enforces_arguments_must_be_positive_validator() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x mustBePositive
            end
            y = 1;
        end
        a = typed(1);
        try, typed(0); eid0 = 'BAD'; catch e, eid0 = e.identifier; end
        try, typed(-2); eidn = 'BAD'; catch e, eidn = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "eid0",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "eidn",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
}

#[test]
fn execute_text_request_enforces_arguments_must_be_nonnegative_validator() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x mustBeNonnegative
            end
            y = 1;
        end
        a = typed(0);
        b = typed(2);
        try, typed(-1); eidn = 'BAD'; catch e, eidn = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "eidn",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
}

#[test]
fn execute_text_request_enforces_arguments_must_be_nonzero_validator() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x mustBeNonzero
            end
            y = 1;
        end
        a = typed(2);
        try, typed(0); eid0 = 'BAD'; catch e, eid0 = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "eid0",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
}

#[test]
fn execute_text_request_enforces_arguments_must_be_nonpositive_validator() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x mustBeNonpositive
            end
            y = 1;
        end
        a = typed(0);
        b = typed(-2);
        try, typed(1); eidp = 'BAD'; catch e, eidp = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "eidp",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
}

#[test]
fn execute_text_request_enforces_arguments_must_be_negative_validator() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x mustBeNegative
            end
            y = 1;
        end
        a = typed(-1);
        try, typed(0); eid0 = 'BAD'; catch e, eid0 = e.identifier; end
        try, typed(2); eidp = 'BAD'; catch e, eidp = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "eid0",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "eidp",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
}

#[test]
fn execute_text_request_enforces_arguments_must_be_greater_than_or_equal_validator() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x mustBeGreaterThanOrEqual(x, 0)
            end
            y = 1;
        end
        a = typed(0);
        b = typed(2);
        try, typed(-1); eidn = 'BAD'; catch e, eidn = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "eidn",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
}

#[test]
fn execute_text_request_enforces_arguments_must_be_less_than_or_equal_validator() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x mustBeLessThanOrEqual(x, 3)
            end
            y = x;
        end
        a = typed(3);
        try, typed(4); eid = 'BAD'; catch e, eid = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(3.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "eid",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
}

#[test]
fn execute_text_request_arguments_validator_threshold_supports_unary_minus_literal() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x mustBeGreaterThanOrEqual(x, -2)
            end
            y = x;
        end
        a = typed(-2);
        try, typed(-3); eid = 'BAD'; catch e, eid = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(-2.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "eid",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
}

#[test]
fn execute_text_request_enforces_arguments_must_be_greater_than_and_less_than_validators() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = gtcheck(x)
            arguments
                x mustBeGreaterThan(x, 1)
            end
            y = x;
        end
        function y = ltcheck(x)
            arguments
                x mustBeLessThan(x, 5)
            end
            y = x;
        end
        a = gtcheck(2);
        b = ltcheck(4);
        try, gtcheck(1); e1 = 'BAD'; catch e, e1 = e.identifier; end
        try, ltcheck(5); e2 = 'BAD'; catch e, e2 = e.identifier; end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(2.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(4.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "e1",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "e2",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:ArgumentValidationFunction"
        ))
    ));
}

#[test]
fn execute_text_request_arguments_block_runs_local_validator() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x (1,1) double {checkPositive}
            end
            y = x * 2;
        end
        function checkPositive(x)
            if x<0, error('Test:Negative','negative'); end
        end
        assert(typed(3)==6);
        id=''; try, typed(-1); catch e, id=e.identifier; end
        assert(strcmp(id,'Test:Negative'));
    "#;
    execute_text_request(&mut session, source).expect("argument declaration contract");
}

#[test]
fn execute_text_request_rejects_arguments_block_unsupported_trailing_syntax() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x (1,1) double < 10
            end
            y = x;
        end
        r = typed(3);
    "#;
    let err = execute_text_request(&mut session, source).expect_err("expected semantic failure");
    let RunError::Semantic(err) = err else {
        panic!("expected semantic error for unsupported arguments syntax");
    };
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:FunctionArgumentValidationUnsupported")
    );
}

#[test]
fn execute_text_request_validates_repeating_and_output_arguments() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x,z)
            arguments (Input, Repeating)
                x double
                z double
            end
            arguments (Output)
                y (1,1) double
            end
            y=numel(x);
            if y>0, y=x{1}+z{1}; return; end
        end
        assert(typed()==0);
        assert(typed(3,4,5,6)==7);
        id=''; try, typed(3); catch e, id=e.identifier; end
        assert(strcmp(id,'RunMat:NotEnoughInputs'));
        id=''; try, typed([1 2],4); catch e, id=e.identifier; end
        assert(strcmp(id,'RunMat:OutputValidationSize'));
    "#;
    execute_text_request(&mut session, source).expect("argument declaration contract");
}

#[test]
fn execute_text_request_arguments_block_binds_named_options() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(opts)
            arguments
                opts.Name (1,1) double = 1
            end
            y = opts.Name;
        end
        assert(typed()==1);
        assert(typed(Name=3)==3);
        id=''; try, typed(Other=2); catch e, id=e.identifier; end
        assert(strcmp(id,'RunMat:UnknownOption'));
    "#;
    execute_text_request(&mut session, source).expect("argument declaration contract");
}

#[test]
fn execute_text_request_rejects_arguments_block_duplicate_declarations() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x (1,1) double
                x (1,1) double
            end
            y = x * 2;
        end
        r = typed(3);
    "#;
    let err = execute_text_request(&mut session, source).expect_err("expected semantic failure");
    let RunError::Semantic(err) = err else {
        panic!("expected semantic error for duplicate arguments declarations");
    };
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:FunctionArgumentValidationDuplicate")
    );
}

#[test]
fn execute_text_request_supports_arguments_default_for_omitted_input() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x (1,1) double = 3
            end
            y = x * 2;
        end
        a = typed();
        b = typed(4);
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(6.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(8.0)
    ));
}

#[test]
fn execute_text_request_supports_arguments_signed_numeric_default_for_omitted_input() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x (1,1) double = -3
            end
            y = x * 2;
        end
        a = typed();
        b = typed(4);
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(-6.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(8.0)
    ));
}

#[test]
fn execute_text_request_evaluates_arguments_default_on_omission() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x (1,1) double = nextValue()
            end
            y = x * 2;
        end
        function v = nextValue()
            persistent count
            if isempty(count), count=0; end
            count=count+1;
            v=count;
        end
        assert(typed()==2);
        assert(typed(9)==18);
        assert(typed()==4);
    "#;
    execute_text_request(&mut session, source).expect("argument declaration contract");
}

#[test]
fn execute_text_request_supports_arguments_empty_array_default_for_omitted_input() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function y = typed(x)
            arguments
                x = []
            end
            y = isempty(x);
        end
        function y = rowText(x)
            arguments
                x (1,:) string = []
            end
            assert(isstring(x));
            y = size(x);
        end
        assert(isequal(rowText(),[1 0]));
        assert(isequal(rowText([]),[1 0]));
        assert(isequal(rowText('abc'),[1 1]));
        a = typed();
        b = typed(4);
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Bool(true)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Bool(false)
    ));
}

#[test]
fn execute_text_request_supports_multi_assign_index_cell_targets() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function varargout = pair(x)
            varargout{1} = x + 1;
            varargout{2} = x + 2;
        end
        [a, b] = pair(5);
        c = {0, 0};
        [c{1}, c{2}] = pair(10);
        d = c{1};
        e = c{2};
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(6.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(7.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "d",
        &runmat_value::Value::Num(11.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "e",
        &runmat_value::Value::Num(12.0)
    ));
}

#[test]
fn execute_text_request_supports_cell_brace_range_assignment_from_multi_output_call() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        c = {0, 0};
        [c{1:2}] = pair(10);
        a = c{1};
        b = c{2};
        function varargout = pair(x)
            varargout{1} = x + 1;
            varargout{2} = x + 2;
        end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(11.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(12.0)
    ));
    let bare = execute_text_request(&mut session, "c{1:2} = pair(20);")
        .expect("bare assignment reports its language error");
    assert!(
        bare.diagnostics
            .iter()
            .any(|diagnostic| { diagnostic.code == "RunMat:CellAssignmentArityMismatch" }),
        "bare assignment must not request multiple outputs: {:?}",
        bare.diagnostics
    );
}

#[test]
fn execute_text_request_supports_nested_varargout_forwarding_with_nargout_slice() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        [a,b] = outer(5);
        function varargout = outer(x)
            [varargout{1:nargout}] = inner(x);
            function varargout = inner(v)
                varargout{1} = v + 1;
                varargout{2} = v + 2;
            end
        end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(6.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(7.0)
    ));
}

#[test]
fn execute_text_request_supports_nested_varargout_forwarding_with_nargout_slice_via_feval() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        [a,b] = outer(5);
        function varargout = outer(x)
            [varargout{1:nargout}] = feval('pair', x);
        end
        function varargout = pair(v)
            varargout{1} = v + 10;
            varargout{2} = v + 20;
        end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(15.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(25.0)
    ));
}

#[test]
fn execute_text_request_supports_nested_varargout_forwarding_with_nargout_slice_via_nested_feval() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        [a,b] = outer(5);
        function varargout = outer(x)
            [varargout{1:nargout}] = feval(@inner, x);
            function varargout = inner(v)
                varargout{1} = v + 10;
                varargout{2} = v + 20;
            end
        end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(15.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(25.0)
    ));
}

#[test]
fn execute_text_request_supports_direct_recursive_function() {
    run_deep_semantic_test(|| {
        let mut session = RunMatSession::with_options(false, false).expect("session init");
        let source = r#"
            y = fact(5);
            function out = fact(n)
                if n <= 1
                    out = 1;
                else
                    out = n * fact(n - 1);
                end
            end
        "#;
        let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
        assert!(outcome_has_named_upsert(
            &outcome,
            "y",
            &runmat_value::Value::Num(120.0)
        ));
    });
}

#[test]
fn execute_text_request_supports_dynamic_recursive_function_routes() {
    run_deep_semantic_test(|| {
        let mut session = RunMatSession::with_options(false, false).expect("session init");
        let source = r#"
            h = @fact_handle;
            a = h(5);
            b = feval('fact_feval', 5);
            function out = fact_handle(n)
                if n <= 1
                    out = 1;
                else
                    out = n * fact_handle(n - 1);
                end
            end
            function out = fact_feval(n)
                if n <= 1
                    out = 1;
                else
                    out = n * feval('fact_feval', n - 1);
                end
            end
        "#;
        let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
        assert!(outcome_has_named_upsert(
            &outcome,
            "a",
            &runmat_value::Value::Num(120.0)
        ));
        assert!(outcome_has_named_upsert(
            &outcome,
            "b",
            &runmat_value::Value::Num(120.0)
        ));
    });
}

#[test]
fn execute_text_request_supports_arity_check_helpers() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        ok = guarded(1, 2, 3);
        try
            too_many_input(1, 2);
            id_in = "NOERR";
        catch e
            id_in = e.identifier;
        end
        try
            one = needs_two_outputs();
            id_out_low = "NOERR";
        catch e
            id_out_low = e.identifier;
        end
        try
            [a, b] = one_output_only();
            id_out_high = "NOERR";
        catch e
            id_out_high = e.identifier;
        end

        function y = guarded(a, b, varargin)
            narginchk(2, Inf);
            nargoutchk(1, 1);
            y = a + b + length(varargin);
        end

        function y = too_many_input(a, varargin)
            narginchk(1, 1);
            y = a;
        end

        function [a, b] = needs_two_outputs()
            nargoutchk(2, 2);
            a = 1;
            b = 2;
        end

        function varargout = one_output_only()
            nargoutchk(0, 1);
            varargout{1} = 1;
        end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "ok",
        &runmat_value::Value::Num(4.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "id_in",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:TooManyInputs"))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "id_out_low",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:NotEnoughOutputs"
        ))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "id_out_high",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:TooManyOutputs"))
    ));
}

#[test]
fn execute_text_request_supports_dynamic_arity_check_helpers() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        ok = guarded_inputs(1, 2);
        one = guarded_outputs(1);
        try
            guarded_inputs(1, 2, 3);
            in_eid = "BAD";
        catch e
            in_eid = e.identifier;
        end
        try
            [a, b] = guarded_outputs(1);
            out_eid = "BAD";
        catch e
            out_eid = e.identifier;
        end

        function y = guarded_inputs(a, varargin)
            checker = @narginchk;
            feval(checker, 1, 2);
            y = a;
        end

        function [a, b] = guarded_outputs(x)
            checker = @nargoutchk;
            feval(checker, 1, 1);
            a = x;
            b = x;
        end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "ok",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "one",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "in_eid",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:TooManyInputs"))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "out_eid",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:TooManyOutputs"))
    ));
}

#[test]
fn execute_path_request_supports_mfilename_name_and_fullpath() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let source_path = tmp.path().join("named_source.m");
    std::fs::write(
        &source_path,
        r#"
        name = mfilename();
        full = mfilename("fullpath");
        fallback = mfilename("not-a-mode");
    "#,
    )
    .expect("write source");
    // The session resolves the script to its real path (on macOS the temporary
    // folder /var is a link to /private/var), so mfilename names that file in
    // its ordinary spelling (on Windows without the `\\?\` prefix that
    // canonicalize adds), as MATLAB reports it.
    let mut expected_full = runmat_filesystem::ordinary_host_path(
        &std::fs::canonicalize(&source_path).expect("real source path"),
    );
    expected_full.set_extension("");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute path source");
    assert!(outcome_has_named_upsert(
        &outcome,
        "name",
        &mfilename_char("named_source")
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "fallback",
        &mfilename_char("named_source")
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "full",
        &mfilename_char(expected_full.to_string_lossy().as_ref())
    ));
}

#[test]
fn execute_path_request_supports_mfilename_class_option_for_static_method() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("C.m"),
        r#"
classdef C
  methods(Static)
    function cls = who()
      cls = mfilename("class");
    end
  end
end
"#,
    )
    .expect("write class source");
    let source_path = tmp.path().join("main.m");
    std::fs::write(
        &source_path,
        r#"
        cls = C.who();
        outside = mfilename("class");
    "#,
    )
    .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute path source");
    assert!(outcome_has_named_upsert(
        &outcome,
        "cls",
        &mfilename_char("C")
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "outside",
        &mfilename_char("")
    ));
}

#[test]
fn execute_path_request_supports_mfilename_for_private_package_and_class_folder_helpers() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("private")).expect("create private dir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::create_dir_all(tmp.path().join("@C")).expect("create class-folder dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("private/private_where.m"),
        r#"
        function [name, full] = private_where()
            name = mfilename();
            full = mfilename("fullpath");
        end
        "#,
    )
    .expect("write private helper");
    std::fs::write(
        tmp.path().join("+pkg/whereami.m"),
        r#"
        function [name, full] = whereami()
            name = mfilename();
            full = mfilename("fullpath");
        end
        "#,
    )
    .expect("write package helper");
    std::fs::write(
        tmp.path().join("@C/whereami.m"),
        r#"
        function [name, full] = whereami()
            name = mfilename();
            full = mfilename("fullpath");
        end
        "#,
    )
    .expect("write class-folder helper");
    let main_path = tmp.path().join("main.m");
    std::fs::write(
        &main_path,
        r#"
        [private_name, private_full] = private_where();
        [package_name, package_full] = pkg.whereami();
        bare_name = pkg.whereami;
        assert(strcmp(bare_name,package_name));
        [class_name, class_full] = C.whereami();
        "#,
    )
    .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let source_root = std::env::current_dir().expect("read temp cwd");
    let outcome = execute_path_request(&mut session, "main.m").expect("exec");
    let assert_named = |name: &str, expected: runmat_value::Value| {
        assert!(
            outcome_has_named_upsert(&outcome, name, &expected),
            "expected {name}={expected:?}; upserts={:?}; diagnostics={:?}",
            outcome.workspace_delta.upserts,
            outcome.diagnostics
        );
    };
    let assert_named_path = |name: &str, expected: PathBuf| {
        let actual = outcome_named_upsert_value(&outcome, name)
            .and_then(|value| {
                if let runmat_value::Value::CharArray(text) = value {
                    text.row_string()
                } else {
                    None
                }
            })
            .unwrap_or_else(|| {
                panic!(
                    "expected {name} to contain a string path; upserts={:?}; diagnostics={:?}",
                    outcome.workspace_delta.upserts, outcome.diagnostics
                )
            });
        let expected = expected.to_string_lossy().to_string();
        assert_eq!(
            comparable_path_text(&actual),
            comparable_path_text(&expected),
            "expected {name} path {expected:?}, got {actual:?}; upserts={:?}; diagnostics={:?}",
            outcome.workspace_delta.upserts,
            outcome.diagnostics
        );
    };

    assert_named("private_name", mfilename_char("private_where"));
    assert_named_path("private_full", source_root.join("./private/private_where"));
    assert_named("package_name", mfilename_char("whereami"));
    assert_named_path("package_full", source_root.join("./+pkg/whereami"));
    assert_named("class_name", mfilename_char("whereami"));
    assert_named_path("class_full", source_root.join("./@C/whereami"));
}

#[test]
fn execute_text_request_supports_functions_metadata_builtin() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        by_text = str2func("@(x)x+1");
        assert(by_text(1)==2 && feval(by_text,4)==5);
        hidden_value = 19;
        captures = false;
        try
            detached = str2func('@(x)x+hidden_value');
            captures = detached(1)==20;
        catch
            captures = false;
        end
        assert(~captures);
        rejected = false;
        try
            bad = str2func('@(x)x; disp(1)');
        catch
            rejected = true;
        end
        assert(rejected);
        from_text = functions(str2func("sin"));
        text_name = getfield(from_text, "function");
        text_type = from_text.type;
        local_handle = @local_id;
        local_info = functions(local_handle);
        local_name = getfield(local_info, "function");
        anon_info = functions(@(x) x + 1);
        anon_type = anon_info.type;

        function y = local_id(x)
            y = x;
        end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "text_name",
        &runmat_value::Value::String("sin".into())
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "text_type",
        &runmat_value::Value::String("simple".into())
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "local_name",
        &runmat_value::Value::String("local_id".into())
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "anon_type",
        &runmat_value::Value::String("anonymous".into())
    ));
}

#[test]
fn execute_text_request_supports_inputname_builtin() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        alpha = 10;
        beta = 20;
        n1 = probe(alpha, alpha + 1, 7, beta);
        [f1, f2] = feval(@probe2, beta, beta + 1);

        function a = probe(x, y, z, w)
            a = inputname(1);
        end

        function [a, b] = probe2(x, y)
            a = inputname(1);
            b = inputname(2);
        end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "n1",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("alpha"))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "f1",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("beta"))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "f2",
        &runmat_value::Value::CharArray(
            runmat_value::CharArray::from_code_units(Vec::new(), 0, 0).unwrap()
        )
    ));
}

#[test]
fn execute_path_request_supports_inputname_for_sibling_package_and_class_methods() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::write(
        tmp.path().join("probe.m"),
        r#"
        function a = probe(x, y, z, w)
            a = inputname(1);
        end
        "#,
    )
    .expect("write sibling probe");
    std::fs::write(
        tmp.path().join("+pkg/probe.m"),
        r#"
        function a = probe(x, y)
            a = inputname(1);
        end
        "#,
    )
    .expect("write package probe");
    std::fs::write(
        tmp.path().join("C.m"),
        r#"
classdef C
  methods(Static)
    function a = probe(cls, x, y)
      a = inputname(1);
    end
  end
end
"#,
    )
    .expect("write class source");
    let main_path = tmp.path().join("main.m");
    std::fs::write(
        &main_path,
        r#"
        alpha = 10;
        beta = 20;
        s1 = probe(alpha, alpha + 1, 7, beta);
        p1 = pkg.probe(beta, beta + 1);
        c1 = C.probe(alpha, beta + 1);
        "#,
    )
    .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome =
        execute_path_request(&mut session, main_path.to_string_lossy().as_ref()).expect("exec");
    let assert_named = |name: &str, expected: runmat_value::Value| {
        assert!(
            outcome_has_named_upsert(&outcome, name, &expected),
            "expected {name}={expected:?}; upserts={:?}; diagnostics={:?}",
            outcome.workspace_delta.upserts,
            outcome.diagnostics
        );
    };
    let chars = |text: &str| runmat_value::Value::CharArray(runmat_value::CharArray::new_row(text));
    assert_named("s1", chars("alpha"));
    assert_named("p1", chars("beta"));
    assert_named("c1", chars("C"));
}

#[test]
fn execute_text_request_inputname_handles_nested_and_expanded_arguments() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        alpha = 10;
        beta = 20;
        nested_name = outer(alpha);
        cells = {beta};
        expanded_name = probe(cells{:});
        expanded_feval_name = feval(@probe, cells{:});

        function name = outer(x)
            name = inner(x);
            function out = inner(y)
                out = inputname(1);
            end
        end

        function out = probe(x)
            out = inputname(1);
        end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "nested_name",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("x"))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "expanded_name",
        &runmat_value::Value::CharArray(
            runmat_value::CharArray::from_code_units(Vec::new(), 0, 0).unwrap()
        )
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "expanded_feval_name",
        &runmat_value::Value::CharArray(
            runmat_value::CharArray::from_code_units(Vec::new(), 0, 0).unwrap()
        )
    ));
}

#[test]
fn execute_text_request_supports_localfunctions_builtin() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        handles = localfunctions();
        h1 = handles{1};
        h2 = handles{2};
        total = feval(h1, 5) + feval(h2, 5);

        function y = helper_one(x)
            y = x + 1;
        end

        function y = helper_two(x)
            y = x + 2;
        end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "total",
        &runmat_value::Value::Num(13.0)
    ));
}

#[test]
fn execute_request_supports_command_syntax_rewrites_through_semantic_pipeline() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = block_on(session.execute_request(abi::ExecutionRequest {
        source: abi::SourceInput::Text {
            name: "command-syntax-semantic.m".into(),
            text: "mean rev\nassert(ans == 111); hold on; h = true; axis off;".to_string(),
        },
        compatibility: CompatMode::Matlab,
        host_policy: abi::HostExecutionPolicy::default(),
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: abi::WorkspaceHandle(uuid::Uuid::from_u128(17)),
    }))
    .result
    .expect("command syntax should execute");
    let h_is_logical_scalar = outcome.workspace_delta.upserts.iter().any(|upsert| {
        if upsert.name.0 != "h" {
            return false;
        }
        match &upsert.value {
            runmat_value::Value::Bool(_) => true,
            runmat_value::Value::LogicalArray(array) => array.shape == vec![1, 1],
            _ => false,
        }
    });
    assert!(
        h_is_logical_scalar,
        "semantic command rewriting should preserve adjacent logical assignment; outcome={outcome:?}"
    );
}

#[test]
fn execute_text_request_resolves_bare_tic_toc_as_zero_arg_builtins() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        tic;
        pause(0.001);
        toc;

        tic();
        elapsedParen = toc();

        tic
        elapsedBare = toc;

        timerVal = tic();
        elapsedHandle = toc(timerVal);
        elapsedDrain = toc();
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    let stdout = stdout_text(&outcome);
    assert_eq!(stdout.lines().count(), 1, "{stdout:?}");
    assert!(stdout.starts_with("Elapsed time is "), "{stdout:?}");
    assert!(stdout.ends_with(" seconds.\n"), "{stdout:?}");
    assert!(!stdout.contains("ans =") && !stdout.contains("timerVal ="));
    for name in [
        "elapsedParen",
        "elapsedBare",
        "elapsedHandle",
        "elapsedDrain",
    ] {
        let elapsed = outcome.workspace_delta.upserts.iter().find_map(|upsert| {
            if upsert.name.0 != name {
                return None;
            }
            match upsert.value {
                runmat_value::Value::Num(value) => Some(value),
                _ => None,
            }
        });
        let elapsed = elapsed.unwrap_or_else(|| panic!("{name} should be a numeric binding"));
        assert!(
            elapsed >= 0.0,
            "{name} should be a nonnegative elapsed time, got {elapsed}"
        );
    }
}

#[test]
fn execute_request_rejects_command_syntax_in_strict_mode() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let err = block_on(session.execute_request(abi::ExecutionRequest {
        source: abi::SourceInput::Text {
            name: "command-syntax-strict.m".into(),
            text: "hold on".to_string(),
        },
        compatibility: CompatMode::Strict,
        host_policy: abi::HostExecutionPolicy::default(),
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: abi::WorkspaceHandle(uuid::Uuid::from_u128(18)),
    }))
    .result
    .expect_err("strict compatibility should reject command syntax");
    let RunError::Syntax(syntax) = err else {
        panic!("expected syntax error for strict command syntax rejection");
    };
    assert!(
        syntax
            .message
            .contains("Command syntax is disabled in strict compatibility mode"),
        "unexpected strict-mode command syntax error: {}",
        syntax.message
    );
}

#[test]
fn execute_request_supports_warning_off_all_command_rewrite() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = block_on(session.execute_request(abi::ExecutionRequest {
        source: abi::SourceInput::Text {
            name: "command-warning-off-all.m".into(),
            text: "warning off all; warning('hello from test'); ok = 1;".to_string(),
        },
        compatibility: CompatMode::Matlab,
        host_policy: abi::HostExecutionPolicy::default(),
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: abi::WorkspaceHandle(uuid::Uuid::from_u128(19)),
    }))
    .result
    .expect("warning command syntax should execute");
    assert!(outcome_has_named_upsert(
        &outcome,
        "ok",
        &runmat_value::Value::Num(1.0)
    ));
}

#[test]
fn execute_request_supports_clearvars_name_command_rewrite() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = block_on(
        session.execute_request(abi::ExecutionRequest {
            source: abi::SourceInput::Text {
                name: "command-clearvars-name.m".into(),
                text: "x = 1; y = 2; clearvars x; ex = exist('x', 'var'); ey = exist('y', 'var');"
                    .to_string(),
            },
            compatibility: CompatMode::Matlab,
            host_policy: abi::HostExecutionPolicy::default(),
            requested_outputs: runmat_hir::RequestedOutputCount::Zero,
            workspace: abi::WorkspaceHandle(uuid::Uuid::from_u128(20)),
        }),
    )
    .result
    .expect("clearvars command syntax should execute");
    assert!(outcome_has_named_upsert(
        &outcome,
        "ex",
        &runmat_value::Value::Num(0.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "ey",
        &runmat_value::Value::Num(1.0)
    ));
}

#[test]
fn execute_request_supports_close_all_command_rewrite() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = block_on(session.execute_request(abi::ExecutionRequest {
        source: abi::SourceInput::Text {
            name: "command-close-all.m".into(),
            text: "close all; ok = 1;".to_string(),
        },
        compatibility: CompatMode::Matlab,
        host_policy: abi::HostExecutionPolicy::default(),
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: abi::WorkspaceHandle(uuid::Uuid::from_u128(21)),
    }))
    .result
    .expect("close all command syntax should execute");
    assert!(outcome_has_named_upsert(
        &outcome,
        "ok",
        &runmat_value::Value::Num(1.0)
    ));
}

#[test]
fn execute_request_supports_bare_close_without_current_figure() {
    let _guard = runmat_runtime::builtins::plotting::lock_plot_test_context();
    runmat_runtime::builtins::plotting::reset_plot_state();
    assert!(runmat_runtime::builtins::plotting::figure_handles().is_empty());

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(&mut session, "clc; clear; close; ok = 1;")
        .expect("bare close should be safe when no figures exist");
    assert!(outcome_has_named_upsert(
        &outcome,
        "ok",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(runmat_runtime::builtins::plotting::figure_handles().is_empty());
}

#[test]
fn execute_request_supports_clearvars_except_command_rewrite() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = block_on(session.execute_request(abi::ExecutionRequest {
        source: abi::SourceInput::Text {
            name: "command-clearvars-except.m".into(),
            text:
                "x = 1; y = 2; z = 3; clearvars -except y; ex = exist('x', 'var'); ey = exist('y', 'var'); ez = exist('z', 'var');"
                    .to_string(),
        },
        compatibility: CompatMode::Matlab,
        host_policy: abi::HostExecutionPolicy::default(),
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: abi::WorkspaceHandle(uuid::Uuid::from_u128(22)),
    }))
    .result
    .expect("clearvars -except command syntax should execute");
    assert!(outcome_has_named_upsert(
        &outcome,
        "ex",
        &runmat_value::Value::Num(0.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "ey",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "ez",
        &runmat_value::Value::Num(0.0)
    ));
}

#[test]
fn execute_request_rejects_clearvars_except_without_names_command_rewrite() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = block_on(session.execute_request(abi::ExecutionRequest {
        source: abi::SourceInput::Text {
            name: "command-clearvars-except-missing.m".into(),
            text: "clearvars -except".to_string(),
        },
        compatibility: CompatMode::Matlab,
        host_policy: abi::HostExecutionPolicy::default(),
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: abi::WorkspaceHandle(uuid::Uuid::from_u128(23)),
    }))
    .result
    .expect("request should complete with runtime diagnostic");
    assert!(
        outcome.diagnostics.iter().any(|diag| diag
            .message
            .contains("clearvars: -except requires at least one variable name"),),
        "missing clearvars -except diagnostic: {:?}",
        outcome.diagnostics
    );
}

#[test]
fn compile_input_lowers_print_command_dash_and_dotted_args_to_semantic_builtin_call() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let prepared = session
        .compile_input("print -dpng out.v1;")
        .expect("print command syntax should compile");

    assert!(
        prepared.bytecode.layout.is_some(),
        "print command syntax should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::LoadString(s) if s == "-dpng")),
        "print command should carry '-dpng' as a semantic string argument"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::LoadString(s) if s == "out.v1")),
        "print command should carry dotted filename token as a semantic string argument"
    );
    assert!(
        prepared.bytecode.instructions.iter().any(
            |instr| matches!(instr, runmat_vm::Instr::CallBuiltinMulti(name, 2, _) if name == "print")
        ),
        "print command should lower to builtin dispatch with two normalized arguments"
    );
}

#[test]
fn compile_input_lowers_format_command_keyword_to_semantic_builtin_call() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let prepared = session
        .compile_input("format long;")
        .expect("format command syntax should compile");

    assert!(
        prepared.bytecode.layout.is_some(),
        "format command syntax should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::LoadString(s) if s == "long")),
        "format command should carry normalized keyword as semantic string argument"
    );
    assert!(
        prepared.bytecode.instructions.iter().any(
            |instr| matches!(instr, runmat_vm::Instr::CallBuiltinMulti(name, 1, _) if name == "format")
        ),
        "format command should lower to builtin dispatch with one normalized argument"
    );
}

#[test]
fn execute_request_supports_format_command_rewrite_through_semantic_pipeline() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = block_on(session.execute_request(abi::ExecutionRequest {
        source: abi::SourceInput::Text {
            name: "command-format-long.m".into(),
            text: "format long; x = 1;".to_string(),
        },
        compatibility: CompatMode::Matlab,
        host_policy: abi::HostExecutionPolicy::default(),
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: abi::WorkspaceHandle(uuid::Uuid::from_u128(24)),
    }))
    .result
    .expect("format command syntax should execute");
    assert!(outcome_has_named_upsert(
        &outcome,
        "x",
        &runmat_value::Value::Num(1.0)
    ));
}

#[test]
fn compile_input_lowers_grid_command_keyword_to_semantic_builtin_call() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let prepared = session
        .compile_input("grid on;")
        .expect("grid command syntax should compile");

    assert!(
        prepared.bytecode.layout.is_some(),
        "grid command syntax should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::LoadString(s) if s == "on")),
        "grid command should carry normalized keyword as semantic string argument"
    );
    assert!(
        prepared.bytecode.instructions.iter().any(
            |instr| matches!(instr, runmat_vm::Instr::CallBuiltinMulti(name, 1, _) if name == "grid")
        ),
        "grid command should lower to builtin dispatch with one normalized argument"
    );
}

#[test]
fn compile_input_lowers_box_command_keyword_to_semantic_builtin_call() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let prepared = session
        .compile_input("box off;")
        .expect("box command syntax should compile");

    assert!(
        prepared.bytecode.layout.is_some(),
        "box command syntax should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::LoadString(s) if s == "off")),
        "box command should carry normalized keyword as semantic string argument"
    );
    assert!(
        prepared.bytecode.instructions.iter().any(
            |instr| matches!(instr, runmat_vm::Instr::CallBuiltinMulti(name, 1, _) if name == "box")
        ),
        "box command should lower to builtin dispatch with one normalized argument"
    );
}

#[test]
fn compile_input_lowers_axis_command_keyword_to_semantic_builtin_call() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let prepared = session
        .compile_input("axis tight;")
        .expect("axis command syntax should compile");

    assert!(
        prepared.bytecode.layout.is_some(),
        "axis command syntax should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::LoadString(s) if s == "tight")),
        "axis command should carry normalized keyword as semantic string argument"
    );
    assert!(
        prepared.bytecode.instructions.iter().any(
            |instr| matches!(instr, runmat_vm::Instr::CallBuiltinMulti(name, 1, _) if name == "axis")
        ),
        "axis command should lower to builtin dispatch with one normalized argument"
    );
}

#[test]
fn compile_input_lowers_colormap_command_keyword_to_semantic_builtin_call() {
    for colormap_name in [
        "parula", "viridis", "plasma", "inferno", "magma", "turbo", "jet", "hot", "cool", "spring",
        "summer", "autumn", "winter", "gray", "grey", "bone", "copper", "pink", "lines",
    ] {
        let mut session = RunMatSession::with_options(false, false).expect("session init");
        let source = format!("colormap {colormap_name};");
        let prepared = session
            .compile_input(&source)
            .unwrap_or_else(|err| panic!("{source}: colormap command syntax failed: {err:?}"));

        assert!(
            prepared.bytecode.layout.is_some(),
            "{source}: colormap command syntax should compile through semantic HIR/MIR/VM"
        );
        assert!(
            prepared
                .bytecode
                .instructions
                .iter()
                .any(|instr| matches!(instr, runmat_vm::Instr::LoadString(s) if s == colormap_name)),
            "{source}: colormap command should carry normalized keyword as semantic string argument"
        );
        assert!(
            prepared.bytecode.instructions.iter().any(
                |instr| matches!(instr, runmat_vm::Instr::CallBuiltinMulti(name, 1, _) if name == "colormap")
            ),
            "{source}: colormap command should lower to builtin dispatch with one normalized argument"
        );
    }
}

#[test]
fn compile_input_rejects_unsupported_hsv_colormap_command_keyword() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let err = match session.compile_input("colormap hsv;") {
        Ok(_) => panic!("unsupported hsv colormap command syntax should fail"),
        Err(err) => err,
    };
    let RunError::Syntax(syntax) = err else {
        panic!("expected syntax error for unsupported colormap command keyword");
    };
    assert!(
        syntax
            .message
            .contains("'colormap' command syntax does not support 'hsv'"),
        "unexpected colormap hsv syntax error: {}",
        syntax.message
    );
}

#[test]
fn compile_input_lowers_shading_command_keyword_to_semantic_builtin_call() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let prepared = session
        .compile_input("shading interp;")
        .expect("shading command syntax should compile");

    assert!(
        prepared.bytecode.layout.is_some(),
        "shading command syntax should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::LoadString(s) if s == "interp")),
        "shading command should carry normalized keyword as semantic string argument"
    );
    assert!(
        prepared.bytecode.instructions.iter().any(
            |instr| matches!(instr, runmat_vm::Instr::CallBuiltinMulti(name, 1, _) if name == "shading")
        ),
        "shading command should lower to builtin dispatch with one normalized argument"
    );
}

#[test]
fn compile_input_lowers_colorbar_command_without_args_to_semantic_builtin_call() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let prepared = session
        .compile_input("colorbar;")
        .expect("colorbar command syntax should compile");

    assert!(
        prepared.bytecode.layout.is_some(),
        "colorbar command syntax should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared.bytecode.instructions.iter().any(
            |instr| matches!(instr, runmat_vm::Instr::CallBuiltinMulti(name, 0, _) if name == "colorbar")
        ),
        "colorbar command without args should lower to builtin dispatch with zero arguments"
    );
}

#[test]
fn compile_input_lowers_colorbar_command_keyword_to_semantic_builtin_call() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let prepared = session
        .compile_input("colorbar off;")
        .expect("colorbar command syntax should compile");

    assert!(
        prepared.bytecode.layout.is_some(),
        "colorbar command syntax should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::LoadString(s) if s == "off")),
        "colorbar command should carry normalized keyword as semantic string argument"
    );
    assert!(
        prepared.bytecode.instructions.iter().any(
            |instr| matches!(instr, runmat_vm::Instr::CallBuiltinMulti(name, 1, _) if name == "colorbar")
        ),
        "colorbar command with keyword should lower to builtin dispatch with one argument"
    );
}

#[test]
fn compile_input_rewrites_ident_paren_call_to_index_when_binding_shadows_callable() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "foo = [10, 20, 30]; y = foo(2);";
    let prepared = session
        .compile_input(source)
        .expect("binding-shadowed paren call should compile");

    assert!(
        prepared.bytecode.layout.is_some(),
        "binding-shadowed paren call should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::Index(1))),
        "binding-shadowed paren call should lower to index bytecode"
    );
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CallBuiltinMulti(name, _, _) if name == "foo"
        )),
        "binding-shadowed paren call must not lower as callable dispatch"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "20"
    }));
}

#[test]
fn execute_outcome_exposes_workspace_removals_and_effects() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(&mut session, "x = 1; y = 2;").expect("seed workspace");
    let outcome = execute_text_request(&mut session, "clear x;").expect("clear succeeds");

    assert!(outcome.workspace_delta.removals.iter().any(|binding| {
        binding.name.0 == "x" && matches!(&binding.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "x")
    }));
    assert!(!outcome.workspace_delta.removals.iter().any(|binding| {
        binding.name.0 == "y" || matches!(&binding.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
    }));
    assert!(outcome.effects.iter().any(|effect| {
        matches!(
            effect,
            abi::ObservedEffect::Workspace(abi::WorkspaceEffectKind::Clear)
        )
    }));
}

#[test]
fn execute_request_uses_request_workspace_handle() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let workspace = abi::WorkspaceHandle(uuid::Uuid::from_u128(7));
    let outcome = block_on(session.execute_request(abi::ExecutionRequest {
        source: abi::SourceInput::Text {
            name: "request-test.m".into(),
            text: "requested = 7;".to_string(),
        },
        compatibility: CompatMode::Matlab,
        host_policy: abi::HostExecutionPolicy::default(),
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace,
    }))
    .result
    .expect("exec succeeds");

    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(
            &upsert.key,
            abi::WorkspaceBindingKey::SourceBinding { binding, .. }
                if binding.0 == "requested"
        )
    }));
}

#[test]
fn execute_request_honors_zero_requested_outputs() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = block_on(session.execute_request(abi::ExecutionRequest {
        source: abi::SourceInput::Text {
            name: "request-zero-output.m".into(),
            text: "1 + 1".to_string(),
        },
        compatibility: CompatMode::Matlab,
        host_policy: abi::HostExecutionPolicy::default(),
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: abi::WorkspaceHandle(uuid::Uuid::from_u128(9)),
    }))
    .result
    .expect("exec succeeds");

    assert!(outcome.flow.is_no_value());
    assert_eq!(outcome.display_events.len(), 1);
}

#[test]
fn execute_request_path_error_returns_resolved_source_context() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let dir = tempfile::tempdir().expect("tempdir");
    let source_path = dir.path().join("source-context-error.m");
    let source_text = "missing_name_for_source_context\nx = 1;\n";
    std::fs::write(&source_path, source_text).expect("write test source");
    let source_path = source_path.to_string_lossy().to_string();

    let response = block_on(session.execute_request(abi::ExecutionRequest {
        source: abi::SourceInput::Path(source_path.clone()),
        compatibility: CompatMode::Matlab,
        host_policy: abi::HostExecutionPolicy::default(),
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: abi::WorkspaceHandle(uuid::Uuid::from_u128(25)),
    }));

    assert_eq!(response.source_context.source_name(), source_path);
    assert_eq!(response.source_context.source_text(), Some(source_text));
    assert!(matches!(
        response.source_context.identity,
        Some(abi::SourceIdentity::PathAndContentHash { .. })
    ));
    // MATLAB resolves the bare name when the statement runs, so the failure
    // is a run-time diagnostic on the outcome.
    let outcome = response
        .result
        .expect("runtime failures are returned as outcome diagnostics");
    let diagnostic = outcome
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.severity == abi::DiagnosticSeverity::Error)
        .expect("undefined name should fail");
    assert_eq!(diagnostic.code, "MATLAB:UndefinedFunction");
    assert_eq!(
        diagnostic.message,
        "Unrecognized function or variable 'missing_name_for_source_context'."
    );
    assert!(
        diagnostic.span.is_some(),
        "run-time error should carry a span"
    );
}

#[test]
fn execute_request_path_source_context_is_relative_to_cwd() {
    let _guard = cwd_lock();
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(dir.path().join("nested")).expect("create nested dir");
    let source_path = dir.path().join("nested/runtime-relative.m");
    let source_text = "x = [1];\ny = x(2);\n";
    std::fs::write(&source_path, source_text).expect("write test source");
    let _cwd = push_cwd(dir.path());

    let response = block_on(session.execute_request(abi::ExecutionRequest {
        source: abi::SourceInput::Path("nested/runtime-relative".to_string()),
        compatibility: CompatMode::Matlab,
        host_policy: abi::HostExecutionPolicy::default(),
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: abi::WorkspaceHandle(uuid::Uuid::from_u128(125)),
    }));

    assert_eq!(
        response.source_context.source_name(),
        "nested/runtime-relative.m"
    );
    let outcome = response
        .result
        .expect("runtime failures are returned as outcome diagnostics");
    let diagnostic = outcome
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.severity == abi::DiagnosticSeverity::Error)
        .expect("runtime error diagnostic");
    assert!(
        diagnostic
            .callstack
            .iter()
            .any(|frame| frame.contains("nested/runtime-relative.m")),
        "runtime callstack should include cwd-relative source name: {:?}",
        diagnostic.callstack
    );
    assert!(
        diagnostic
            .callstack
            .iter()
            .all(|frame| !frame.contains(&dir.path().to_string_lossy().to_string())),
        "runtime callstack should not include tempdir absolute path: {:?}",
        diagnostic.callstack
    );
}

#[test]
fn execute_request_runtime_diagnostic_preserves_span_and_callstack() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "x = [1];\ny = x(2);\n";
    let outcome = block_on(session.execute_request(abi::ExecutionRequest {
        source: abi::SourceInput::Text {
            name: "runtime-span.m".into(),
            text: source.to_string(),
        },
        compatibility: CompatMode::Matlab,
        host_policy: abi::HostExecutionPolicy::default(),
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: abi::WorkspaceHandle(uuid::Uuid::from_u128(26)),
    }))
    .result
    .expect("runtime failures are returned as outcome diagnostics");

    let diagnostic = outcome
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.severity == abi::DiagnosticSeverity::Error)
        .expect("runtime error diagnostic");
    assert!(
        diagnostic.span.is_some(),
        "runtime diagnostic should preserve VM source span"
    );
    assert!(
        !diagnostic.callstack.is_empty(),
        "runtime diagnostic should preserve VM callstack"
    );
}

#[test]
fn execute_request_honors_top_level_await_host_policy() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let err = block_on(session.execute_request(abi::ExecutionRequest {
        source: abi::SourceInput::Text {
            name: "request-await-policy.m".into(),
            text: "y = await(1);".to_string(),
        },
        compatibility: CompatMode::RunMat,
        host_policy: abi::HostExecutionPolicy {
            top_level_await: false,
            dynamic_eval: true,
        },
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: abi::WorkspaceHandle(uuid::Uuid::from_u128(11)),
    }))
    .result
    .expect_err("request should reject top-level await when host policy disables it");
    let RunError::Semantic(err) = err else {
        panic!("expected semantic top-level-await policy error");
    };
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:AwaitContextInvalid")
    );
}

#[test]
fn compile_input_uses_semantic_vm_when_supported() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let prepared = session
        .compile_input("x = [1 2; 3 4]; y = x(:, 2);")
        .expect("compile");
    assert!(
        prepared.bytecode.layout.is_some(),
        "supported straight-line scripts should compile through semantic HIR/MIR/VM"
    );
}

#[test]
fn compile_input_records_mir_analysis_facts() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let prepared = session
        .compile_input("x = [1 2; 3 4]; y = x(:, 2);")
        .expect("compile");
    assert!(
        prepared.analysis().diagnostics.is_empty(),
        "valid semantic compile should not emit MIR diagnostics"
    );
    assert!(
        prepared.analysis().local_value_count(None) > 0,
        "semantic compile should carry program-point local analysis facts for entrypoint execution"
    );
}

#[test]
fn compile_input_resolves_wildcard_import_from_project_source_index() {
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+stats")).expect("create package dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("+stats/summarize.m"),
        "function y = summarize(x); y = x; end",
    )
    .expect("write dependency symbol");
    std::fs::write(tmp.path().join("main.m"), "import pkg.*; foo()").expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_name = tmp.path().join("main.m").to_string_lossy().to_string();
    let prepared = session
        .compile_input_for_source_path(&source_name, "import stats.*; y = summarize(1);")
        .expect("compile");

    let calls = &prepared.lowering().hir_index.calls;
    assert!(
        calls.iter().any(|call| {
            matches!(
                call.kind,
                runmat_hir::CallKind::PackageFunction(_) | runmat_hir::CallKind::DirectFunction(_)
            )
        }),
        "wildcard import call should resolve to package function when source index symbols are available; calls={calls:#?}"
    );
}

#[test]
fn execute_path_request_loads_sibling_classdef_sources_without_manifest() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("Vec2.m"),
        r#"
classdef Vec2
  properties
    x
    y
  end
  methods
    function obj = Vec2(x, y)
      obj.x = x;
      obj.y = y;
    end
    function m = magnitude(obj)
      m = sqrt(obj.x*obj.x + obj.y*obj.y);
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "p = Vec2(3,4); cls = class(p); m = p.magnitude();",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(
        outcome_has_named_upsert(&outcome, "cls", &class_char("Vec2")),
        "expected class() result to be Vec2"
    );
    assert!(
        outcome_has_named_upsert(&outcome, "m", &runmat_value::Value::Num(5.0)),
        "expected method call result to be 5"
    );
}

#[test]
fn execute_path_request_reloads_static_hook_in_fresh_session() {
    let tmp = tempfile::TempDir::new().unwrap();
    let _guard = push_cwd(tmp.path());
    std::fs::write(
        tmp.path().join("StoredPoint.m"),
        r#"
classdef StoredPoint
    properties
        x = 0
    end
    properties (Transient)
        cache = 1
    end
    methods
        function s = saveobj(p)
            s = struct('value',p.x + 1);
        end
    end
    methods (Static)
        function p = loadobj(s)
            p = StoredPoint();
            p.x = s.value * 2;
        end
    end
end
"#,
    )
    .unwrap();
    let file = tmp
        .path()
        .join("point.mat")
        .to_string_lossy()
        .replace('\'', "''");
    for (name, text) in [
        (
            "write_point.m",
            format!("p=StoredPoint(); p.x=5; p.cache=9; save('{file}','p');"),
        ),
        (
            "read_point.m",
            format!("load('{file}'); restored = p.x == 12 && p.cache == 1;"),
        ),
    ] {
        let path = tmp.path().join(name);
        std::fs::write(&path, text).unwrap();
        let mut session = RunMatSession::with_options(false, false).unwrap();
        let outcome = execute_path_request(&mut session, &path.to_string_lossy()).unwrap();
        assert!(
            outcome.diagnostics.is_empty(),
            "{name}: {:?}",
            outcome.diagnostics
        );
        if name == "read_point.m" {
            assert!(outcome_has_named_upsert(
                &outcome,
                "restored",
                &runmat_value::Value::Bool(true)
            ));
        }
    }
}

#[test]
fn execute_path_request_loads_package_classdef_sources_without_manifest() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+geom")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+geom").join("Point.m"),
        r#"
classdef Point
  properties
    x
  end
  methods
    function obj = Point(v)
      obj.x = v;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "p = geom.Point(42); c = class(p); x = p.x;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "c",
        &class_char("geom.Point")
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "x",
        &runmat_value::Value::Num(42.0)
    ));
}

#[test]
fn execute_path_request_loads_dependency_package_classdef_sources_via_project_composition() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let dep_root = tmp.path().join("deps/geombase");
    std::fs::create_dir_all(dep_root.join("+geom")).expect("create dependency package dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]

[dependencies]
geombase = { path = "deps/geombase" }
"#,
    )
    .expect("write root manifest");
    std::fs::write(
        dep_root.join("runmat.toml"),
        r#"
[package]
name = "geombase"

[sources]
roots = ["."]
"#,
    )
    .expect("write dependency manifest");
    std::fs::write(
        dep_root.join("+geom").join("Point.m"),
        r#"
classdef Point
  properties
    x
  end
  methods
    function obj = Point(v)
      obj.x = v;
    end
  end
end
"#,
    )
    .expect("write dependency class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "p = geom.Point(42); c = class(p); x = p.x;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "c",
        &class_char("geom.Point")
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "x",
        &runmat_value::Value::Num(42.0)
    ));
}

#[test]
fn execute_path_request_source_authoring_oop_smoke() {
    let handle = std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(move || {
            let _guard = cwd_lock();
            let tmp = tempfile::TempDir::new().expect("tempdir");
            std::fs::write(
                tmp.path().join("Vec2.m"),
                r#"
classdef Vec2
  properties
    x
    y
  end
  methods
    function obj = Vec2(x, y)
      obj.x = x;
      obj.y = y;
    end
    function m = magnitude(obj)
      m = sqrt(obj.x*obj.x + obj.y*obj.y);
    end
  end
  methods(Static)
    function u = unitX()
      u = Vec2(1, 0);
    end
  end
end
"#,
            )
            .expect("write Vec2 source");
            std::fs::write(
                tmp.path().join("Money.m"),
                r#"
classdef Money
  properties
    amount
  end
  methods
    function obj = Money(v)
      obj.amount = v;
    end
    function out = plus(a, b)
      out = Money(a.amount + b.amount);
    end
  end
end
"#,
            )
            .expect("write Money source");
            std::fs::write(
                tmp.path().join("main.m"),
                r#"
v = Vec2(3, 4);
cls = class(v);
isVec = isa(v, 'Vec2');
mag = v.magnitude();
ux = Vec2.unitX();
uxx = ux.x;
a = Money(10);
b = Money(5);
c = a + b;
isMoney = isa(c, 'Money');
amt = c.amount;
"#,
            )
            .expect("write main source");

            let mut session = RunMatSession::with_options(false, false).expect("session init");
            let source_path = tmp.path().join("main.m");
            let outcome =
                execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
                    .expect("execute script");

            assert!(outcome_has_named_upsert(
                &outcome,
                "cls",
                &class_char("Vec2")
            ));
            assert!(outcome_has_named_upsert(
                &outcome,
                "isVec",
                &runmat_value::Value::Bool(true)
            ));
            assert!(outcome_has_named_upsert(
                &outcome,
                "mag",
                &runmat_value::Value::Num(5.0)
            ));
            assert!(outcome_has_named_upsert(
                &outcome,
                "uxx",
                &runmat_value::Value::Num(1.0)
            ));
            assert!(outcome_has_named_upsert(
                &outcome,
                "isMoney",
                &runmat_value::Value::Bool(true)
            ));
            assert!(outcome_has_named_upsert(
                &outcome,
                "amt",
                &runmat_value::Value::Num(15.0)
            ));
        })
        .expect("spawn source authoring oop smoke thread");
    handle
        .join()
        .expect("source authoring oop smoke thread failed");
}

#[test]
fn execute_path_request_source_authoring_one_file_oop_smoke() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let source = tmp.path().join("main.m");
    std::fs::write(
        &source,
        r#"
classdef Vec2
  properties
    x
    y
  end
  methods
    function obj = Vec2(x, y)
      obj.x = x;
      obj.y = y;
    end
    function m = magnitude(obj)
      m = sqrt(obj.x*obj.x + obj.y*obj.y);
    end
  end
  methods(Static)
    function u = unitX()
      u = Vec2(1, 0);
    end
  end
end

p = Vec2(3,4);
cls = class(p);
isv = isa(p,'Vec2');
m = p.magnitude();
u = Vec2.unitX();
ux = u.x;
"#,
    )
    .expect("write single-file source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_path_request(&mut session, source.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "cls",
        &class_char("Vec2")
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "isv",
        &runmat_value::Value::Bool(true)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "m",
        &runmat_value::Value::Num(5.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "ux",
        &runmat_value::Value::Num(1.0)
    ));
}

#[test]
fn execute_path_request_source_authoring_one_file_operator_overload_plus() {
    let handle = std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(move || {
            let _guard = cwd_lock();
            let tmp = tempfile::TempDir::new().expect("tempdir");
            let source = tmp.path().join("main.m");
            std::fs::write(
                &source,
                r#"
classdef Money
  properties
    amount
  end
  methods
    function obj = Money(v)
      obj.amount = v;
    end
    function out = plus(a, b)
      out = Money(a.amount + b.amount);
    end
  end
end

a = Money(10);
b = Money(5);
c = a + b;
cls = class(c);
ism = isa(c, 'Money');
v = c.amount;
"#,
            )
            .expect("write single-file source");

            let mut session = RunMatSession::with_options(false, false).expect("session init");
            let outcome = execute_path_request(&mut session, source.to_string_lossy().as_ref())
                .expect("execute script");

            assert!(outcome_has_named_upsert(
                &outcome,
                "cls",
                &class_char("Money")
            ));
            assert!(outcome_has_named_upsert(
                &outcome,
                "ism",
                &runmat_value::Value::Bool(true)
            ));
            assert!(outcome_has_named_upsert(
                &outcome,
                "v",
                &runmat_value::Value::Num(15.0)
            ));
        })
        .expect("spawn one-file operator overload plus thread");
    handle
        .join()
        .expect("one-file operator overload plus thread failed");
}

#[test]
fn execute_path_request_preserves_handle_alias_semantics_for_sibling_classdef() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("H.m"),
        r#"
classdef H < matlab.mixin.Copyable & matlab.mixin.SetGet
  properties
    x
    child
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "a = H(); a.x = 1; b = a; a.child = H(); independent = copy(a); set(independent,'X',12); shared = get(independent,'chi'); shared.x = 4; snapshot = get(independent); assert(snapshot.x == 12); a.x = 9; assert(independent.x == 12 && a.child.x == 4); y = b.x;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(
        outcome_has_named_upsert(&outcome, "y", &runmat_value::Value::Num(9.0)),
        "expected handle alias update to be visible through b.x"
    );
}

#[test]
fn execute_path_request_delete_invalidates_all_handle_aliases() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("H.m"),
        r#"
classdef H < handle
  properties
    x
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "a = H(); b = a; a.x = 5; delete(a); va = isvalid(a); vb = isvalid(b); try, y = b.x; id = 'BAD'; catch e, id = e.identifier; end;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "va",
        &runmat_value::Value::Bool(false)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "vb",
        &runmat_value::Value::Bool(false)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "id",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:getfield:InvalidHandle"
        ))
    ));
}

#[test]
fn execute_path_request_calls_handle_delete_method_before_invalidation() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("H.m"),
        r#"
classdef H < handle
  properties(Static)
    DeletedCount = 0;
  end
  methods
    function delete(obj)
      H.DeletedCount = H.DeletedCount + 1;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "h = H(); delete(h); g = H.DeletedCount; v = isvalid(h);
         clear h; assert(H.DeletedCount == 1);
         a = H(); b = a; clear a; assert(isvalid(b) && H.DeletedCount == 1);
         clear b; afterLast = H.DeletedCount;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "afterLast",
        &runmat_value::Value::Num(2.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "g",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(
        outcome_has_named_upsert(&outcome, "v", &runmat_value::Value::Bool(false)),
        "delete should invalidate the original handle; outcome={outcome:?}"
    );
}

#[test]
fn execute_path_request_delete_listener_disables_future_notifications() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("H.m"),
        r#"
classdef H < handle
  properties (GetObservable, SetObservable, AbortSet)
    Reading = 0;
  end
  events
    Tick
  end
  methods
    function fire(obj)
      notify(obj, 'Tick');
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("CB.m"),
        r#"
classdef CB
  properties(Static)
    Count = 0;
  end
  methods(Static)
    function phase1(src, eventData)
      CB.Count = CB.Count*10 + 1;
    end
    function phase2(src, eventData)
      CB.Count = CB.Count*10 + 2;
    end
    function phase3(src, eventData)
      CB.Count = CB.Count*10 + 3;
    end
    function phase4(src, eventData)
      CB.Count = CB.Count*10 + 4;
    end
    function on_tick(src, eventData)
      CB.Count = CB.Count + 1;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        r#"h = H(); l = addlistener(h, 'Tick', @CB.on_tick); delete(l); h.fire();
        assert(CB.Count == 0);
        temp = listener(h, 'Tick', @CB.on_tick);
        alias = temp; clear temp; h.fire();
        assert(CB.Count == 1);
        clear alias; h.fire(); assert(CB.Count == 1);
        CB.Count = 0;
        a = listener(h, 'Reading', 'PreSet', @CB.phase1);
        b = addlistener(h, 'Reading', 'PostSet', @CB.phase2);
        addlistener(h, 'Reading', 'PreGet', @CB.phase3);
        addlistener(h, 'Reading', 'PostGet', @CB.phase4);
        h.Reading = 7; h.Reading = 7;
        assert(h.Reading == 7);
        delete(a); delete(b); h.Reading = 8;
        c = CB.Count;"#,
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "c",
        &runmat_value::Value::Num(1234.0)
    ));
}

#[test]
fn execute_path_request_supports_listener_member_access_via_dot_syntax() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("H.m"),
        r#"
classdef H < handle
  events
    Tick
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("CB.m"),
        r#"
classdef CB
  methods(Static)
    function on_tick(src)
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "h = H(); l = addlistener(h, 'Tick', @CB.on_tick); enabled = l.Enabled; valid = l.Valid;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "enabled",
        &runmat_value::Value::Bool(true)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "valid",
        &runmat_value::Value::Bool(true)
    ));
}

#[test]
fn execute_path_request_supports_addlistener_char_callback_name_without_at_prefix() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("H.m"),
        r#"
classdef H < handle
  events
    Tick
  end
  methods
    function fire(obj)
      notify(obj, 'Tick');
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("CB.m"),
        r#"
classdef CB
  properties(Static)
    Count = 0;
  end
  methods(Static)
    function on_tick(src, eventData)
      CB.Count = CB.Count + 1;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "h = H(); addlistener(h, 'Tick', 'CB.on_tick'); h.fire(); g = CB.Count;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "g",
        &runmat_value::Value::Num(1.0)
    ));
}

#[test]
fn compile_local_function_global_decl_emits_named_global_workspace_effect() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "global G; G = 0; y = on_tick(1,2);\nfunction out = on_tick(a,b)\n  global G; G = G + 1; out = 77;\nend";
    let prepared = session.compile_input(source).expect("compile");
    let fid = prepared
        .bytecode
        .function_registry
        .resolve_name("on_tick")
        .expect("local function should resolve");
    let function = prepared
        .bytecode
        .function_registry
        .get(fid)
        .expect("local function bytecode should exist");
    assert!(
        function
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::DeclareGlobalNamed(_, _))),
        "local function global declaration should lower to DeclareGlobalNamed"
    );
    let declared_slots: std::collections::HashSet<usize> = function
        .instructions
        .iter()
        .filter_map(|instr| match instr {
            runmat_vm::Instr::DeclareGlobalNamed(indices, names)
                if names.iter().any(|name| name == "G") =>
            {
                Some(indices.to_vec())
            }
            _ => None,
        })
        .flatten()
        .collect();
    let stores_global_slot = function.instructions.iter().any(|instr| match instr {
        runmat_vm::Instr::StoreVar(index) | runmat_vm::Instr::StoreLocal(index) => {
            declared_slots.contains(index)
        }
        _ => false,
    });
    assert!(
        stores_global_slot,
        "global binding slot should be the same slot being stored for assignment"
    );
}

#[test]
fn execute_path_request_reports_undefined_function_for_missing_event_callback() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("H.m"),
        r#"
classdef H < handle
  events
    Tick
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "h = H(); addlistener(h, 'Tick', @definitely_missing_callback); try, notify(h, 'Tick'); id = 'BAD'; catch e, id = e.identifier; end;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "id",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:UndefinedFunction"
        ))
    ));
}

#[test]
fn execute_path_request_reports_undefined_function_for_uncaught_missing_event_callback() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("H.m"),
        r#"
classdef H < handle
  events
    Tick
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "h = H(); addlistener(h, 'Tick', @definitely_missing_callback); notify(h, 'Tick');",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execution should complete with diagnostic");

    assert!(
        outcome
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "RunMat:UndefinedFunction"),
        "uncaught missing event callback should surface RunMat:UndefinedFunction diagnostic"
    );
}

#[test]
fn execute_path_request_supports_enumeration_member_static_access() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("Color.m"),
        r#"
classdef Color
  enumeration
    Red
    Blue
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("Level.m"),
        r#"
classdef Level < int32
  enumeration
    Low(-3)
    High(8)
  end
end
"#,
    )
    .expect("write numeric enumeration");
    std::fs::write(
        tmp.path().join("Rank.m"),
        r#"
classdef Rank
    properties
        score
    end
    enumeration
        Low(1)
        High(2)
    end
    methods
        function obj = Rank(n)
            obj.score = n + 7;
        end
    end
end
"#,
    )
    .expect("write enumeration with constructor");
    std::fs::write(
        tmp.path().join("main.m"),
        r#"
c = Color.Red; cls = class(c);
assert(strcmp(char(c),'Red'));
[members,names] = enumeration('Color');
assert(isequal(names,{'Red';'Blue'}));
assert(isequal(size(members),[2 1]));
assert(members(1)==c && members(2)==Color.Blue);
assert(isenum(c) && isenum(members) && isenum(members([])));
assert(isenum(Level.Low) && ~isenum(int32(Level.Low)));
assert(~isenum(names) && ~isenum(struct()));
assert(Color(names{2})==members(2));
assert(Color(string(c)) == c);
assert(Color('Blue') ~= c);
caught = false;
try
    bad = Color("Missing");
catch ex
    caught = strcmp(ex.identifier,'RunMat:EnumerationMember');
end
assert(caught);
assert(double(Level.Low) == -3 && double(Level.High) == 8);
assert(Level(8) == Level.High);
assert(isequal(int32(Level.Low), int32(-3)));
assert(Level(int32(8)) == Level.High);
high = Rank.High; named = Rank("High"); ranks = enumeration("Rank");
assert(high.score == 9 && named.score == 9 && high == named);
assert(ranks(1).score == 8 && ranks(2).score == 9);
complete = true;
"#,
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome.diagnostics.is_empty(), "{:?}", outcome.diagnostics);
    assert!(outcome_has_named_upsert(
        &outcome,
        "complete",
        &runmat_value::Value::Bool(true)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "cls",
        &class_char("Color")
    ));
}

#[test]
fn execute_path_request_supports_call_method_subsasgn_dot_without_custom_subsasgn() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("H.m"),
        r#"
classdef H < handle
  properties
    x
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "a = H(); a.x = 1; b = a; s = struct('type', '.', 'subs', 'x'); a = call_method(a, 'subsasgn', s, 9); y = b.x;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(9.0)
    ));
}

#[test]
fn execute_path_request_supports_call_method_subsref_dot_without_custom_subsref() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("H.m"),
        r#"
classdef H < handle
  properties
    x
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "a = H(); a.x = 11; s = struct('type', '.', 'subs', 'x'); y = call_method(a, 'subsref', s);",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(11.0)
    ));
}

#[test]
fn execute_path_request_rejects_subclassing_sealed_class() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef (Sealed) A
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("B.m"),
        r#"
classdef B < A
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "try, b = B(); id = 'BAD'; catch e, id = e.identifier; msg = e.message; end;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(
        !outcome_has_named_upsert(&outcome, "id", &runmat_value::Value::String("BAD".into())),
        "sealed class inheritance should fail"
    );
    assert!(
        outcome_has_named_upsert(
            &outcome,
            "id",
            &runmat_value::Value::String("RunMat:ClassSealed".into())
        ) || outcome
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "RunMat:ClassSealed"),
        "sealed class failure should surface RunMat:ClassSealed"
    );
}

#[test]
fn execute_path_request_reports_class_sealed_for_uncaught_subclassing() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef (Sealed) A
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("B.m"),
        r#"
classdef B < A
end
"#,
    )
    .expect("write class source");
    std::fs::write(tmp.path().join("main.m"), "b = B();").expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execution should complete with diagnostic");

    assert!(
        outcome
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "RunMat:ClassSealed"),
        "uncaught sealed-class subclassing should surface RunMat:ClassSealed diagnostic"
    );
}

#[test]
fn execute_path_request_rejects_instantiating_abstract_class() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef (Abstract) A
methods (Abstract)
    [first,second] = pair(obj,x)
end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "try, a = A(); id = 'BAD'; catch e, id = e.identifier; msg = e.message; end;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(
        !outcome_has_named_upsert(&outcome, "id", &runmat_value::Value::String("BAD".into())),
        "abstract class instantiation should fail"
    );
}

#[test]
fn execute_path_request_reports_abstract_method_missing_for_uncaught_abstract_instantiation() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef (Abstract) A
  methods (Abstract)
    y = f(obj);
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(tmp.path().join("main.m"), "a = A();").expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(
        outcome.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == "RunMat:AbstractMethodMissing"
                && diagnostic
                    .message
                    .contains("Cannot instantiate abstract class")
        }),
        "uncaught abstract instantiation should surface RunMat:AbstractMethodMissing diagnostics; got {:?}",
        outcome.diagnostics
    );
}

#[test]
fn execute_path_request_rejects_concrete_subclass_missing_abstract_method() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef (Abstract) A
  methods (Abstract)
    [a,b] = f(~,x)
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("B.m"),
        r#"
classdef B < A
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("D.m"),
        r#"
classdef D < A
  methods
    function [a,b] = f(~,x)
      a=x; b=x+1;
    end
  end
end
"#,
    )
    .expect("write complete subclass");
    std::fs::write(
        tmp.path().join("main.m"),
        "d=D(); [a,b]=d.f(8); assert(a==8 && b==9);
         id='BAD'; try, bad=B(); catch e, id=e.identifier; end;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(
        outcome_has_named_upsert(
            &outcome,
            "id",
            &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
                "RunMat:AbstractMethodMissing"
            ))
        ),
        "the constructor error must be catchable after the valid call"
    );
}

#[test]
fn execute_path_request_reports_abstract_method_missing_for_uncaught_partial_implementation() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef (Abstract) A
  methods (Abstract)
    y = f(obj);
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("B.m"),
        r#"
classdef B < A
end
"#,
    )
    .expect("write class source");
    std::fs::write(tmp.path().join("main.m"), "b = B();").expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(
        outcome
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "RunMat:AbstractMethodMissing"),
        "uncaught concrete subclass missing abstract method should surface RunMat:AbstractMethodMissing diagnostics"
    );
}

#[test]
fn execute_path_request_rejects_overriding_sealed_method() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef A
  methods(Sealed)
    function y = f(obj)
      y = 1;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("B.m"),
        r#"
classdef B < A
  methods
    function y = f(obj)
      y = 2;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "try, b = B(); y = b.f(); id = 'BAD'; catch e, id = e.identifier; msg = e.message; end;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(
        !outcome_has_named_upsert(&outcome, "id", &runmat_value::Value::String("BAD".into())),
        "overriding sealed method should fail"
    );
    assert!(
        outcome_has_named_upsert(
            &outcome,
            "id",
            &runmat_value::Value::String("RunMat:MethodSealed".into())
        ) || outcome
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "RunMat:MethodSealed"),
        "sealed override failure should surface RunMat:MethodSealed"
    );
}

#[test]
fn execute_path_request_reports_method_sealed_for_uncaught_override() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef A
  methods(Sealed)
    function y = f(obj)
      y = 1;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("B.m"),
        r#"
classdef B < A
  methods
    function y = f(obj)
      y = 2;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(tmp.path().join("main.m"), "b = B(); y = b.f();").expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(
        outcome
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "RunMat:MethodSealed"),
        "uncaught sealed override should surface RunMat:MethodSealed diagnostics"
    );
}

#[test]
fn execute_path_request_enforces_private_constructor_access() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef A
  methods(Access=private)
    function obj = A()
    end
  end
  methods(Static)
    function obj = make()
      obj = A();
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "try, a = A(); id = 'BAD'; catch e, id = e.identifier; end; b = A.make(); cb = class(b);",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "id",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:MethodPrivate"))
    ));
    assert!(outcome_has_named_upsert(&outcome, "cb", &class_char("A")));
}

#[test]
fn execute_path_request_enforces_protected_constructor_access() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef A
  methods(Access=protected)
    function obj = A(v)
      if nargin < 1, v = 1; end
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("B.m"),
        r#"
classdef B < A
  methods
    function obj = B()
      obj@A(2);
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "try, a = A(); id = 'BAD'; catch e, id = e.identifier; end; b = B(); cb = class(b);",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "id",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:MethodPrivate"))
    ));
    assert!(outcome_has_named_upsert(&outcome, "cb", &class_char("B")));
}

#[test]
fn execute_path_request_treats_constant_property_as_static_readonly() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("C.m"),
        r#"
classdef C
  properties(Constant)
    K
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "a = C.K; try, C.K = 9; id = 'BAD'; catch e, id = e.identifier; end; b = C.K;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    let empty = runmat_value::Value::Tensor(
        runmat_value::Tensor::new(vec![], vec![0, 0]).expect("empty tensor"),
    );
    assert!(outcome_has_named_upsert(&outcome, "a", &empty));
    assert!(outcome_has_named_upsert(
        &outcome,
        "id",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:PropertyReadOnly"
        ))
    ));
    assert!(outcome_has_named_upsert(&outcome, "b", &empty));
}

#[test]
fn execute_path_request_supports_dependent_getter_setter_methods() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("D.m"),
        r#"
classdef D
  properties
    amount (1,1) double {mustBeFinite}
    pair (1,2) double {mustBeFinite} = [1 2]
    writes = 0
  end
  properties(Dependent)
    p
  end
  properties(Access=private)
    p_backing
  end
  methods
    function obj = D()
      obj.p_backing = 2;
    end
    function val = get.p(obj)
      val = obj.p_backing;
    end
    function obj = set.amount(obj, val)
      if val < 0
        error('negative');
      end
      obj.writes = obj.writes + 1;
      obj.amount = val * 2;
    end
    function obj = set.p(obj, val)
      obj.p_backing = val;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "d = D(); a = d.p; d.p = 9; b = d.p;
         d.amount = int32(3);
         d.pair = int32([3 4]);
         assert(isa(d.pair,'double') && isequal(d.pair,[3 4]));
         failures=0;
         try, d.pair=[5;6]; catch, failures=failures+1; end
         try, d.pair=[1 Inf]; catch, failures=failures+1; end
         try, d.amount=NaN; catch, failures=failures+1; end
         assert(failures==3 && isequal(d.pair,[3 4]));
         rejected = false;
         try
           d.amount = -1;
         catch
           rejected = true;
         end
         assert(rejected && d.amount == 6 && d.writes == 1);",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(2.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(9.0)
    ));
}

#[test]
fn execute_path_request_applies_property_default_initializers() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("Sum.m"),
        r#"
classdef Sum
  properties
    x = 4
    start datetime
    finish datetime
    elapsed duration
  end
  properties(Static)
    y = 6
  end
  properties(Constant)
    k = 8
  end
  methods
    function obj = Sum(input)
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "s = Sum([1 2]); a = s.x; b = Sum.y; c = Sum.k;
         assert(isdatetime(s.start) && isdatetime(s.finish) && isduration(s.elapsed));
         assert(isempty(s.start) && isempty(s.finish) && isempty(s.elapsed));
         assert(any(strcmp(fieldnames(s),'start')));
         assert(isa(s,'Sum') && sum([1 2]) == 3 && isa(feval('Sum',[1 2]),'Sum'));",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome.diagnostics.is_empty(), "{:?}", outcome.diagnostics);
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(4.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(6.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "c",
        &runmat_value::Value::Num(8.0)
    ));
}

#[test]
fn execute_path_request_applies_constant_expression_property_defaults_and_empty_fallback() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("E.m"),
        r#"
classdef E
  properties
    x = 2 + 3
    row = zeros(1,3)
  end
  properties(Constant)
    K = 2*pi
    A = 2
    B = E.A * 3
    config = struct("width", 4)
    cache = containers.Map()
  end
  properties
    z
  end
  properties(Static)
    s
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "e = E(); a = e.x; b = e.z; c = E.s;
         other = E();
         assert(isequal(e.row, [0 0 0]) && isequal(other.row, e.row));
         assert(E.K == 2*pi && E.B == 6);
         cfg = E.config; assert(cfg.width == 4);
         assert(isa(E.cache, 'containers.Map'));
         alias = e.cache; E.cache('key') = 1;
         assert(alias('key') == 1); e.cache('key') = 2;
         assert(E.cache('key') == 2 && alias('key') == 2 && other.cache('key') == 2);
         blocked = false;
         try, E.cache = alias; catch err, blocked = strcmp(err.identifier,'RunMat:PropertyReadOnly'); end
         assert(blocked);",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome.diagnostics.is_empty(), "{:?}", outcome.diagnostics);
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(5.0)
    ));
    let empty = runmat_value::Value::Tensor(
        runmat_value::Tensor::new(vec![], vec![0, 0]).expect("empty tensor"),
    );
    assert!(outcome_has_named_upsert(&outcome, "b", &empty));
    assert!(outcome_has_named_upsert(&outcome, "c", &empty));
}

#[test]
fn execute_path_request_allows_private_property_access_within_class_method() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("C.m"),
        r#"
classdef C
  properties(Access=private)
    p
  end
  methods
    function obj = C()
      obj.p = 7;
    end
    function y = getP(obj)
      y = obj.p;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "c = C(); try, x = c.p; id = 'BAD'; catch e, id = e.identifier; end; y = c.getP();",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "id",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:PropertyPrivateAccess"
        ))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(7.0)
    ));
}

#[test]
fn execute_path_request_supports_superclass_constructor_syntax() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef A < handle
  properties
    x
  end
  methods
    function obj = A(v)
      obj.x = v;
    end
    function obj = setX(obj, v)
      obj.x = v;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("B.m"),
        r#"
classdef B < A
  methods
    function obj = B(v)
      obj@A(v);
    end
  end
end
"#,
    )
    .expect("write subclass source");
    for (name, base) in [
        ("Reading", "double"),
        ("Tiny", "int8"),
        ("ByteValue", "uint8"),
        ("LargeCount", "uint64"),
        ("Reading32", "single"),
        ("Counted", "int32"),
        ("Flag", "logical"),
    ] {
        std::fs::write(
            tmp.path().join(format!("{name}.m")),
            format!(
                r#"
classdef {name} < {base}
  properties
    tag = 0
  end
  methods
    function obj = {name}(v)
      obj = obj@{base}(v);
    end
  end
end
"#
            ),
        )
        .expect("write numeric subclass");
    }
    std::fs::write(
        tmp.path().join("Measurement.m"),
        r#"
classdef (Abstract) Measurement < double
    methods
        function obj = Measurement(v)
            obj = obj@double(v);
        end
    end
end
"#,
    )
    .expect("write abstract numeric class");
    std::fs::write(
        tmp.path().join("Length.m"),
        r#"
classdef Length < Measurement
    methods
        function obj = Length(v)
            obj = obj@Measurement(v);
        end
    end
end
"#,
    )
    .expect("write concrete numeric class");
    std::fs::write(
        tmp.path().join("main.m"),
        "v = Reading([1 2]); assert(isa(v,'Reading') && isequal(v+1,[2 3]));
         second = v(2); second.tag = 9; original = v(2);
         assert(double(original)==2 && original.tag==0 && second.tag==9);
         assert(isequal(double(Length([3 4])),[3 4]));
         assert(isequal(logical(Flag([0 1])),[false true]));
         assert(isequal(size(double(Reading(zeros(0,3)))),[0 3]));
         len=Length(7); assert(isa(len,'Length') && double(len)==7); assert(uint8(ByteValue(300))==255); assert(single(Reading32(single(1.5)))==single(1.5)); n=intmax('uint64')-uint64(1); assert(uint64(LargeCount(n))==n); assert(double(Tiny(140))==127); assert(double(Counted(-1.6))==-2); flag=Flag(4); other=flag; other.tag=5; assert(logical(flag) && logical(other) && flag.tag==0 && other.tag==5); r=Reading(3); assert(isa(r,'double') && double(r(1))==3 && r+2==5 && 2*r==6 && 12/r==4 && r<4 && r==3); copy=r; copy.tag=9; assert(strcmp(class(r),'Reading')); assert(double(r)==3 && double(copy)==3 && r.tag==0 && copy.tag==9);\nb = B(1); cls = class(b); isaA = isa(b,'A'); b2 = b; b = b.setX(9); y = b2.x;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome.diagnostics.is_empty(), "{:?}", outcome.diagnostics);
    assert!(outcome_has_named_upsert(&outcome, "cls", &class_char("B")));
    assert!(outcome_has_named_upsert(
        &outcome,
        "isaA",
        &runmat_value::Value::Bool(true)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(9.0)
    ));
}

#[test]
fn execute_path_request_supports_qualified_superclass_constructor_syntax() {
    let _cwd_lock = cwd_lock();
    let project = tempfile::tempdir().expect("tempdir");
    let root = project.path();
    std::fs::create_dir_all(root.join("+pkg1")).expect("create package");

    std::fs::write(
        root.join("+pkg1").join("A.m"),
        r#"
classdef A < handle
  properties
    x
  end
  methods
    function obj = A(v)
      obj.x = v;
    end
  end
end
"#,
    )
    .expect("write A.m");

    std::fs::write(
        root.join("B.m"),
        r#"
classdef B < pkg1.A
  methods
    function obj = B(v)
      obj@pkg1.A(v + 1);
    end
  end
end
"#,
    )
    .expect("write B.m");

    std::fs::write(
        root.join("main.m"),
        r#"
b = B(8);
y = b.x;
"#,
    )
    .expect("write main.m");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd_guard = push_cwd(root);
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");
    assert!(
        outcome_has_named_upsert(&outcome, "y", &runmat_value::Value::Num(9.0)),
        "qualified super constructor should initialize inherited state"
    );
}

#[test]
fn compile_input_lowers_super_constructor_to_semantic_super_instruction() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
classdef A < handle
  methods
    function obj = A(v)
      obj.v = v;
    end
  end
end
classdef B < A
  methods
    function obj = B(v)
      obj@A(v);
    end
  end
end
b = B(3);
"#;
    let prepared = session
        .compile_input(source)
        .expect("compile super constructor syntax");
    let function_registry = prepared.bytecode.function_registry();
    assert!(
        function_registry
            .functions
            .values()
            .flat_map(|f| f.instructions.iter())
            .any(|instr| matches!(
                instr,
                runmat_vm::Instr::CallSuperConstructorMulti { .. }
                    | runmat_vm::Instr::CallSuperConstructorExpandMultiOutput { .. }
            )),
        "super constructor syntax should lower to dedicated semantic super-constructor bytecode"
    );
    assert!(
        !function_registry
            .functions
            .values()
            .flat_map(|f| f.instructions.iter())
            .any(|instr| matches!(
                instr,
                runmat_vm::Instr::CallBuiltinMulti(name, _, _)
                    if name == "__runmat_super_ctor__"
            )),
        "super constructor syntax must not lower through builtin-name dispatch"
    );
}

#[test]
fn execute_path_request_supports_superclass_method_syntax() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef A
  methods
    function v = f(obj)
      v = 3;
    end
  end
  methods (Access=protected)
    function mark(obj, inputs)
      assert(nargout == 0);
      assert(inputs == 17);
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("B.m"),
        r#"
classdef B < A
  methods
    function v = f(obj)
      v = f@A(obj) + 4;
    end
    function mark(obj, inputs)
      if inputs == 17
        mark@A(obj, inputs);
      else
        args = {inputs};
        mark@A(obj, args{:});
      end
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        r#"
b = B();
v = b.f();
b.mark(17);
caught = false;
try
    b.mark(18);
catch err
    caught = strcmp(err.identifier, 'RunMat:assertion:failed');
end
assert(caught);
"#,
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "v",
        &runmat_value::Value::Num(7.0)
    ));
}

#[test]
fn compile_input_lowers_super_method_to_semantic_super_instruction() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
classdef A
  methods
    function y = f(obj, x)
      y = x + 1;
    end
    function mark(obj, x)
      assert(nargout == 0);
    end
  end
end
classdef B < A
  methods
    function y = f(obj, x)
      y = f@A(obj, x) + 2;
    end
    function mark(obj, x)
      mark@A(obj, x);
      args = {x};
      mark@A(obj, args{:});
    end
  end
end
y = B().f(4);
"#;
    let prepared = session
        .compile_input(source)
        .expect("compile super method syntax");
    let function_registry = prepared.bytecode.function_registry();
    assert!(
        function_registry
            .functions
            .values()
            .flat_map(|f| f.instructions.iter())
            .any(|instr| matches!(
                instr,
                runmat_vm::Instr::CallSuperMethodMulti { .. }
                    | runmat_vm::Instr::CallSuperMethodExpandMultiOutput { .. }
            )),
        "super method syntax should lower to dedicated semantic super-method bytecode"
    );
    let statement_method = function_registry
        .functions
        .values()
        .find(|body| body.display_name == "B.mark")
        .expect("selected ordinary B.mark method");
    assert!(statement_method
        .instructions
        .iter()
        .any(|instruction| matches!(
            instruction,
            runmat_vm::Instr::CallSuperMethodMulti { out_count: 0, .. }
        )));
    assert!(statement_method
        .instructions
        .iter()
        .any(|instruction| matches!(
            instruction,
            runmat_vm::Instr::CallSuperMethodExpandMultiOutput { out_count: 0, .. }
        )));
    assert!(!statement_method
        .instructions
        .iter()
        .any(|instruction| matches!(
            instruction,
            runmat_vm::Instr::CallSuperConstructorMulti { .. }
                | runmat_vm::Instr::CallSuperConstructorExpandMultiOutput { .. }
        )));
    assert!(
        !function_registry
            .functions
            .values()
            .flat_map(|f| f.instructions.iter())
            .any(|instr| matches!(
                instr,
                runmat_vm::Instr::CallBuiltinMulti(name, _, _)
                    if name == "__runmat_super_method__"
            )),
        "super method syntax must not lower through builtin-name dispatch"
    );
}

#[test]
fn execute_path_request_supports_qualified_superclass_method_syntax() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg1")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+pkg1").join("A.m"),
        r#"
classdef A
  methods
    function v = f(obj)
      v = 8;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("B.m"),
        r#"
classdef B < pkg1.A
  methods
    function v = f(obj)
      v = f@pkg1.A(obj) + 1;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(tmp.path().join("main.m"), "b = B(); v = f(b);").expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "v",
        &runmat_value::Value::Num(9.0)
    ));
}

#[test]
fn execute_path_request_supports_nested_package_qualified_superclass_syntax() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg").join("+sub")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+pkg").join("+sub").join("A.m"),
        r#"
classdef A
  properties
    x
  end
  methods
    function obj = A(v)
      obj.x = v;
    end
    function y = f(obj, n)
      peer = SuperCallPeer(0);
      y = obj.x + n + peer.x;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("SuperCallPeer.m"),
        "classdef SuperCallPeer\nproperties\nx\nend\nmethods\nfunction obj = SuperCallPeer(v)\nobj.x = v;\nend\nend\nend\n",
    ).expect("write independent receiver class");
    std::fs::write(
        tmp.path().join("B.m"),
        r#"
classdef B < pkg.sub.A
  methods
    function obj = B(v)
      obj@pkg.sub.A(v + 1);
      obj.x = f@pkg.sub.A(obj, 0);
    end
    function y = f(obj, n)
      y = f@pkg.sub.A(obj, n + 2);
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "b = B(4); x = b.x; y = b.f(3); cls = class(b); isaA = isa(b,'pkg.sub.A'); pending = parfeval(@(receiver) receiver.f(3), 1, b); workerY = fetchOutputs(pending);",
    )
    .expect("write script source");

    let source_path = tmp.path().join("main.m");
    let native_path = tmp.path().join("native_main.m");
    std::fs::write(
        &native_path,
        "b = B(4); x = b.x; y = b.f(3); cls = class(b); isaA = isa(b,'pkg.sub.A');",
    )
    .expect("write native method witness");
    for enable_jit in [false, true] {
        if enable_jit && !cfg!(all(feature = "jit", not(target_arch = "wasm32"))) {
            continue;
        }
        let mut session = RunMatSession::with_options(enable_jit, false).expect("session init");
        #[cfg(not(target_arch = "wasm32"))]
        session.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
            generic_hot_threshold: 1,
            specialized_hot_threshold: 100,
            deterministic: true,
            ..Default::default()
        });
        let mut used_native = false;
        for _ in 0..if enable_jit { 5 } else { 1 } {
            let selected_path = if enable_jit {
                &native_path
            } else {
                &source_path
            };
            let outcome =
                execute_path_request(&mut session, selected_path.to_string_lossy().as_ref())
                    .expect("execute script");
            used_native |= outcome.used_jit;
            for (name, expected) in [
                ("x", runmat_value::Value::Num(5.0)),
                ("y", runmat_value::Value::Num(10.0)),
                ("cls", class_char("B")),
                ("isaA", runmat_value::Value::Bool(true)),
            ] {
                assert!(outcome_has_named_upsert(&outcome, name, &expected));
            }
            if !enable_jit {
                assert!(outcome_has_named_upsert(
                    &outcome,
                    "workerY",
                    &runmat_value::Value::Num(10.0)
                ));
            }
        }
        assert_eq!(
            used_native, enable_jit,
            "exercise the selected execution tier"
        );
    }
}

#[cfg(all(feature = "jit", not(target_arch = "wasm32")))]
#[test]
fn adaptive_native_future_calls_decline_before_prefix_effects() {
    let mut session = RunMatSession::with_options(true, false).expect("session init");
    session.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
        generic_hot_threshold: 1,
        specialized_hot_threshold: 100,
        deterministic: true,
        ..Default::default()
    });
    execute_text_request(&mut session, "runs = 0;").expect("seed prefix counter");
    for attempt in 1..=3 {
        let outcome = execute_text_request(
            &mut session,
            "runs = runs + 1; pending = parfeval(@(n) n + 1, 1, runs); answer = fetchOutputs(pending);",
        )
        .expect("adaptive future execution");
        assert!(outcome.diagnostics.is_empty(), "{outcome:#?}");
        assert!(
            !outcome.used_jit,
            "executor-only calls decline before native entry"
        );
        let workspace = session.get_variables().expect("workspace");
        assert_eq!(
            workspace.get("runs"),
            Some(&runmat_value::Value::Num(f64::from(attempt)))
        );
        assert_eq!(
            workspace.get("answer"),
            Some(&runmat_value::Value::Num(f64::from(attempt + 1)))
        );
    }
}

#[test]
fn execute_path_request_supports_function_style_instance_method_dispatch() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("P.m"),
        r#"
classdef P
  properties
    x
  end
  methods
    function obj = P(v)
      obj.x = v;
    end
    function y = twice(obj)
      y = obj.x * 2;
    end
    function y = plusValue(obj, v)
      y = obj.x + v;
    end
    function y = horzcat(a,b,c)
      y = [a.x b.x c.x];
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        r#"p = P(6); a = p.twice(); b = twice(p);
        q=P(8); f=@p.plusValue; g=@q.plusValue;
        assert(isequal([p q p],[6 8 6]));
        assert(isequal(horzcat(q,p,q),[8 6 8]));
        clear p q
        assert(f(1)==7 && g(1)==9);
        assert(isequal(cellfun(f,{1,2}),[7 8]));"#,
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(12.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(12.0)
    ));
}

#[test]
fn execute_path_request_supports_function_style_protected_method_inside_subclass() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef A
  methods(Access=protected)
    function v = secret(obj)
      v = 9;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("B.m"),
        r#"
classdef B < A
  methods
    function v = callsecret(obj)
      v = secret(obj);
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "b = B(); a = callsecret(b); try, c = secret(b); id = 'BAD'; catch e, id = e.identifier; end;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(9.0)
    ));
    // B has the language default constructor, so b carries its class
    // receipt and a protected method reports its own access level.
    assert!(outcome_has_named_upsert(
        &outcome,
        "id",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:MethodProtected"))
    ));
}

#[test]
fn execute_path_request_supports_function_style_private_method_inside_class_only() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("C.m"),
        r#"
classdef C
  methods
    function v = callpvt(obj)
      v = pvt(obj);
    end
  end
  methods(Access=private)
    function v = pvt(obj)
      v = 1;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "c = C(); a = callpvt(c); try, b = pvt(c); id = 'BAD'; catch e, id = e.identifier; end;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "id",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:MethodPrivate"))
    ));
}

#[test]
fn execute_path_request_reports_method_private_for_uncaught_function_style_private_call() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("C.m"),
        r#"
classdef C
  methods(Access=private)
    function v = pvt(obj)
      v = 1;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(tmp.path().join("main.m"), "c = C(); b = pvt(c);").expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execution should complete with diagnostic");

    assert!(
        outcome
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "RunMat:MethodPrivate"),
        "uncaught function-style private method call should surface RunMat:MethodPrivate diagnostic"
    );
}

#[test]
fn execute_path_request_allows_private_method_calls_within_class() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("C.m"),
        r#"
classdef C
  methods(Access=private)
    function y = hidden(obj)
      y = 42;
    end
  end
  methods
    function y = callHidden(obj)
      y = obj.hidden();
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "c = C(); try, x = c.hidden(); id = 'BAD'; catch e, id = e.identifier; end; y = c.callHidden();",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "id",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:MethodPrivate"))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(42.0)
    ));
}

#[test]
fn execute_path_request_supports_static_method_calls() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("C.m"),
        r#"
classdef C
  methods(Static)
    function y = secret()
      y = 7;
    end
    function y = reveal()
      y = C.secret();
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(tmp.path().join("main.m"), "y = C.reveal();").expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(7.0)
    ));

    let missing = tmp.path().join("missing_call.m");
    std::fs::write(&missing, "C.missing();").expect("write missing method call");
    let mut fresh = RunMatSession::with_options(false, false).expect("session init");
    let failure = execute_path_request(&mut fresh, missing.to_string_lossy().as_ref())
        .expect("execute missing method call");
    assert_eq!(failure.diagnostics.len(), 1);
    assert_eq!(failure.diagnostics[0].code, "MATLAB:noSuchMethodOrField");
}

#[test]
fn execute_path_request_supports_source_class_operator_overload_plus() {
    let handle = std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(move || {
            let _guard = cwd_lock();
            let tmp = tempfile::TempDir::new().expect("tempdir");
            std::fs::write(
                tmp.path().join("Money.m"),
                r#"
classdef (InferiorClasses = {?Coin}) Money
  properties
    amount
  end
  methods
    function obj = Money(v)
      obj.amount = v;
    end
    function out = plus(a, b)
      out = Money(a.amount + b.amount);
    end
  end
end
"#,
            )
            .expect("write class source");
            std::fs::write(tmp.path().join("Coin.m"), r#"
classdef Coin
  properties
    amount = 3
  end
  methods
    function out = plus(a,b)
      out = 0;
    end
  end
end
"#).expect("write competing overload");
            std::fs::write(
                tmp.path().join("main.m"),
                "a = Money(10); b = Money(5); c = a + b; cls = class(c); isaMoney = isa(c, 'Money'); v = c.amount;
                 coin = Coin(); ab = a + coin; ba = coin + a;
                 assert(ab.amount == 13 && ba.amount == 13);",
            )
            .expect("write script source");

            let mut session =
                RunMatSession::with_options(false, false).expect("session init");
            let source_path = tmp.path().join("main.m");
            let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
                .expect("execute script");

            assert!(outcome_has_named_upsert(
                &outcome,
                "cls",
                &class_char("Money")
            ));
            assert!(outcome_has_named_upsert(
                &outcome,
                "isaMoney",
                &runmat_value::Value::Bool(true)
            ));
            assert!(outcome_has_named_upsert(
                &outcome,
                "v",
                &runmat_value::Value::Num(15.0)
            ));
        })
        .expect("spawn operator overload plus e2e thread");
    handle
        .join()
        .expect("operator overload plus e2e thread failed");
}

#[test]
fn execute_path_request_rejects_unqualified_static_method_name_in_script_scope() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("S.m"),
        r#"
classdef S
  methods(Static)
    function v = f(x)
      v = x + 2;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "a = S.f(3); try, b = f(3); id='BAD'; catch e, id = e.identifier; end;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(5.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "id",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:UndefinedFunction"
        ))
    ));
}

#[test]
fn execute_path_request_reports_undefined_function_for_uncaught_unqualified_static_method_name() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("S.m"),
        r#"
classdef S
  methods(Static)
    function v = f(x)
      v = x + 2;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(tmp.path().join("main.m"), "a = S.f(3); b = f(3);")
        .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execution should complete with diagnostic");

    assert!(
        outcome
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "RunMat:UndefinedFunction"),
        "uncaught unqualified static method should surface RunMat:UndefinedFunction diagnostic"
    );
}

#[test]
fn execute_path_request_supports_unqualified_static_method_name_via_wildcard_import() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("S.m"),
        r#"
classdef S
  methods(Static)
    function v = f(x)
      v = x + 2;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(tmp.path().join("main.m"), "import S.*; a = f(3);")
        .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(5.0)
    ));
}

#[test]
fn execute_path_request_supports_unqualified_static_property_via_wildcard_import() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("S.m"),
        r#"
classdef S
  properties(Static)
    K = 9;
  end
  methods(Static)
    function setk(v)
      S.K = v;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "import S.*; a = K; setk(13); b = K;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(9.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(13.0)
    ));
}

#[test]
fn execute_path_request_local_variable_shadows_imported_static_property() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("S.m"),
        r#"
classdef S
  properties(Static)
    K = 9;
  end
  methods(Static)
    function y = readk()
      y = S.K;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "import S.*; K = 42; a = K; b = readk();",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(42.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(9.0)
    ));
}

#[test]
fn execute_path_request_supports_unqualified_static_method_handle_via_wildcard_import() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("S.m"),
        r#"
classdef S
  methods(Static)
    function v = f(x)
      v = x + 2;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(tmp.path().join("main.m"), "import S.*; h = @f; a = h(3);")
        .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(5.0)
    ));
}

#[test]
fn execute_path_request_supports_unqualified_static_method_handle_via_specific_import() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("S.m"),
        r#"
classdef S
  methods(Static)
    function v = f(x)
      v = x + 2;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(tmp.path().join("main.m"), "import S.f; h = @f; a = h(3);")
        .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(5.0)
    ));
}

#[test]
fn execute_path_request_rejects_ambiguous_unqualified_static_method_handle_via_wildcard_imports() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef A
  methods(Static)
    function y = f(x)
      y = x + 1;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("B.m"),
        r#"
classdef B
  methods(Static)
    function y = f(x)
      y = x + 2;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(tmp.path().join("main.m"), "import A.*; import B.*; h = @f;")
        .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let err = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect_err("ambiguous static handle import should fail");
    let RunError::Semantic(err) = err else {
        panic!("expected semantic error for ambiguous static handle import");
    };
    assert_eq!(err.identifier.as_deref(), Some("RunMat:ImportAmbiguous"));
}

#[test]
fn execute_path_request_rejects_ambiguous_unqualified_static_method_via_wildcard_imports() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef A
  methods(Static)
    function y = f(x)
      y = x + 1;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("B.m"),
        r#"
classdef B
  methods(Static)
    function y = f(x)
      y = x + 2;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "import A.*; import B.*; try, z = f(3); id='BAD'; catch e, id = e.identifier; end;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let err = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect_err("ambiguous wildcard static method should fail semantic resolution");
    let RunError::Semantic(err) = err else {
        panic!("expected semantic error, got {err:?}");
    };
    assert_eq!(err.identifier.as_deref(), Some("RunMat:ImportAmbiguous"));
}

#[test]
fn execute_path_request_enforces_private_static_property_access_identifier() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("P.m"),
        r#"
classdef P
  properties(Static, Access=private)
    v
  end
  methods(Static)
    function y = readv()
      y = P.v;
    end
    function setv(x)
      P.v = x;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "try, a = P.v; id='BAD'; catch e, id=e.identifier; end; P.setv(8); b = P.readv();",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "id",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:PropertyPrivateAccess"
        ))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(8.0)
    ));
}

#[test]
fn execute_path_request_allows_private_static_calls_within_class_only() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("C.m"),
        r#"
classdef C
  methods(Static, Access=private)
    function y = secret()
      y = 7;
    end
  end
  methods(Static)
    function y = reveal()
      y = C.secret();
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "try, x = C.secret(); id = 'BAD'; catch e, id = e.identifier; end; y = C.reveal();",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "id",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:MethodPrivate"))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(7.0)
    ));
}

#[test]
fn execute_path_request_enforces_protected_property_and_method_access() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef A
  properties(SetAccess={?Friend ?A})
    saved = 2
  end
  methods(Access=?Friend)
    function y = readSaved(obj)
      y = obj.saved;
    end
  end
  properties(Access=protected)
    x
  end
  methods
    function obj = A(v)
      obj.x = v;
    end
  end
  methods(Access=protected)
    function y = hidden(obj)
      y = obj.x + 1;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("B.m"),
        r#"
classdef B < A
  methods
    function obj = B(v)
      obj@A(v);
    end
    function obj = forbidden(obj)
      obj.saved = 17;
    end
    function y = getX(obj)
      y = obj.x;
    end
    function y = callHidden(obj)
      y = obj.hidden();
    end
  end
end
"#,
    )
    .expect("write subclass source");
    std::fs::write(
        tmp.path().join("Friend.m"),
        r#"
classdef Friend
  methods(Static)
    function y = readRestricted(obj)
      y = obj.saved;
    end
    function [obj,y] = change(obj)
      obj.saved = 12;
      y = obj.readSaved();
    end
  end
end
"#,
    )
    .expect("write authorized class");
    std::fs::write(
        tmp.path().join("Restricted.m"),
        r#"classdef Restricted < handle
  properties(Access=?Friend)
    saved = 3
  end
end
"#,
    )
    .expect("write restricted handle");
    std::fs::write(
        tmp.path().join("main.m"),
        "h = Restricted();
         assert(Friend.readRestricted(h)==3);
         denied=0;
         try, x=h.saved; catch, denied=1; end
         assert(denied==1);
         b = B(5);
         [b,v] = Friend.change(b);
         assert(v==12 && b.saved==12);
         denied=0;
         try, b.saved=16; catch, denied=denied+1; end
         try, b=b.forbidden(); catch, denied=denied+1; end
         try, b.readSaved(); catch, denied=denied+1; end
         assert(denied==3 && b.saved==12);
         try, a = b.x; p = 'BAD'; catch e, p = e.identifier; end; try, c = b.hidden(); m = 'BAD'; catch e2, m = e2.identifier; end; y = b.getX(); z = b.callHidden();",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome.diagnostics.is_empty(), "{:?}", outcome.diagnostics);
    assert!(outcome_has_named_upsert(
        &outcome,
        "p",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:PropertyPrivateAccess"
        ))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "m",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:MethodProtected"))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(5.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "z",
        &runmat_value::Value::Num(6.0)
    ));
}

#[test]
fn execute_path_request_supports_multilevel_super_constructor_chain_for_handle_classes() {
    // Lock order: the provider override first, then the GC test context (as every core test).
    let _guard = cwd_lock();
    let handle = std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(move || {
            runmat_gc::gc_test_context(|| {
                let tmp = tempfile::TempDir::new().expect("tempdir");
                std::fs::write(
                    tmp.path().join("A.m"),
                    r#"
classdef A < handle
  properties
    x
  end
  methods
    function obj = A(v)
      obj.x = v;
    end
  end
end
"#,
                )
                .expect("write class source");
                std::fs::write(
                    tmp.path().join("B.m"),
                    r#"
classdef B < A
  methods
    function obj = B(v)
      obj@A(v + 1);
    end
  end
end
"#,
                )
                .expect("write class source");
                std::fs::write(
                    tmp.path().join("C.m"),
                    r#"
classdef C < B
  methods
    function obj = C(v)
      obj@B(v + 2);
    end
  end
end
"#,
                )
                .expect("write class source");
                std::fs::write(
                    tmp.path().join("main.m"),
                    "c = C(1); cls = class(c); isaA = isa(c,'A'); y = c.x;",
                )
                .expect("write script source");

                let mut session = RunMatSession::with_options(false, false).expect("session init");
                let source_path = tmp.path().join("main.m");
                let outcome =
                    execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
                        .expect("execute script");

                assert!(outcome_has_named_upsert(&outcome, "cls", &class_char("C")));
                assert!(outcome_has_named_upsert(
                    &outcome,
                    "isaA",
                    &runmat_value::Value::Bool(true)
                ));
                assert!(outcome_has_named_upsert(
                    &outcome,
                    "y",
                    &runmat_value::Value::Num(4.0)
                ));
            });
        })
        .expect("spawn multilevel super ctor e2e thread");
    handle
        .join()
        .expect("multilevel super ctor e2e thread failed");
}

#[test]
fn execute_path_request_supports_static_property_read_write_via_class_name() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("S.m"),
        r#"
classdef S
  properties(Static)
    v
  end
  methods(Static)
    function y = setv(x)
      S.v = x;
      y = S.v;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "a = S.v; b = S.setv(9); c = S.v; S.v = 12; d = S.v;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    let empty = runmat_value::Value::Tensor(
        runmat_value::Tensor::new(vec![], vec![0, 0]).expect("empty tensor"),
    );
    assert!(outcome_has_named_upsert(&outcome, "a", &empty));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(9.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "c",
        &runmat_value::Value::Num(9.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "d",
        &runmat_value::Value::Num(12.0)
    ));
}

#[test]
fn execute_manifest_project_resolves_class_folder_constructor_as_class_identity() {
    let _guard = cwd_lock();
    let project = tempfile::TempDir::new().expect("tempdir");
    let root = project.path();
    std::fs::create_dir_all(root.join("src/@Report")).expect("create class folder");
    std::fs::write(
        root.join("runmat.toml"),
        r#"
[package]
name = "sales_report"

[sources]
roots = ["src"]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        root.join("src/@Report/Report.m"),
        r#"
classdef Report
  properties
    Name
    Total
  end
  methods
    function obj = Report(name, total)
      obj.Name = name;
      obj.Total = total;
    end
    value = title(obj)
  end
end
"#,
    )
    .expect("write class constructor");
    std::fs::write(
        root.join("src/@Report/title.m"),
        "function value = title(obj)\nvalue = obj.Name;\nend\n",
    )
    .expect("write separate method");
    std::fs::create_dir_all(root.join("src/@Legacy")).unwrap();
    std::fs::write(
        root.join("src/@Legacy/Legacy.m"),
        "function obj=Legacy(x)\nobj=class(struct('x',x),'Legacy');\nend\n",
    )
    .unwrap();
    std::fs::write(
        root.join("src/@Legacy/amount.m"),
        "function value=amount(obj)\nvalue=obj.x;\nend\n",
    )
    .unwrap();
    for (folder, expression) in [
        ("@double", "x+1"),
        ("@cell", "x{1}"),
        ("@struct", "x.value"),
    ] {
        let dir = root.join("src").join(folder);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("extractValue.m"),
            format!("function y=extractValue(x)\ny={expression};\nend\n"),
        )
        .unwrap();
    }
    std::fs::create_dir_all(root.join("src/+double")).unwrap();
    std::fs::write(
        root.join("src/+double/pkgOnly.m"),
        "function y=pkgOnly(x)\ny=x;\nend\n",
    )
    .unwrap();
    let main = root.join("src/analyze_sales.m");
    std::fs::write(
        &main,
        "report = Report(\"sales\", 42); label = report.title(); total = report.Total; old=Legacy(total); assert(isa(old,'Legacy')); assert(amount(old)==total);
        assert(extractValue(4)==5 && extractValue({6})==6 && extractValue(struct('value',7))==7);
        leaked=true; try, pkgOnly(4); catch, leaked=false; end; assert(~leaked);",
    )
    .expect("write entry source");

    let _cwd = push_cwd(root);
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_path_request(&mut session, "src/analyze_sales.m")
        .expect("class-folder constructor should execute");
    assert!(
        outcome_has_named_upsert(
            &outcome,
            "label",
            &runmat_value::Value::String("sales".into())
        ),
        "class-folder method should return the constructed property; outcome={outcome:?}"
    );
    assert!(outcome_has_named_upsert(
        &outcome,
        "total",
        &runmat_value::Value::Num(42.0)
    ));
}

#[test]
fn execute_path_request_supports_source_class_subsref_signature() {
    let _cwd_lock = cwd_lock();
    let project = tempfile::tempdir().expect("tempdir");
    let root = project.path();

    std::fs::write(
        root.join("Ov.m"),
        r#"
classdef Ov
  properties
    data
  end
  methods
    function obj = Ov(v)
      obj.data = v;
    end
    function out = subsref(obj, S)
      if strcmp(S(1).type, '()')
        idx = S(1).subs{1};
        out = obj.data(idx) * 10;
      else
        out = builtin('subsref', obj, S);
      end
    end
  end
end
"#,
    )
    .expect("write Ov.m");

    std::fs::write(
        root.join("main.m"),
        r#"
o = Ov([2 3 4]);
y = o(2);
"#,
    )
    .expect("write main.m");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd_guard = push_cwd(root);
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");
    assert!(
        outcome_has_named_upsert(&outcome, "y", &runmat_value::Value::Num(30.0)),
        "source-authored subsref(obj, S) should drive () overload dispatch"
    );
}

#[test]
fn execute_path_request_supports_source_class_subsasgn_signature() {
    let _cwd_lock = cwd_lock();
    let project = tempfile::tempdir().expect("tempdir");
    let root = project.path();

    std::fs::write(
        root.join("Ov.m"),
        r#"
classdef Ov
  properties
    data
  end
  methods
    function obj = Ov(v)
      obj.data = v;
    end
    function out = subsref(obj, S)
      if strcmp(S(1).type, '()')
        idx = S(1).subs{1};
        out = obj.data(idx);
      else
        out = builtin('subsref', obj, S);
      end
    end
    function obj = subsasgn(obj, S, rhs)
      if strcmp(S(1).type, '()')
        idx = S(1).subs{1};
        obj.data(idx) = rhs;
      else
        obj = builtin('subsasgn', obj, S, rhs);
      end
    end
  end
end
"#,
    )
    .expect("write Ov.m");

    std::fs::write(
        root.join("main.m"),
        r#"
o = Ov([1 2 3]);
o(2) = 9;
y = o(2);
"#,
    )
    .expect("write main.m");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd_guard = push_cwd(root);
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");
    assert!(
        outcome_has_named_upsert(&outcome, "y", &runmat_value::Value::Num(9.0)),
        "source-authored subsasgn(obj, S, rhs) should drive () assignment overload dispatch"
    );
}

#[test]
fn execute_path_request_supports_source_class_subsref_and_member_index_chains() {
    let _cwd_lock = cwd_lock();
    let project = tempfile::tempdir().expect("tempdir");
    let root = project.path();

    std::fs::write(
        root.join("C.m"),
        r#"
classdef C
  properties
    data
  end
  methods
    function obj = C(v)
      obj.data = v;
    end
    function out = getdata(obj)
      out = obj.data;
    end
    function out = subsref(obj, S)
      if strcmp(S(1).type, '()')
        idx = S(1).subs{1};
        out = obj.data(idx);
      else
        out = builtin('subsref', obj, S);
      end
    end
  end
end
"#,
    )
    .expect("write C.m");

    std::fs::write(
        root.join("main.m"),
        r#"
c = C([10 20 30]);
a = c(2);
b = c.getdata();
d = c.data(3);
"#,
    )
    .expect("write main.m");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd_guard = push_cwd(root);
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(20.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "d",
        &runmat_value::Value::Num(30.0)
    ));
}

#[test]
fn execute_path_request_supports_idiomatic_classdef_source_layout_end_to_end() {
    let handle = std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(move || {
            let _guard = cwd_lock();
            let tmp = tempfile::TempDir::new().expect("tempdir");
            std::fs::write(
                tmp.path().join("Vec2.m"),
                r#"
classdef Vec2
  properties
    x
    y
  end
  methods
    function obj = Vec2(x, y)
      obj.x = x;
      obj.y = y;
    end
    function out = magnitude(obj)
      out = sqrt(obj.x^2 + obj.y^2);
    end
  end
  methods (Static)
    function u = unit()
      u = Vec2(1, 0);
    end
  end
end
"#,
            )
            .expect("write Vec2 class source");
            std::fs::write(
                tmp.path().join("Money.m"),
                r#"
classdef Money
  properties
    amount
  end
  methods
    function obj = Money(a)
      obj.amount = a;
    end
    function out = plus(a, b)
      out = Money(a.amount + b.amount);
    end
  end
end
"#,
            )
            .expect("write Money class source");
            std::fs::write(
                tmp.path().join("main.m"),
                r#"
p = Vec2(3,4);
m = p.magnitude();
u = Vec2.unit();
a = Money(10); b = Money(5); c = a + b;
t = class(p);
ok = isa(p,'Vec2');
ux = u.x;
total = c.amount;
"#,
            )
            .expect("write main source");

            let mut session = RunMatSession::with_options(false, false).expect("session init");
            let source_path = tmp.path().join("main.m");
            let outcome =
                execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
                    .expect("execute script");

            assert!(
                outcome_has_named_upsert(&outcome, "t", &class_char("Vec2")),
                "class() should preserve source class identity"
            );
            assert!(
                outcome_has_named_upsert(&outcome, "ok", &runmat_value::Value::Bool(true)),
                "isa() should report source class membership"
            );
            assert!(
                outcome_has_named_upsert(&outcome, "m", &runmat_value::Value::Num(5.0)),
                "dot-method dispatch should resolve source-authored instance methods"
            );
            assert!(
                outcome_has_named_upsert(&outcome, "ux", &runmat_value::Value::Num(1.0)),
                "static method dispatch should resolve Class.method() calls"
            );
            assert!(
                outcome_has_named_upsert(&outcome, "total", &runmat_value::Value::Num(15.0)),
                "operator overload dispatch should resolve source-authored plus"
            );
        })
        .expect("spawn idiomatic classdef e2e thread");
    handle.join().expect("idiomatic classdef e2e thread failed");
}

#[test]
fn execute_path_request_supports_package_qualified_classdef_source_layout_end_to_end() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+pkg").join("Vec2.m"),
        r#"
classdef Vec2
  properties
    x
    y
  end
  methods
    function obj = Vec2(x, y)
      obj.x = x;
      obj.y = y;
    end
    function out = magnitude(obj)
      out = sqrt(obj.x^2 + obj.y^2);
    end
  end
  methods (Static)
    function u = unit()
      u = pkg.Vec2(1, 0);
    end
  end
end
"#,
    )
    .expect("write pkg.Vec2 class source");
    std::fs::write(
        tmp.path().join("main.m"),
        r#"
p = pkg.Vec2(3,4);
m = p.magnitude();
u = pkg.Vec2.unit();
t = class(p);
ok = isa(p,'pkg.Vec2');
ux = u.x;
"#,
    )
    .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(
        outcome_has_named_upsert(&outcome, "t", &class_char("pkg.Vec2")),
        "class() should preserve qualified source class identity"
    );
    assert!(
        outcome_has_named_upsert(&outcome, "ok", &runmat_value::Value::Bool(true)),
        "isa() should report qualified source class membership"
    );
    assert!(
        outcome_has_named_upsert(&outcome, "m", &runmat_value::Value::Num(5.0)),
        "dot-method dispatch should resolve source-authored package instance methods"
    );
    assert!(
        outcome_has_named_upsert(&outcome, "ux", &runmat_value::Value::Num(1.0)),
        "static method dispatch should resolve package-qualified Class.method() calls"
    );
}

#[test]
fn execute_path_request_supports_nested_package_classdef_source_layout_end_to_end() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg").join("+sub")).expect("create nested package");
    std::fs::write(
        tmp.path().join("+pkg").join("+sub").join("C.m"),
        r#"
classdef C
  properties
    x
  end
  methods
    function obj = C(v)
      obj.x = v;
    end
    function y = twice(obj)
      y = obj.x * 2;
    end
  end
  methods(Static)
    function z = three()
      z = 3;
    end
  end
end
"#,
    )
    .expect("write pkg.sub.C class source");
    std::fs::write(
        tmp.path().join("main.m"),
        r#"
o = pkg.sub.C(7);
a = o.twice();
b = pkg.sub.C.three();
cls = class(o);
ok = isa(o,'pkg.sub.C');
"#,
    )
    .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(14.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(3.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "cls",
        &class_char("pkg.sub.C")
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "ok",
        &runmat_value::Value::Bool(true)
    ));
}

#[test]
fn execute_path_request_supports_package_source_class_subsref_subsasgn_dispatch() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+pkg").join("OverIdx.m"),
        r#"
classdef OverIdx
  properties
    x
  end
  methods
    function obj = OverIdx(v)
      obj.x = v;
    end
    function out = subsref(obj, S)
      if strcmp(S(1).type, '.')
        if strcmp(S(1).subs, 'x')
          out = obj.x + 1;
          return;
        end
      end
      out = builtin('subsref', obj, S);
    end
    function obj = subsasgn(obj, S, rhs)
      if strcmp(S(1).type, '.')
        if strcmp(S(1).subs, 'x')
          obj.x = rhs + 2;
          return;
        end
      end
      obj = builtin('subsasgn', obj, S, rhs);
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "o = pkg.OverIdx(5); a = o.x; o.x = 10; b = o.x;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(
        outcome_has_named_upsert(&outcome, "a", &runmat_value::Value::Num(6.0)),
        "upserts={:?}, diagnostics={:?}",
        outcome.workspace_delta.upserts,
        outcome.diagnostics
    );
    assert!(
        outcome_has_named_upsert(&outcome, "b", &runmat_value::Value::Num(13.0)),
        "upserts={:?}, diagnostics={:?}",
        outcome.workspace_delta.upserts,
        outcome.diagnostics
    );
}

#[test]
fn execute_path_request_supports_package_static_property_reference_inside_methods() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+pkg").join("C.m"),
        r#"
classdef C
  properties(Constant)
    K = 9;
  end
  properties
    x
  end
  methods
    function obj = C(v)
      obj.x = v;
    end
    function y = f(obj)
      y = obj.x + pkg.C.K;
    end
  end
  methods(Static)
    function y = g(v)
      y = v + pkg.C.K;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "o = pkg.C(1); a = o.f(); b = pkg.C.g(2); c = pkg.C.K;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(10.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(11.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "c",
        &runmat_value::Value::Num(9.0)
    ));
}

#[test]
fn execute_path_request_supports_import_wildcard_unqualified_package_class_constructor_calls() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+pkg").join("C.m"),
        r#"
classdef C
  properties(Constant)
    K = 9;
  end
  properties
    x
  end
  methods
    function obj = C(v)
      obj.x = v;
    end
    function y = f(obj)
      y = obj.x + pkg.C.K;
    end
  end
  methods(Static)
    function y = g(v)
      y = v + pkg.C.K;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "import pkg.*; o = C(1); a = o.f(); b = C.g(2); c = C.K;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(10.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(11.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "c",
        &runmat_value::Value::Num(9.0)
    ));
}

#[test]
fn execute_path_request_supports_import_specific_unqualified_package_class_constructor_calls() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+pkg").join("C.m"),
        r#"
classdef C
  properties(Constant)
    K = 9;
  end
  properties
    x
  end
  methods
    function obj = C(v)
      obj.x = v;
    end
    function y = f(obj)
      y = obj.x + pkg.C.K;
    end
  end
  methods(Static)
    function y = g(v)
      y = v + pkg.C.K;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "import pkg.C; o = C(1); a = o.f(); b = C.g(2); c = C.K;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(10.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(11.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "c",
        &runmat_value::Value::Num(9.0)
    ));
}

#[test]
fn execute_path_request_reports_import_ambiguous_for_unqualified_class_constructor_wildcards() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::create_dir_all(tmp.path().join("+pkg2")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+pkg").join("C.m"),
        "classdef C; methods; function obj = C(), end; end; end",
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("+pkg2").join("C.m"),
        "classdef C; methods; function obj = C(), end; end; end",
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "import pkg.*; import pkg2.*; o = C();",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let err = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect_err("ambiguous wildcard-import class constructor should fail compilation");
    let RunError::Semantic(err) = err else {
        panic!("expected semantic import ambiguity error");
    };
    assert_eq!(err.identifier.as_deref(), Some("RunMat:ImportAmbiguous"));
}

#[test]
fn execute_path_request_bare_non_loader_identifier_does_not_probe_constructor_wildcards() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::create_dir_all(tmp.path().join("+pkg2")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+pkg").join("C.m"),
        "classdef C; methods; function obj = C(), end; end; end",
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("+pkg2").join("C.m"),
        "classdef C; methods; function obj = C(), end; end; end",
    )
    .expect("write class source");
    std::fs::write(tmp.path().join("main.m"), "import pkg.*; import pkg2.*; C;")
        .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("runtime failures are returned as outcome diagnostics");
    let diagnostic = outcome
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.severity == abi::DiagnosticSeverity::Error)
        .expect("bare C should fail as an undefined name, not import ambiguity");
    assert_eq!(diagnostic.code, "MATLAB:UndefinedFunction");
    assert_eq!(diagnostic.message, "Unrecognized function or variable 'C'.");
}

#[test]
fn execute_path_request_specific_import_precedes_wildcard_for_unqualified_class_name() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::create_dir_all(tmp.path().join("+pkg2")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+pkg").join("C.m"),
        r#"
classdef C
  properties(Constant)
    K = 9;
  end
  methods
    function obj = C(), end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("+pkg2").join("C.m"),
        r#"
classdef C
  properties(Constant)
    K = 17;
  end
  methods
    function obj = C(), end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "import pkg.C; import pkg2.*; a = C.K;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(9.0)
    ));
}

#[test]
fn execute_path_request_supports_imported_class_static_function_handle_resolution() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+pkg").join("C.m"),
        r#"
classdef C
  methods(Static)
    function y = g(v)
      y = v + 9;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "import pkg.C; fh = @C.g; y = fh(2);",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(11.0)
    ));
}

#[test]
fn execute_path_request_supports_import_wildcard_class_constructor_function_handle() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+pkg").join("C.m"),
        r#"
classdef C
  properties
    x
  end
  methods
    function obj = C(v)
      obj.x = v;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "import pkg.*; fh = @C; o = fh(7); y = o.x;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(7.0)
    ));
}

#[test]
fn execute_path_request_reports_import_ambiguous_for_constructor_function_handle_wildcards() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::create_dir_all(tmp.path().join("+pkg2")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+pkg").join("C.m"),
        "classdef C; methods; function obj = C(), end; end; end",
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("+pkg2").join("C.m"),
        "classdef C; methods; function obj = C(), end; end; end",
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "import pkg.*; import pkg2.*; fh = @C; o = fh();",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let err = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect_err("ambiguous wildcard-import constructor handle should fail compilation");
    let RunError::Semantic(err) = err else {
        panic!("expected semantic import ambiguity error");
    };
    assert_eq!(err.identifier.as_deref(), Some("RunMat:ImportAmbiguous"));
}

#[test]
fn execute_path_request_specific_import_precedes_wildcard_for_constructor_function_handle() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::create_dir_all(tmp.path().join("+pkg2")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+pkg").join("C.m"),
        r#"
classdef C
  properties
    x
  end
  methods
    function obj = C(v)
      obj.x = v;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("+pkg2").join("C.m"),
        "classdef C; methods; function obj = C(), end; end; end",
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "import pkg.C; import pkg2.*; fh = @C; o = fh(7); y = o.x;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(7.0)
    ));
}

#[test]
fn execute_path_request_specific_import_precedes_wildcard_for_static_method_handle() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::create_dir_all(tmp.path().join("+pkg2")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+pkg").join("C.m"),
        r#"
classdef C
  methods(Static)
    function y = g(v)
      y = v + 1;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("+pkg2").join("C.m"),
        r#"
classdef C
  methods(Static)
    function y = g(v)
      y = v + 99;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "import pkg.C; import pkg2.*; fh = @C.g; y = fh(3);",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(4.0)
    ));
}

#[test]
fn execute_path_request_supports_imported_static_listener_callback_dispatch() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::write(
        tmp.path().join("EventPoint.m"),
        "classdef EventPoint < handle\n properties\n x = 0\n end\n events\n changed\n end\nend",
    )
    .expect("write event source");
    std::fs::write(
        tmp.path().join("+pkg").join("CB.m"),
        r#"
classdef CB
  methods(Static)
    function k(src, eventData)
      assert(isa(eventData, 'event.EventData'));
      src.x = src.x + 1;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "import pkg.CB; h = EventPoint(); h.x = 42; addlistener(h, 'changed', @CB.k); notify(h, 'changed'); y = h.x;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(43.0)
    ));
}

#[test]
fn execute_path_request_rejects_getmethod_for_private_method_from_outside_class() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("C.m"),
        r#"
classdef C
  methods(Access=private)
    function y = pvt(obj, x)
      y = x + 5;
    end
  end
  methods
    function y = pub(obj, x)
      y = pvt(obj, x);
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "c = C(); a = c.pub(2); try, fh = getmethod(c, 'pvt'); b = fh(3); id = 'NOERR'; catch e, id = e.identifier; end;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.set_compat_mode(CompatMode::RunMat);
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(7.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "id",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:MethodPrivate"))
    ));
}

#[test]
fn execute_path_request_allows_getmethod_for_protected_method_inside_subclass_only() {
    let result = std::thread::Builder::new()
        .name("protected-getmethod-subclass".to_string())
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            let _guard = cwd_lock();
            let tmp = tempfile::TempDir::new().expect("tempdir");
            std::fs::write(
                tmp.path().join("A.m"),
                r#"
classdef A
  methods(Access=protected)
    function y = prot(obj, x)
      y = x + 10;
    end
  end
end
"#,
            )
            .expect("write class source");
            std::fs::write(
                tmp.path().join("B.m"),
                r#"
classdef B < A
  methods
    function y = via_handle(obj, x)
      fh = getmethod(obj, 'prot');
      y = fh(x);
    end
  end
end
"#,
            )
            .expect("write class source");
            std::fs::write(
                tmp.path().join("main.m"),
                "a = A(); b = B(); y1 = b.via_handle(3); try, fh = getmethod(a, 'prot'); y2 = fh(4); id = 'NOERR'; catch e, id = e.identifier; end;",
            )
            .expect("write script source");

            let mut session =
                RunMatSession::with_options(false, false).expect("session init");
            session.set_compat_mode(CompatMode::RunMat);
            let source_path = tmp.path().join("main.m");
            let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
                .expect("execute script");

            assert!(outcome_has_named_upsert(
                &outcome,
                "y1",
                &runmat_value::Value::Num(13.0)
            ));
            assert!(outcome_has_named_upsert(
                &outcome,
                "id",
                &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:MethodPrivate"))
            ));
        })
        .expect("spawn protected-getmethod-subclass test thread")
        .join();
    assert!(
        result.is_ok(),
        "protected getmethod subclass thread panicked"
    );
}

#[test]
fn execute_path_request_supports_getmethod_on_classref_for_public_static_method() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("S.m"),
        r#"
classdef S
  methods(Static)
    function y = pub(x)
      y = x + 11;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "cls = classref('S'); fh = getmethod(cls, 'pub'); y = fh(4);",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.set_compat_mode(CompatMode::RunMat);
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(15.0)
    ));
}

#[test]
fn execute_path_request_supports_getmethod_on_classref_for_inherited_static_method() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("A.m"),
        r#"
classdef A
  methods(Static)
    function y = util(x)
      y = x + 100;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("B.m"),
        r#"
classdef B < A
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "cls = classref('B'); fh = getmethod(cls, 'util'); y = fh(2);",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.set_compat_mode(CompatMode::RunMat);
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(102.0)
    ));
}

#[test]
fn execute_path_request_rejects_getmethod_on_classref_for_private_static_method() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("S.m"),
        r#"
classdef S
  methods(Static, Access=private)
    function y = pvt(x)
      y = x + 11;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "cls = classref('S'); try, fh = getmethod(cls, 'pvt'); y = fh(4); id = 'NOERR'; catch e, id = e.identifier; end;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.set_compat_mode(CompatMode::RunMat);
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "id",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:MethodPrivate"))
    ));
}

#[test]
fn execute_path_request_supports_single_file_classdef_with_trailing_script() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("main.m"),
        r#"
classdef Vec2
  properties
    x
    y
  end
  methods
    function obj = Vec2(x, y)
      obj.x = x;
      obj.y = y;
    end
    function m = magnitude(obj)
      m = sqrt(obj.x * obj.x + obj.y * obj.y);
    end
  end
end
p = Vec2(3, 4); c = class(p); m = p.magnitude(); ok = isa(p, 'Vec2');
"#,
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(&outcome, "c", &class_char("Vec2")));
    assert!(outcome_has_named_upsert(
        &outcome,
        "m",
        &runmat_value::Value::Num(5.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "ok",
        &runmat_value::Value::Bool(true)
    ));
}

#[test]
fn execute_path_request_supports_new_object_builtin_for_registered_classes() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("main.m"),
        "__register_test_classes(); o = new_object('Point'); c = class(o); x = o.x;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "c",
        &class_char("Point")
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "x",
        &runmat_value::Value::Num(0.0)
    ));
}

#[test]
fn execute_path_request_custom_subsref_intercepts_dot_member_access() {
    let _cwd_lock = cwd_lock();
    let project = tempfile::tempdir().expect("tempdir");
    let root = project.path();

    std::fs::write(
        root.join("DotSpy.m"),
        r#"
classdef DotSpy
  properties
    x
  end
  methods
    function obj = DotSpy(v)
      obj.x = v;
    end
    function out = getx(obj)
      out = obj.x;
    end
    function out = subsref(obj, S)
      if strcmp(S(1).type, '.')
        out = 999;
      else
        out = builtin('subsref', obj, S);
      end
    end
  end
end
"#,
    )
    .expect("write DotSpy.m");

    std::fs::write(
        root.join("main.m"),
        r#"
d = DotSpy(3);
a = d.x;
b = d.getx();
"#,
    )
    .expect("write main.m");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd_guard = push_cwd(root);
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(999.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(999.0)
    ));
}

#[test]
fn execute_path_request_custom_subsasgn_intercepts_dot_member_assignment() {
    let _cwd_lock = cwd_lock();
    let project = tempfile::tempdir().expect("tempdir");
    let root = project.path();

    std::fs::write(
        root.join("DotSetSpy.m"),
        r#"
classdef DotSetSpy
  properties
    x
  end
  methods
    function obj = DotSetSpy(v)
      obj.x = v;
    end
    function obj = subsasgn(obj, S, rhs)
      if strcmp(S(1).type, '.')
        return;
      else
        obj = builtin('subsasgn', obj, S, rhs);
      end
    end
  end
end
"#,
    )
    .expect("write DotSetSpy.m");

    std::fs::write(
        root.join("main.m"),
        r#"
d = DotSetSpy(3);
d.x = 5;
y = d.x;
"#,
    )
    .expect("write main.m");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd_guard = push_cwd(root);
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(3.0)
    ));
}

#[test]
fn execute_path_request_builtin_subsref_dot_falls_back_to_method_dispatch() {
    let _cwd_lock = cwd_lock();
    let project = tempfile::tempdir().expect("tempdir");
    let root = project.path();

    std::fs::write(
        root.join("C.m"),
        r#"
classdef C
  methods
    function y = getv(obj)
      y = 42;
    end
    function out = subsref(obj, S)
      out = builtin('subsref', obj, S);
    end
  end
end
"#,
    )
    .expect("write C.m");

    std::fs::write(root.join("main.m"), "c = C(); y = c.getv();").expect("write main.m");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd_guard = push_cwd(root);
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(42.0)
    ));
}

#[test]
fn execute_path_request_builtin_subsasgn_dot_falls_back_to_setfield() {
    let _cwd_lock = cwd_lock();
    let project = tempfile::tempdir().expect("tempdir");
    let root = project.path();

    std::fs::write(
        root.join("C.m"),
        r#"
classdef C
  properties
    x
  end
  methods
    function obj = C(v)
      obj.x = v;
    end
    function obj = subsasgn(obj, S, rhs)
      obj = builtin('subsasgn', obj, S, rhs);
    end
  end
end
"#,
    )
    .expect("write C.m");

    std::fs::write(root.join("main.m"), "c = C(1); c.x = 9; y = c.x;").expect("write main.m");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd_guard = push_cwd(root);
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(9.0)
    ));
}

#[test]
fn execute_path_request_rejects_static_property_access_via_instance_with_identifier() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("S.m"),
        r#"
classdef S
  properties(Static)
    v
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        "s = S(); try, a = s.v; id='OK'; catch e, id=e.identifier; a=-1; end; try, s.v = 3; id2='OK'; catch e2, id2=e2.identifier; end; b = S.v;",
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    assert!(outcome_has_named_upsert(
        &outcome,
        "id",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:PropertyStaticAccess"
        ))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "id2",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:PropertyStaticAccess"
        ))
    ));
    let empty = runmat_value::Value::Tensor(
        runmat_value::Tensor::new(vec![], vec![0, 0]).expect("empty tensor"),
    );
    assert!(outcome_has_named_upsert(&outcome, "b", &empty));
}

#[test]
fn compile_input_reports_import_ambiguity_identifier() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let err = match session.compile_input("import PkgF.foo; import PkgG.foo; y = foo();") {
        Ok(_) => panic!("ambiguous specific imports should fail compilation"),
        Err(err) => err,
    };
    let RunError::Semantic(err) = err else {
        panic!("expected semantic import ambiguity error");
    };
    assert_eq!(err.identifier.as_deref(), Some("RunMat:ImportAmbiguous"));
}

#[test]
fn compile_input_reports_duplicate_import_identifier() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let err = match session.compile_input("import Point.*; import Point.*; y = 1;") {
        Ok(_) => panic!("duplicate imports should fail compilation"),
        Err(err) => err,
    };
    let RunError::Semantic(err) = err else {
        panic!("expected semantic duplicate import error");
    };
    assert_eq!(err.identifier.as_deref(), Some("RunMat:ImportDuplicate"));
}

#[test]
fn execute_outcome_resolves_wildcard_import_from_project_package_function() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("+pkg/foo.m"),
        "function y = foo(); y = 42; end",
    )
    .expect("write package function");
    std::fs::write(tmp.path().join("main.m"), "x = 1;").expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let source_name = tmp.path().join("main.m").to_string_lossy().to_string();
    let outcome = execute_path_request(&mut session, &source_name).expect("exec succeeds");

    assert!(
        outcome.diagnostics.is_empty(),
        "package wildcard import execution should resolve without diagnostics: {:?}",
        outcome.diagnostics
    );
}

#[test]
fn execute_path_request_resolves_wildcard_import_package_function_call_with_manifest() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("+pkg/foo.m"),
        "function y = foo(x); y = x + 2; end",
    )
    .expect("write package function");
    std::fs::write(tmp.path().join("main.m"), "import pkg.*; r = foo(40);")
        .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let source_name = tmp.path().join("main.m").to_string_lossy().to_string();
    let outcome = execute_path_request(&mut session, &source_name).expect("exec succeeds");

    assert!(
        outcome.diagnostics.is_empty(),
        "wildcard-imported package function call should resolve; diagnostics={:?}",
        outcome.diagnostics
    );
    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(42.0)),
        "expected wildcard-imported package function result binding; upserts={:?}",
        outcome.workspace_delta.upserts
    );
}

#[test]
fn execute_path_request_resolves_wildcard_import_package_function_call_with_manifest_relative_path()
{
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("+pkg/foo.m"),
        "function y = foo(x); y = x + 2; end",
    )
    .expect("write package function");
    std::fs::write(tmp.path().join("main.m"), "import pkg.*; r = foo(40);")
        .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");

    assert!(
        outcome.diagnostics.is_empty(),
        "wildcard-imported package function call should resolve with relative source path; diagnostics={:?}",
        outcome.diagnostics
    );
    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(42.0)),
        "expected wildcard-imported package function result binding; upserts={:?}",
        outcome.workspace_delta.upserts
    );
}

#[test]
fn execute_path_request_resolves_subdir_helper_function_with_manifest_relative_path() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("helpers")).expect("create helper dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("helpers/add1.m"),
        "function y = add1(x); y = x + 1; end",
    )
    .expect("write helper function");
    std::fs::write(tmp.path().join("main.m"), "r = add1(41);").expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");

    assert!(
        outcome.diagnostics.is_empty(),
        "subdir helper function call should resolve with relative source path; diagnostics={:?}",
        outcome.diagnostics
    );
    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(42.0)),
        "expected helper function result binding; upserts={:?}",
        outcome.workspace_delta.upserts
    );
}

#[test]
fn execute_path_request_resolves_private_function_for_parent_source() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("private")).expect("create private dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("private/helper.m"),
        "function y = helper(x); y = x + 1; end",
    )
    .expect("write private helper");
    std::fs::write(
        tmp.path().join("main.m"),
        "h = @helper; s = str2func('helper'); a = helper(40); b = h(41); c = feval('helper', 42); d = feval(s, 43); r = a + b + c + d;",
    )
    .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");

    assert!(
        outcome.diagnostics.is_empty(),
        "parent source should resolve private helper through direct, handle, and feval routes; diagnostics={:?}",
        outcome.diagnostics
    );
    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(170.0)),
        "expected private helper result binding; upserts={:?}",
        outcome.workspace_delta.upserts
    );
}

#[test]
fn execute_path_request_resolves_private_function_without_manifest_for_parent_source() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("private")).expect("create private dir");
    std::fs::write(
        tmp.path().join("private/helper.m"),
        "function y = helper(x); y = x + 1; end",
    )
    .expect("write private helper");
    std::fs::write(tmp.path().join("main.m"), "r = helper(41);").expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");

    assert!(
        outcome.diagnostics.is_empty(),
        "parent source should resolve private helper without a manifest; diagnostics={:?}",
        outcome.diagnostics
    );
    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(42.0)),
        "expected private helper result binding without manifest; upserts={:?}",
        outcome.workspace_delta.upserts
    );
}

#[test]
fn execute_path_request_does_not_resolve_private_function_for_sibling_source() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("private")).expect("create private dir");
    std::fs::create_dir_all(tmp.path().join("sub")).expect("create sub dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("private/helper.m"),
        "function y = helper(x); y = x + 1; end",
    )
    .expect("write private helper");
    std::fs::write(
        tmp.path().join("sub/main.m"),
        "try; direct = helper(1); direct_eid = 'NOERR'; catch e; direct_eid = e.identifier; end; try; s = str2func('helper'); dyn = feval(s, 1); dyn_eid = 'NOERR'; catch e; dyn_eid = e.identifier; end;",
    )
    .expect("write sub source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let outcome = execute_path_request(&mut session, "sub/main.m").expect("exec succeeds");

    assert!(
        outcome_has_named_upsert(
            &outcome,
            "direct_eid",
            &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:UndefinedFunction"))
        ),
        "sibling source should not resolve parent private helper directly; upserts={:?}, diagnostics={:?}",
        outcome.workspace_delta.upserts,
        outcome.diagnostics
    );
    assert!(
        outcome_has_named_upsert(
            &outcome,
            "dyn_eid",
            &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:UndefinedFunction"))
        ),
        "sibling source should not resolve parent private helper through str2func/feval; upserts={:?}, diagnostics={:?}",
        outcome.workspace_delta.upserts,
        outcome.diagnostics
    );
}

#[test]
fn execute_path_request_private_function_does_not_persist_into_session_registry() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("private")).expect("create private dir");
    std::fs::create_dir_all(tmp.path().join("sub")).expect("create sub dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("private/helper.m"),
        "function y = helper(x); y = x + 1; end",
    )
    .expect("write private helper");
    std::fs::write(tmp.path().join("main.m"), "r = helper(41);").expect("write main source");
    std::fs::write(
        tmp.path().join("sub/main.m"),
        "try; r = helper(1); eid = 'NOERR'; catch e; eid = e.identifier; end;",
    )
    .expect("write sub source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let parent_outcome = execute_path_request(&mut session, "main.m").expect("parent succeeds");
    assert!(
        outcome_has_named_upsert(&parent_outcome, "r", &runmat_value::Value::Num(42.0)),
        "parent source should resolve private helper; upserts={:?}",
        parent_outcome.workspace_delta.upserts
    );

    let sibling_outcome =
        execute_path_request(&mut session, "sub/main.m").expect("sibling succeeds");
    assert!(
        outcome_has_named_upsert(
            &sibling_outcome,
            "eid",
            &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:UndefinedFunction"))
        ),
        "sibling source should not resolve private helper through session registry; upserts={:?}, diagnostics={:?}",
        sibling_outcome.workspace_delta.upserts,
        sibling_outcome.diagnostics
    );
}

#[test]
fn execute_path_request_local_function_shadows_private_function() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("private")).expect("create private dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("private/helper.m"),
        "function y = helper(x); y = x + 100; end",
    )
    .expect("write private helper");
    std::fs::write(
        tmp.path().join("main.m"),
        "r = helper(1);\nfunction y = helper(x)\ny = x + 1;\nend\n",
    )
    .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");

    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(2.0)),
        "local function should shadow same-named private helper; upserts={:?}, diagnostics={:?}",
        outcome.workspace_delta.upserts,
        outcome.diagnostics
    );
}

#[test]
fn execute_path_request_private_function_shadows_public_sibling_function() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("private")).expect("create private dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("helper.m"),
        "function y = helper(x); y = x + 100; end",
    )
    .expect("write public helper");
    std::fs::write(
        tmp.path().join("private/helper.m"),
        "function y = helper(x); y = x + 1; end",
    )
    .expect("write private helper");
    std::fs::write(tmp.path().join("main.m"), "r = helper(41);").expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");

    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(42.0)),
        "visible private helper should shadow same-named public sibling; upserts={:?}, diagnostics={:?}",
        outcome.workspace_delta.upserts,
        outcome.diagnostics
    );
}

#[test]
fn execute_path_request_private_function_shadows_imported_and_builtin_names() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("private")).expect("create private dir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("+pkg/helper.m"),
        "function y = helper(x); y = x + 100; end",
    )
    .expect("write package helper");
    std::fs::write(
        tmp.path().join("private/helper.m"),
        "function y = helper(x); y = x + 1; end",
    )
    .expect("write private helper");
    std::fs::write(
        tmp.path().join("private/sum.m"),
        "function y = sum(x); y = x + 10; end",
    )
    .expect("write private builtin-name helper");
    std::fs::write(
        tmp.path().join("main.m"),
        "import pkg.*; a = helper(41); b = sum(32); r = a + b;",
    )
    .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");

    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(84.0)),
        "private helpers should shadow wildcard-imported and builtin names; upserts={:?}, diagnostics={:?}",
        outcome.workspace_delta.upserts,
        outcome.diagnostics
    );
}

#[test]
fn execute_path_request_private_function_shadows_dependency_alias_import() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let dep_root = tmp.path().join("deps/statslib");
    std::fs::create_dir_all(tmp.path().join("private")).expect("create private dir");
    std::fs::create_dir_all(&dep_root).expect("create dependency dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]

[dependencies]
statsdep = { path = "deps/statslib" }
"#,
    )
    .expect("write root manifest");
    std::fs::write(
        dep_root.join("runmat.toml"),
        r#"
[package]
name = "statslib"

[sources]
roots = ["."]
"#,
    )
    .expect("write dependency manifest");
    std::fs::write(
        dep_root.join("helper.m"),
        "function y = helper(x); y = x + 100; end",
    )
    .expect("write dependency helper");
    std::fs::write(
        tmp.path().join("private/helper.m"),
        "function y = helper(x); y = x + 1; end",
    )
    .expect("write private helper");
    std::fs::write(
        tmp.path().join("main.m"),
        "import statsdep.*; r = helper(41);",
    )
    .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");

    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(42.0)),
        "private helper should shadow same-named dependency-alias wildcard import; upserts={:?}, diagnostics={:?}",
        outcome.workspace_delta.upserts,
        outcome.diagnostics
    );
}

#[test]
fn execute_path_request_uses_dependency_aliases_to_disambiguate_same_named_functions() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    for dependency in ["left", "right"] {
        let dependency_root = tmp.path().join("deps").join(dependency);
        std::fs::create_dir_all(&dependency_root).expect("create dependency dir");
        std::fs::write(
            dependency_root.join("runmat.toml"),
            format!(
                r#"
[package]
name = "{dependency}"

[sources]
roots = ["."]
"#
            ),
        )
        .expect("write dependency manifest");
    }
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]

[dependencies]
left = { path = "deps/left" }
right = { path = "deps/right" }
"#,
    )
    .expect("write root manifest");
    std::fs::write(
        tmp.path().join("deps/left/shared.m"),
        "function y = shared(x); y = x + 10; end",
    )
    .expect("write left function");
    std::fs::write(
        tmp.path().join("deps/right/shared.m"),
        "function y = shared(x); y = x + 20; end",
    )
    .expect("write right function");
    std::fs::write(
        tmp.path().join("main.m"),
        "r = left.shared(1) + right.shared(1);",
    )
    .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");

    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(32.0)),
        "dependency aliases should select distinct same-named functions; upserts={:?}, diagnostics={:?}",
        outcome.workspace_delta.upserts,
        outcome.diagnostics
    );
}

#[test]
fn installed_project_handoff_is_the_execution_authority() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "handoff-demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("helper.m"),
        "function y = helper(x); y = x + 1; end",
    )
    .expect("write helper");
    std::fs::write(tmp.path().join("main.m"), "r = helper(41);").expect("write main");

    let frozen = runmat_package::discover_frozen_project_from(
        &tmp.path().join("main.m"),
        Default::default(),
    )
    .expect("freeze project")
    .expect("project exists");
    let handoff = runmat_package::FrozenProjectHandoff::new(frozen);
    #[cfg(not(target_arch = "wasm32"))]
    let handoff_for_failed_clear = handoff.clone();
    let expected_revision = handoff.revision();

    // A broken manifest proves compilation consumes the installed snapshot
    // instead of rediscovering the graph at execution time.
    std::fs::write(tmp.path().join("runmat.toml"), "not valid toml = [")
        .expect("invalidate manifest after freeze");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    #[cfg(not(target_arch = "wasm32"))]
    let project_runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("project lifecycle test runtime");
    #[cfg(not(target_arch = "wasm32"))]
    let installed = project_runtime.block_on(session.install_project_handoff(handoff));
    #[cfg(target_arch = "wasm32")]
    let installed = session.install_project_handoff(handoff);
    assert_eq!(installed.expect("install handoff"), expected_revision);
    assert_eq!(session.project_revision(), Some(expected_revision.clone()));

    let _cwd = push_cwd(tmp.path());
    #[cfg(not(target_arch = "wasm32"))]
    let outcome = {
        let _entered = project_runtime.enter();
        execute_path_request(&mut session, "main.m").expect("execute frozen project")
    };
    #[cfg(target_arch = "wasm32")]
    let outcome = execute_path_request(&mut session, "main.m").expect("execute frozen project");
    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(42.0)),
        "installed handoff should supply companion functions; upserts={:?}, diagnostics={:?}",
        outcome.workspace_delta.upserts,
        outcome.diagnostics
    );

    #[cfg(not(target_arch = "wasm32"))]
    let cleared = project_runtime.block_on(session.clear_project_handoff());
    #[cfg(target_arch = "wasm32")]
    let cleared = session.clear_project_handoff();
    cleared.expect("clear handoff");
    assert_eq!(session.project_revision(), None);

    #[cfg(not(target_arch = "wasm32"))]
    {
        project_runtime
            .block_on(session.install_project_handoff(handoff_for_failed_clear))
            .expect("reinstall handoff before retirement failure");
        session.shutdown_local_tasks();
        let error = project_runtime
            .block_on(session.clear_project_handoff())
            .expect_err("closed lifecycle host cannot retire MEX modules");
        assert!(error
            .to_string()
            .contains("could not clear loaded MEX modules"));
        assert_eq!(session.project_revision(), Some(expected_revision));
        assert!(session.project_handoff().is_some());
    }
}

#[test]
fn execute_path_request_resolves_package_private_function_for_active_package_source() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg/private")).expect("create package private dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(tmp.path().join("+pkg/main.m"), "r = helper(41);")
        .expect("write package source");
    std::fs::write(
        tmp.path().join("+pkg/private/helper.m"),
        "function y = helper(x); y = x + 1; end",
    )
    .expect("write package private helper");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let outcome = execute_path_request(&mut session, "+pkg/main.m").expect("exec succeeds");

    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(42.0)),
        "active package source should resolve its package private helper; upserts={:?}, diagnostics={:?}",
        outcome.workspace_delta.upserts,
        outcome.diagnostics
    );
}

#[test]
fn execute_path_request_resolves_class_folder_private_function_for_active_class_folder_source() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("@C/private")).expect("create class private dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(tmp.path().join("@C/main.m"), "r = helper(41);")
        .expect("write class-folder source");
    std::fs::write(
        tmp.path().join("@C/private/helper.m"),
        "function y = helper(x); y = x + 1; end",
    )
    .expect("write class private helper");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let outcome = execute_path_request(&mut session, "@C/main.m").expect("exec succeeds");

    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(42.0)),
        "active class-folder source should resolve its class-folder private helper; upserts={:?}, diagnostics={:?}",
        outcome.workspace_delta.upserts,
        outcome.diagnostics
    );
}

#[test]
fn execute_path_request_resolves_package_private_function_for_package_callee_only() {
    run_deep_semantic_test(|| {
        let _guard = cwd_lock();
        let tmp = tempfile::TempDir::new().expect("tempdir");
        std::fs::create_dir_all(tmp.path().join("+pkg/private"))
            .expect("create package private dir");
        std::fs::write(
            tmp.path().join("runmat.toml"),
            r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
        )
        .expect("write manifest");
        std::fs::write(
            tmp.path().join("+pkg/entry.m"),
            "function y = entry(); a = helper(40); h = @helper; b = h(41); c = feval(@helper, 42); y = a + b + c; end",
        )
        .expect("write package entry");
        std::fs::write(
            tmp.path().join("+pkg/private/helper.m"),
            "function y = helper(x); y = x + 1; end",
        )
        .expect("write package private helper");
        std::fs::write(
            tmp.path().join("main.m"),
            "r = pkg.entry(); try; leak = helper(1); leak_eid = 'NOERR'; catch e; leak_eid = e.identifier; end;",
        )
        .expect("write root source");

        let mut session = RunMatSession::with_options(false, false).expect("session init");
        let _cwd = push_cwd(tmp.path());
        let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");

        assert!(
            outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(126.0)),
            "package callee should resolve its private helper through direct, handle, and feval(@handle) routes; upserts={:?}, diagnostics={:?}",
            outcome.workspace_delta.upserts,
            outcome.diagnostics
        );
        assert!(
            outcome_has_named_upsert(
                &outcome,
                "leak_eid",
                &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:UndefinedFunction"))
            ),
            "root caller should not resolve package private helper directly; upserts={:?}, diagnostics={:?}",
            outcome.workspace_delta.upserts,
            outcome.diagnostics
        );
    });
}

#[test]
fn execute_path_request_resolves_package_private_string_routes_for_package_callee() {
    run_deep_semantic_test(|| {
        let _guard = cwd_lock();
        let tmp = tempfile::TempDir::new().expect("tempdir");
        std::fs::create_dir_all(tmp.path().join("private")).expect("create root private dir");
        std::fs::create_dir_all(tmp.path().join("+pkg/private"))
            .expect("create package private dir");
        std::fs::write(
            tmp.path().join("runmat.toml"),
            r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
        )
        .expect("write manifest");
        std::fs::write(
            tmp.path().join("private/helper.m"),
            "function y = helper(x); y = x + 100; end",
        )
        .expect("write root private helper");
        std::fs::write(
            tmp.path().join("+pkg/entry.m"),
            "function y = entry(); a = helper(40); s = str2func('helper'); b = feval(s, 41); c = feval('helper', 42); y = a + b + c; end",
        )
        .expect("write package entry");
        std::fs::write(
            tmp.path().join("+pkg/private/helper.m"),
            "function y = helper(x); y = x + 1; end",
        )
        .expect("write package private helper");
        std::fs::write(
            tmp.path().join("main.m"),
            "root_value = helper(1); pkg_value = pkg.entry();",
        )
        .expect("write root source");

        let mut session = RunMatSession::with_options(false, false).expect("session init");
        let _cwd = push_cwd(tmp.path());
        let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");

        assert!(
            outcome_has_named_upsert(&outcome, "root_value", &runmat_value::Value::Num(101.0)),
            "root source should resolve root private helper; upserts={:?}, diagnostics={:?}",
            outcome.workspace_delta.upserts,
            outcome.diagnostics
        );
        assert!(
            outcome_has_named_upsert(&outcome, "pkg_value", &runmat_value::Value::Num(126.0)),
            "package callee string routes should prefer package private helper; upserts={:?}, diagnostics={:?}",
            outcome.workspace_delta.upserts,
            outcome.diagnostics
        );
    });
}

#[test]
fn execute_path_request_package_private_function_precedes_root_private_for_package_callee() {
    run_deep_semantic_test(|| {
        let _guard = cwd_lock();
        let tmp = tempfile::TempDir::new().expect("tempdir");
        std::fs::create_dir_all(tmp.path().join("private")).expect("create root private dir");
        std::fs::create_dir_all(tmp.path().join("+pkg/private"))
            .expect("create package private dir");
        std::fs::write(
            tmp.path().join("runmat.toml"),
            r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
        )
        .expect("write manifest");
        std::fs::write(
            tmp.path().join("private/helper.m"),
            "function y = helper(x); y = x + 100; end",
        )
        .expect("write root private helper");
        std::fs::write(
            tmp.path().join("+pkg/private/helper.m"),
            "function y = helper(x); y = x + 1; end",
        )
        .expect("write package private helper");
        std::fs::write(
            tmp.path().join("+pkg/entry.m"),
            "function y = entry(); y = helper(41); end",
        )
        .expect("write package entry");
        std::fs::write(
            tmp.path().join("main.m"),
            "root_value = helper(1); pkg_value = pkg.entry();",
        )
        .expect("write root source");

        let mut session = RunMatSession::with_options(false, false).expect("session init");
        let _cwd = push_cwd(tmp.path());
        let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");

        assert!(
            outcome_has_named_upsert(&outcome, "root_value", &runmat_value::Value::Num(101.0)),
            "root source should resolve root private helper; upserts={:?}, diagnostics={:?}",
            outcome.workspace_delta.upserts,
            outcome.diagnostics
        );
        assert!(
            outcome_has_named_upsert(&outcome, "pkg_value", &runmat_value::Value::Num(42.0)),
            "package callee should prefer its package private helper over root private helper; upserts={:?}, diagnostics={:?}",
            outcome.workspace_delta.upserts,
            outcome.diagnostics
        );
    });
}

#[test]
fn execute_path_request_resolves_class_folder_private_function_for_class_folder_callee() {
    run_deep_semantic_test(|| {
        let _guard = cwd_lock();
        let tmp = tempfile::TempDir::new().expect("tempdir");
        std::fs::create_dir_all(tmp.path().join("private")).expect("create root private dir");
        std::fs::create_dir_all(tmp.path().join("@C/private")).expect("create class private dir");
        std::fs::write(
            tmp.path().join("runmat.toml"),
            r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
        )
        .expect("write manifest");
        std::fs::write(
            tmp.path().join("private/helper.m"),
            "function y = helper(x); y = x + 100; end",
        )
        .expect("write root private helper");
        std::fs::write(
            tmp.path().join("@C/entry.m"),
            "function y = entry(); a = helper(40); h = @helper; b = h(41); s = str2func('helper'); c = feval(s, 42); d = feval('helper', 43); y = a + b + c + d; end",
        )
        .expect("write class-folder entry");
        std::fs::write(
            tmp.path().join("@C/private/helper.m"),
            "function y = helper(x); y = x + 1; end",
        )
        .expect("write class private helper");
        std::fs::write(
            tmp.path().join("main.m"),
            "root_value = helper(1); class_value = C.entry();",
        )
        .expect("write root source");

        let mut session = RunMatSession::with_options(false, false).expect("session init");
        let _cwd = push_cwd(tmp.path());
        let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");

        assert!(
            outcome_has_named_upsert(&outcome, "root_value", &runmat_value::Value::Num(101.0)),
            "root source should resolve root private helper; upserts={:?}, diagnostics={:?}",
            outcome.workspace_delta.upserts,
            outcome.diagnostics
        );
        assert!(
            outcome_has_named_upsert(&outcome, "class_value", &runmat_value::Value::Num(170.0)),
            "class-folder callee should resolve its private helper through direct, handle, str2func, and feval string routes; upserts={:?}, diagnostics={:?}",
            outcome.workspace_delta.upserts,
            outcome.diagnostics
        );
    });
}

#[test]
fn execute_outcome_qualified_package_function_call_resolves_from_source_roots() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg/+sub/+ops")).expect("create package dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("+pkg/+sub/+ops/foo.m"),
        "function y = foo(); y = 42; end",
    )
    .expect("write package function");
    std::fs::write(tmp.path().join("Qualified.m"), "classdef Qualified\nmethods\nfunction y = pkg.sub.ops.foo(varargin)\ny = varargin{2}+1;\nend\nend\nend\n").expect("write qualified method");
    std::fs::write(
        tmp.path().join("main.m"),
        "r = pkg.sub.ops.foo(); obj = Qualified(); assert(pkg.sub.ops.foo(obj,7) == 8);",
    )
    .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let source_name = tmp.path().join("main.m").to_string_lossy().to_string();
    let outcome = execute_path_request(&mut session, &source_name).expect("exec succeeds");

    assert!(
        outcome.diagnostics.is_empty(),
        "qualified package function in configured sources root should resolve; diagnostics={:?}",
        outcome.diagnostics
    );
    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(42.0)),
        "qualified package function should execute and bind result; upserts={:?}",
        outcome.workspace_delta.upserts
    );
}

#[test]
fn execute_outcome_wildcard_import_resolves_from_loose_package_folder() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::write(
        tmp.path().join("+pkg/foo.m"),
        "function y = foo(); y = 42; end",
    )
    .expect("write package function");
    std::fs::write(tmp.path().join("main.m"), "import pkg.*; value = foo();")
        .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let source_name = tmp.path().join("main.m").to_string_lossy().to_string();
    let outcome = execute_path_request(&mut session, &source_name).expect("exec succeeds");

    assert!(
        outcome.diagnostics.is_empty(),
        "MATLAB package folders are valid loose-folder lookup roots; diagnostics={:?}",
        outcome.diagnostics
    );
    assert!(outcome_has_named_upsert(
        &outcome,
        "value",
        &runmat_value::Value::Num(42.0)
    ));
}

#[test]
fn execute_outcome_unqualified_helper_from_source_tree_requires_registered_symbol() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("helpers")).expect("create helper dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("helpers/add1.m"),
        "function y = add1(x); y = x + 1; end",
    )
    .expect("write helper function");
    std::fs::write(tmp.path().join("main.m"), "add1(41)").expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let source_name = tmp.path().join("main.m").to_string_lossy().to_string();
    let outcome = execute_path_request(&mut session, &source_name).expect("exec succeeds");

    assert!(
        outcome.diagnostics.is_empty(),
        "unqualified helper function in configured sources root should resolve; diagnostics={:?}",
        outcome.diagnostics
    );
}

#[test]
fn execute_path_request_resolves_sibling_function_file() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("outer.m"),
        "function out = outer(a)\nbase = 100;\nfunction y = add(x)\nbase = base + x;\ny = base;\nend\nout = add(a);\nend\n",
    )
    .expect("write outer function");
    std::fs::write(tmp.path().join("main.m"), "r = outer(5);").expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let source_name = tmp.path().join("main.m").to_string_lossy().to_string();
    let outcome = execute_path_request(&mut session, &source_name).expect("exec succeeds");

    assert!(
        outcome_has_named_upsert(&outcome, "r", &runmat_value::Value::Num(105.0)),
        "sibling function file should resolve and execute; upserts={:?}",
        outcome.workspace_delta.upserts
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn execute_path_request_resolves_and_invokes_platform_c_mex_module() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let source = tmp.path().join("native_add.c");
    std::fs::write(
        &source,
        r#"
#include "mex.h"
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    if (nlhs != 2 || nrhs != 1 || !mxIsUint64(prhs[0])) {
        mexErrMsgTxt("native_add expects one uint64 input and two outputs");
    }
    plhs[0] = mxCreateNumericMatrix(1, 1, mxUINT64_CLASS, mxREAL);
    mxGetUint64s(plhs[0])[0] = mxGetUint64s(prhs[0])[0] + 1;
    mxArray *callback_inputs[2] = {(mxArray *)prhs[0], (mxArray *)prhs[0]};
    if (mexCallMATLAB(1, &plhs[1], 2, callback_inputs, "plus") != 0) {
        mexErrMsgTxt("plus callback failed");
    }
    if (mexPutVariable("base", "from_mex", plhs[0]) != 0) {
        mexErrMsgTxt("base workspace update failed");
    }
}
"#,
    )
    .expect("write C MEX source");
    runmat_mex::MexBuild::new(&source, tmp.path())
        .compile()
        .expect("compile C MEX fixture");
    std::fs::write(
        tmp.path().join("native_add.m"),
        "function out = native_add(~); out = uint64(7); end",
    )
    .expect("write lower-precedence MATLAB function");
    std::fs::write(
        tmp.path().join("main.m"),
        "[result, doubled] = native_add(uint64(41));",
    )
    .expect("write main source");

    let _cwd = push_cwd(tmp.path());
    let source_name = tmp.path().join("main.m").to_string_lossy().to_string();
    for enable_jit in [false, true] {
        let mut session = RunMatSession::with_options(enable_jit, false).expect("session init");
        let repetitions = if enable_jit { 24 } else { 1 };
        for _ in 0..repetitions {
            let outcome = execute_path_request(&mut session, &source_name).expect("exec succeeds");
            assert!(
                outcome_has_named_upsert(
                    &outcome,
                    "result",
                    &runmat_value::Value::Int(runmat_value::IntValue::U64(42)),
                ),
                "C MEX should take precedence over a same-name MATLAB function and retain uint64 storage; diagnostics={:?}, upserts={:?}",
                outcome.diagnostics,
                outcome.workspace_delta.upserts
            );
            assert!(outcome_has_named_upsert(
                &outcome,
                "doubled",
                &runmat_value::Value::Int(runmat_value::IntValue::U64(82)),
            ));
            assert!(outcome_has_named_upsert(
                &outcome,
                "from_mex",
                &runmat_value::Value::Int(runmat_value::IntValue::U64(42)),
            ));
        }
        #[cfg(feature = "jit")]
        if enable_jit {
            assert!(
                session.stats().jit_compiled > 0,
                "MEX call site never crossed into native execution: {:?}",
                session.stats()
            );
        }
    }
}

#[test]
fn execute_path_request_resolves_sibling_function_with_arguments_block_validation() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("typed.m"),
        "function y = typed(x)\narguments\nx (1,1) double\nend\ny = x * 2;\nend\n",
    )
    .expect("write typed function");
    std::fs::write(
        tmp.path().join("main.m"),
        "ok = typed(3); try; typed('x'); catch e; eid = e.identifier; end;",
    )
    .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let source_name = tmp.path().join("main.m").to_string_lossy().to_string();
    let outcome = execute_path_request(&mut session, &source_name).expect("exec succeeds");

    assert!(
        outcome_has_named_upsert(&outcome, "ok", &runmat_value::Value::Num(6.0)),
        "typed sibling function should execute; upserts={:?}",
        outcome.workspace_delta.upserts
    );
    assert!(
        outcome_has_named_upsert(
            &outcome,
            "eid",
            &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
                "RunMat:ArgumentValidationClass"
            ))
        ),
        "typed sibling function should enforce arguments class validation; upserts={:?}",
        outcome.workspace_delta.upserts
    );
}

#[test]
fn execute_path_request_resolves_package_function_with_arguments_block_validation() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("+pkg/typed.m"),
        "function y = typed(x)\narguments\nx (1,1) double mustBeFinite\nend\ny = x * 2;\nend\n",
    )
    .expect("write package typed function");
    std::fs::write(
        tmp.path().join("main.m"),
        "ok = pkg.typed(3); try; pkg.typed([1 2]); catch e; sid = e.identifier; end; try; pkg.typed(0/0); catch e; fid = e.identifier; end;",
    )
    .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let outcome = execute_path_request(&mut session, "main.m").expect("exec succeeds");

    assert!(
        outcome_has_named_upsert(&outcome, "ok", &runmat_value::Value::Num(6.0)),
        "package typed function should execute; upserts={:?}",
        outcome.workspace_delta.upserts
    );
    assert!(
        outcome_has_named_upsert(
            &outcome,
            "sid",
            &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
                "RunMat:ArgumentValidationSize"
            ))
        ),
        "package typed function should enforce size validation; upserts={:?}",
        outcome.workspace_delta.upserts
    );
    assert!(
        outcome_has_named_upsert(
            &outcome,
            "fid",
            &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
                "RunMat:ArgumentValidationFunction"
            ))
        ),
        "package typed function should enforce mustBeFinite validation; upserts={:?}",
        outcome.workspace_delta.upserts
    );
}

#[test]
fn execute_path_request_executes_package_function_with_advanced_arguments_block() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+pkg")).expect("create package dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("+pkg/typed.m"),
        "function y = typed(x, varargin)\narguments (Repeating)\nvarargin double\nend\ny = x;\nend\n",
    )
    .expect("write package typed function");
    std::fs::write(
        tmp.path().join("main.m"),
        "r = pkg.typed(3, 4); assert(r==3);",
    )
    .expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    execute_path_request(&mut session, "main.m").expect("package repeating arguments");
}

#[test]
fn execute_outcome_reports_invalid_graph_declared_source() {
    let _files = runmat_filesystem::pin_thread_provider(std::sync::Arc::new(
        runmat_filesystem::NativeFsProvider,
    ));
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("helpers")).expect("create helper dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(tmp.path().join("helpers/bad.m"), "function y = bad(; end")
        .expect("write invalid helper function");
    std::fs::write(tmp.path().join("main.m"), "x = 1;").expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_name = tmp.path().join("main.m").to_string_lossy().to_string();
    // Naming inline input after a real file does not grant file/project access.
    execute_text_request_named_source(&mut session, &source_name, "v = 1;")
        .expect("inline display name must not discover the adjacent invalid helper");
    let error = execute_path_request(&mut session, &source_name)
        .expect_err("invalid graph-declared source must fail composition");
    let RunError::Runtime(error) = error else {
        panic!("expected project composition runtime error");
    };
    assert_eq!(
        error.identifier.as_deref(),
        Some("RunMat:ProjectComposition")
    );
    assert!(error
        .message
        .contains("failed to parse graph-declared source"));
}

#[test]
fn inline_source_display_names_do_not_require_host_path_syntax() {
    for name in [
        "<stdin>",
        "<test>",
        "remote:logical/main.m",
        "display|only?name.m",
    ] {
        let mut session = RunMatSession::with_options(false, false).expect("session init");
        let outcome = execute_text_request_named_source(&mut session, name, "answer = 42;")
            .expect("inline input must not perform filesystem lookup using its display name");
        assert!(outcome_has_named_upsert(
            &outcome,
            "answer",
            &runmat_value::Value::Num(42.0)
        ));
    }
}

#[test]
fn execute_outcome_load_statement_assigns_workspace_bindings_with_semicolon() {
    let _files = runmat_filesystem::pin_thread_provider(std::sync::Arc::new(
        runmat_filesystem::NativeFsProvider,
    ));
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let mat_path = tmp.path().join("data.mat");
    let source_path = tmp.path().join("main.m");
    let mat_path_literal = mat_path.to_string_lossy().replace('\\', "\\\\");
    let source = format!(
        "x = 42; save('{mat_path_literal}', 'x'); clear x; load('{mat_path_literal}'); y = x;"
    );
    std::fs::write(&source_path, &source).expect("write source file");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_name = source_path.to_string_lossy().to_string();
    let outcome = execute_text_request_named_source(&mut session, &source_name, &source)
        .expect("exec succeeds");

    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(42.0)
    ));
}

#[test]
fn execute_outcome_load_statement_assigns_workspace_bindings_without_semicolon() {
    let _files = runmat_filesystem::pin_thread_provider(std::sync::Arc::new(
        runmat_filesystem::NativeFsProvider,
    ));
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let mat_path = tmp.path().join("data.mat");
    let source_path = tmp.path().join("main.m");
    let mat_path_literal = mat_path.to_string_lossy().replace('\\', "\\\\");
    let source = format!(
        "x = 42; d = dictionary([1 2],[41 42]); ans = 17; save('{mat_path_literal}', 'x', 'd')\nassert(ans==17); clear x; load('{mat_path_literal}')\ny = x;"
    );
    std::fs::write(&source_path, &source).expect("write source file");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_name = source_path.to_string_lossy().to_string();
    let outcome = execute_text_request_named_source(&mut session, &source_name, &source)
        .expect("exec succeeds");

    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(42.0)
    ));
    drop(session);
    let mut fresh = RunMatSession::with_options(false, false).expect("reader init");
    let read = format!(
        "s=load('{mat_path_literal}','d'); d=s.d; assert(numEntries(d)==2); assert(d(2)==42);"
    );
    execute_text_request_named_source(&mut fresh, &source_name, &read).expect(
        "a dictionary loaded before its first constructor call supports methods and indexing",
    );
}

#[test]
fn execute_load_statement_assigns_workspace_bindings_with_semicolon() {
    let _files = runmat_filesystem::pin_thread_provider(std::sync::Arc::new(
        runmat_filesystem::NativeFsProvider,
    ));
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let mat_path = tmp.path().join("data.mat");
    let mat_path_literal = mat_path.to_string_lossy().replace('\\', "\\\\");
    let source = format!(
        "x = 42; save('{mat_path_literal}', 'x'); clear x; load('{mat_path_literal}'); y = x;"
    );

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(&mut session, &source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "z = y;").expect("follow-up succeeds");

    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(
            &upsert.key,
            abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "z"
        ) && upsert.value.to_string() == "42"
    }));
}

#[test]
fn compile_input_reports_isolated_capture_identifier() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let err = match session.compile_input(
        "function y = outer(x); isolated function z = inner(); z = x; end; y = 1; end",
    ) {
        Ok(_) => panic!("isolated nested functions should reject lexical capture"),
        Err(err) => err,
    };
    let RunError::Semantic(err) = err else {
        panic!("expected semantic isolated-capture error");
    };
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:IsolatedLexicalCaptureUnsupported")
    );
}

#[test]
fn compile_input_reports_class_self_inheritance_identifier() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let err = match session.compile_input("classdef A < A; end") {
        Ok(_) => panic!("class self-inheritance should fail semantic compilation"),
        Err(err) => err,
    };
    let RunError::Semantic(err) = err else {
        panic!("expected semantic class self-inheritance error");
    };
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:ClassSelfInheritanceInvalid")
    );
}

#[test]
fn compile_input_reports_duplicate_class_member_identifier() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
classdef A
    properties
        x
        x
    end
end
"#;
    let err = match session.compile_input(source) {
        Ok(_) => panic!("duplicate class member should fail semantic compilation"),
        Err(err) => err,
    };
    let RunError::Semantic(err) = err else {
        panic!("expected semantic duplicate class member error");
    };
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:ClassMemberDuplicate")
    );
}

#[test]
fn compile_input_reports_class_member_name_conflict_identifier() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
classdef A
    properties
        x
    end
    methods
        function y = x(obj)
            y = 1;
        end
    end
end
"#;
    let err = match session.compile_input(source) {
        Ok(_) => panic!("class property/method name conflict should fail semantic compilation"),
        Err(err) => err,
    };
    let RunError::Semantic(err) = err else {
        panic!("expected semantic class member name conflict error");
    };
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:ClassMemberNameConflict")
    );
}

#[test]
fn compile_input_reports_cell_assignment_colon_selector_identifier() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let err = match session.compile_input("c = {1,2;3,4}; c{:,2} = 9;") {
        Ok(_) => panic!("brace assignment with colon selector should fail compilation"),
        Err(err) => err,
    };
    let RunError::Compile(err) = err else {
        panic!("expected compile-time cell selector plan error");
    };
    assert_eq!(
        err.identifier.as_deref(),
        Some("RunMat:MirCellIndexPlanInvalid")
    );
}

#[test]
fn compile_input_resolves_wildcard_import_from_dependency_alias() {
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let dep_root = tmp.path().join("deps/statslib");
    std::fs::create_dir_all(&dep_root).expect("create dependency dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]

[dependencies]
statsdep = { path = "deps/statslib" }
"#,
    )
    .expect("write root manifest");
    std::fs::write(
        dep_root.join("runmat.toml"),
        r#"
[package]
name = "statslib"

[sources]
roots = ["."]
"#,
    )
    .expect("write dependency manifest");
    std::fs::write(
        dep_root.join("summarize.m"),
        "function y = summarize(x); y = x; end",
    )
    .expect("write dependency function");
    std::fs::write(tmp.path().join("main.m"), "x = 1;").expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_name = tmp.path().join("main.m").to_string_lossy().to_string();
    let prepared = session
        .compile_input_for_source_path(&source_name, "import statsdep.*; y = summarize(1);")
        .expect("compile");

    let calls = &prepared.lowering().hir_index.calls;
    assert!(
        calls.iter().any(|call| {
            matches!(
                call.kind,
                runmat_hir::CallKind::PackageFunction(_) | runmat_hir::CallKind::DirectFunction(_)
            )
        }),
        "wildcard import call should resolve through dependency alias symbols from project composition; calls={calls:#?}"
    );
}

#[test]
fn compile_input_resolves_function_handle_from_dependency_alias_wildcard_import() {
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let dep_root = tmp.path().join("deps/statslib");
    std::fs::create_dir_all(&dep_root).expect("create dependency dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]

[dependencies]
statsdep = { path = "deps/statslib" }
"#,
    )
    .expect("write root manifest");
    std::fs::write(
        dep_root.join("runmat.toml"),
        r#"
[package]
name = "statslib"

[sources]
roots = ["."]
"#,
    )
    .expect("write dependency manifest");
    std::fs::write(
        dep_root.join("summarize.m"),
        "function y = summarize(x); y = x; end",
    )
    .expect("write dependency function");
    std::fs::write(tmp.path().join("main.m"), "x = 1;").expect("write main source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_name = tmp.path().join("main.m").to_string_lossy().to_string();
    let prepared = session
        .compile_input_for_source_path(&source_name, "import statsdep.*; f = @summarize;")
        .expect("compile");

    assert!(
        prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateExternalFunctionHandle(name)
                if name == "statsdep.summarize"
                    || name == "summarize"
                    || name.ends_with(".summarize")
        ) || matches!(
            instr,
            runmat_vm::Instr::CreateFunctionHandle(name)
                if name == "summarize" || name.ends_with(".summarize")
        ) || matches!(
            instr,
            runmat_vm::Instr::CreateBoundFunctionHandle(_, name, _)
                if name == "summarize" || name.ends_with(".summarize")
        ) || matches!(
            instr,
            runmat_vm::Instr::CreateExternalBoundFunctionHandle(_, name, _)
                if name == "summarize" || name.ends_with(".summarize")
        )),
        "wildcard dependency-alias function handle should lower to exact alias-qualified external function-handle bytecode"
    );
}

#[test]
fn compile_input_does_not_leak_local_project_symbols_for_remote_source_names() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+stats")).expect("create package dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("+stats/summarize.m"),
        "function y = summarize(x); y = x; end",
    )
    .expect("write package function");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let prepared = session
        .compile_input_for_source_name("remote:scripts/main.m", "import stats.*; y = summarize(1);")
        .expect("compile");

    assert!(
        !prepared
            .lowering()
            .hir_index
            .calls
            .iter()
            .any(|call| matches!(call.kind, runmat_hir::CallKind::PackageFunction(_))),
        "remote-style source names should not pull local project symbols into wildcard import resolution"
    );
}

#[test]
fn compile_input_does_not_leak_local_project_symbols_for_colon_remote_name() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("+stats")).expect("create package dir");
    std::fs::write(
        tmp.path().join("runmat.toml"),
        r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        tmp.path().join("+stats/summarize.m"),
        "function y = summarize(x); y = x; end",
    )
    .expect("write package function");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let _cwd = push_cwd(tmp.path());
    let prepared = session
        .compile_input_for_source_name("remote:main.m", "import stats.*; y = summarize(1);")
        .expect("compile");

    assert!(
        !prepared
            .lowering()
            .hir_index
            .calls
            .iter()
            .any(|call| matches!(call.kind, runmat_hir::CallKind::PackageFunction(_))),
        "colon-style remote source names should not pull local project symbols into wildcard import resolution"
    );
}

#[test]
fn end_offset_indexing_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [1, 2, 3]; y = A(end-1);";
    let prepared = session.compile_input(source).expect("compile end indexing");
    assert!(
        prepared.bytecode.layout.is_some(),
        "end-offset indexing should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "2");
}

#[test]
fn end_offset_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [1, 2, 3]; A(end-1) = 9; y = A(2);";
    let prepared = session
        .compile_input(source)
        .expect("compile end assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "end-offset assignment should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "9");
}

#[test]
fn indexed_deletion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [1, 2, 3]; A(2) = []; y = A(2);";
    let prepared = session
        .compile_input(source)
        .expect("compile indexed deletion");
    assert!(
        prepared.bytecode.layout.is_some(),
        "indexed deletion should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::StoreIndexDelete(1))),
        "indexed deletion should lower to explicit delete store bytecode"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "3");
}

#[test]
fn cell_brace_empty_assignment_is_not_deletion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        C = {1, 2}; C{1} = []; y = C{2};
        box.rows = cell(0,1);
        box.rows{1,1} = 3;
        saved = box;
        key = 'rows';
        box.(key){2,1} = [];
        box.rows{1,2} = 4;
        assert(isequal(box.rows, {3,4;[],[]}) && isequal(saved.rows,{3}));
    "#;
    let prepared = session
        .compile_input(source)
        .expect("compile cell brace empty assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "cell brace empty assignment should compile through semantic HIR/MIR/VM"
    );
    assert!(
        !prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::StoreIndexCellDelete { .. })),
        "cell brace assignment should not lower to deletion bytecode"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "2");
}

#[test]
fn complex_matrix_literal_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [1+1i, 2+2i, 3+3i]; y = A(2);";
    let prepared = session
        .compile_input(source)
        .expect("compile complex matrix literal");
    assert!(
        prepared.bytecode.layout.is_some(),
        "complex matrix literal should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "2+2i");
}

#[test]
fn complex_indexed_deletion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [1+1i, 2+2i, 3+3i]; A(2) = []; y = A(2);";
    let prepared = session
        .compile_input(source)
        .expect("compile complex indexed deletion");
    assert!(
        prepared.bytecode.layout.is_some(),
        "complex indexed deletion should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "3+3i");
}

#[test]
fn real_tensor_complex_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [1, 2, 3]; A(2) = 4+5i; y = A(2);";
    let prepared = session
        .compile_input(source)
        .expect("compile real tensor complex assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "real tensor complex assignment should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "4+5i");
}

#[test]
fn real_tensor_2d_complex_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [1, 2; 3, 4]; A(1, 2) = 5+6i; y = A(1, 2);";
    let prepared = session
        .compile_input(source)
        .expect("compile real tensor 2d complex assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "real tensor 2d complex assignment should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "5+6i");
}

#[test]
fn cell_paren_deletion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2, 3}; C(2) = []; y = C{2};";
    let prepared = session
        .compile_input(source)
        .expect("compile cell paren deletion");
    assert!(
        prepared.bytecode.layout.is_some(),
        "cell paren deletion should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "3");
}

#[test]
fn cell_paren_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2, 3}; C(2) = {4}; y = C{2};";
    let prepared = session
        .compile_input(source)
        .expect("compile cell paren assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "cell paren assignment should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "4");
}

#[test]
fn cell_2d_paren_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2; 3, 4}; C(1, 2) = {9}; y = C{1, 2};";
    let prepared = session
        .compile_input(source)
        .expect("compile 2d cell paren assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "2d cell paren assignment should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "9");
}

#[test]
fn cell_2d_linear_indexing_is_column_major_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2; 3, 4}; y = C{3};";
    let prepared = session
        .compile_input(source)
        .expect("compile 2d cell linear indexing");
    assert!(
        prepared.bytecode.layout.is_some(),
        "2d cell linear indexing should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "2");
}

#[test]
fn cell_2d_expansion_is_column_major_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2; 3, 4}; [a, b, c, d] = C{:}; y = c;";
    let prepared = session
        .compile_input(source)
        .expect("compile 2d cell expansion");
    assert!(
        prepared.bytecode.layout.is_some(),
        "2d cell expansion should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "2");
}

#[test]
fn if_else_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "x = 2; if x > 1; y = 10; else; y = 20; end";
    let prepared = session.compile_input(source).expect("compile if else");
    assert!(
        prepared.bytecode.layout.is_some(),
        "if/else should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "10");
}

#[test]
fn switch_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "x = 2; switch x; case 1; y = 10; case 2; y = 20; otherwise; y = 30; end";
    let prepared = session.compile_input(source).expect("compile switch");
    assert!(
        prepared.bytecode.layout.is_some(),
        "switch should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "20");
}

#[test]
fn global_statement_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "global g; g = 7; y = g;";
    let prepared = session.compile_input(source).expect("compile global");
    assert!(
        prepared.bytecode.layout.is_some(),
        "global statement should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "7");
}

#[test]
fn global_alias_survives_base_workspace_reconciliation_at_reentry() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(&mut session, "g = 1;").expect("seed same-named base binding");

    let outcome = execute_text_request(
        &mut session,
        "global g; g = 9; unrelated = 2; who; observed = g;",
    )
    .expect("global alias should remain authoritative across workspace reentry");
    assert!(outcome_has_named_upsert(
        &outcome,
        "observed",
        &runmat_value::Value::Num(9.0)
    ));
}

#[test]
fn range_slice_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [1, 2, 3, 4]; B = A(2:3); y = B(2);";
    let prepared = session.compile_input(source).expect("compile range slice");
    assert!(
        prepared.bytecode.layout.is_some(),
        "range slice should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| { matches!(instr, runmat_vm::Instr::IndexSlice(..)) }),
        "range indexing should lower to slice bytecode"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "3");
}

#[test]
fn end_expression_user_function_call_uses_semantic_identity() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source =
        "function y = pick(n)\n  y = n;\nend\nx = [10 20 30 40 50 60 70 80]; a = x(pick(end-3));";
    let prepared = session
        .compile_input(source)
        .expect("compile end-expression function call");
    let saw_contextual_end = prepared.bytecode.instructions.iter().any(|instr| {
        matches!(
            instr,
            runmat_vm::Instr::LoadContextualIndexEnd { component: 0 }
        )
    });
    let saw_semantic_call = prepared.bytecode.instructions.iter().any(|instr| {
        matches!(
            instr,
            runmat_vm::Instr::CallSemanticFunctionMulti(_, _, _)
                | runmat_vm::Instr::CallSemanticFunctionExpandMultiOutput(_, _, _)
                | runmat_vm::Instr::CallFunctionMulti {
                    identity: runmat_hir::CallableIdentity::ExternalFunction { .. },
                    ..
                }
                | runmat_vm::Instr::CallFunctionExpandMultiOutput {
                    identity: runmat_hir::CallableIdentity::ExternalFunction { .. },
                    ..
                }
        )
    });
    assert!(
        saw_contextual_end && saw_semantic_call,
        "end-expression user calls should carry semantic function identity"
    );
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "50"
    }));
}

#[test]
fn end_expression_session_function_call_uses_semantic_identity() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction y = pick(n)\n  y = n;\nend",
    )
    .expect("define session function");
    let source = "x = [10 20 30 40 50 60 70 80]; a = x(pick(end-3));";
    let prepared = session
        .compile_input(source)
        .expect("compile session end-expression function call");
    let saw_contextual_end = prepared.bytecode.instructions.iter().any(|instr| {
        matches!(
            instr,
            runmat_vm::Instr::LoadContextualIndexEnd { component: 0 }
        )
    });
    let saw_semantic_call = prepared.bytecode.instructions.iter().any(|instr| {
        matches!(
            instr,
            runmat_vm::Instr::CallSemanticFunctionMulti(_, _, _)
                | runmat_vm::Instr::CallSemanticFunctionExpandMultiOutput(_, _, _)
                | runmat_vm::Instr::CallFunctionMulti {
                    identity: runmat_hir::CallableIdentity::ExternalFunction { .. },
                    ..
                }
                | runmat_vm::Instr::CallFunctionExpandMultiOutput {
                    identity: runmat_hir::CallableIdentity::ExternalFunction { .. },
                    ..
                }
        )
    });
    assert!(
        saw_contextual_end && saw_semantic_call,
        "session end-expression user calls should carry semantic function identity"
    );
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "50"
    }));
}

#[test]
fn for_range_loop_uses_semantic_vm_without_rerunning_prefix() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(&mut session, "prefix = 0;").expect("seed prefix");
    let source = "prefix = prefix + 1; s = 0; for i = 1:3; s = s + i; end; y = s + prefix;";
    let prepared = session.compile_input(source).expect("compile for loop");
    assert!(
        prepared.bytecode.layout.is_some(),
        "for range loops should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let y_outcome = execute_text_request(&mut session, "y").expect("read y");
    let y = y_outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(y.to_string(), "7");
    let s_outcome = execute_text_request(&mut session, "s").expect("read s");
    let s = s_outcome
        .flow
        .durable_workspace_value()
        .expect("s should be readable from workspace");
    assert_eq!(s.to_string(), "6");
    let prefix_outcome = execute_text_request(&mut session, "prefix").expect("read prefix");
    let prefix = prefix_outcome
        .flow
        .durable_workspace_value()
        .expect("prefix should be readable from workspace");
    assert_eq!(prefix.to_string(), "1");
}

#[test]
fn clear_before_for_range_loop_does_not_panic_on_hidden_loop_slots() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "clear; n = 3; s = 0; for i = 1:n; s = s + i; end; y = s;";
    let prepared = session.compile_input(source).expect("compile for loop");
    assert!(
        prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::LoadVar(index) if !prepared.bytecode.var_names.contains_key(index)
        )),
        "range-loop bytecode should read unnamed compiler-private slots"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "6");
}

#[test]
fn clear_before_indexed_for_loop_does_not_panic_on_hidden_loop_slots() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "\
        clear; \
        L = pi; \
        n = 3; \
        dx = L / n; \
        x = linspace(0, L, n); \
        u = zeros(n, 1); \
        for i = 1:n; \
            x(i) = i * dx; \
            u(i, 1) = sin(pi * x(i) / L); \
        end; \
        y = u(2, 1);";
    let prepared = session.compile_input(source).expect("compile indexed loop");
    assert!(
        prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::LoadVar(index) if !prepared.bytecode.var_names.contains_key(index)
        )),
        "indexed range-loop bytecode should read unnamed compiler-private slots"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    match value {
        runmat_value::Value::Num(actual) => {
            let expected = (2.0 * std::f64::consts::PI / 3.0).sin();
            assert!((actual - expected).abs() < 1e-12);
        }
        other => panic!("expected numeric scalar, got {other:?}"),
    }
}

#[test]
fn while_loop_uses_semantic_vm_without_rerunning_prefix() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "x = 0; while x < 3; x = x + 1; end; y = x;";
    let prepared = session.compile_input(source).expect("compile while loop");
    assert!(
        prepared.bytecode.layout.is_some(),
        "while loops should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "3");
}

#[test]
fn range_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [1, 2, 3, 4]; A(2:3) = 9; y = A(3);";
    let prepared = session
        .compile_input(source)
        .expect("compile range assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "range assignment should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| { matches!(instr, runmat_vm::Instr::StoreSlice(..)) }),
        "range assignment should lower to slice store bytecode"
    );
    assert!(
        !prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::StoreIndex(1))),
        "range assignment should not rely on StoreIndex fallback"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "9");
}

#[test]
fn range_assignment_vector_rhs_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [1, 2, 3, 4]; A(2:3) = [8, 9]; y = A(3);";
    let prepared = session
        .compile_input(source)
        .expect("compile range vector assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "range vector assignment should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| { matches!(instr, runmat_vm::Instr::StoreSlice(..)) }),
        "range vector assignment should lower to slice store bytecode"
    );
    assert!(
        !prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::StoreIndex(1))),
        "range vector assignment should not rely on StoreIndex fallback"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "9");
}

#[test]
fn range_deletion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [1, 2, 3, 4]; A(2:3) = []; y = A(2);";
    let prepared = session
        .compile_input(source)
        .expect("compile range deletion");
    assert!(
        prepared.bytecode.layout.is_some(),
        "range deletion should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| { matches!(instr, runmat_vm::Instr::StoreSliceDelete(..)) }),
        "range deletion should lower to explicit slice deletion bytecode"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "4");
}

#[test]
fn range_complex_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [1, 2, 3, 4]; A(2:3) = 8+9i; y = A(3);";
    let prepared = session
        .compile_input(source)
        .expect("compile complex range assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "complex range assignment should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "8+9i");
}

#[test]
fn logical_indexing_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [10, 20, 30]; B = A([true, false, true]); y = B(2);";
    let prepared = session
        .compile_input(source)
        .expect("compile logical indexing");
    assert!(
        prepared.bytecode.layout.is_some(),
        "logical indexing should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::IndexSlice(..))),
        "logical indexing should lower to slice bytecode"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "30");
}

#[test]
fn logical_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [10, 20, 30]; A([true, false, true]) = 5; y = A(3);";
    let prepared = session
        .compile_input(source)
        .expect("compile logical assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "logical assignment should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::StoreSlice(..))),
        "logical assignment should lower to slice store bytecode"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "5");
}

#[test]
fn mixed_logical_numeric_matrix_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [true, 2, false]; y = A(2);";
    let prepared = session
        .compile_input(source)
        .expect("compile mixed logical numeric matrix");
    assert!(
        prepared.bytecode.layout.is_some(),
        "mixed logical numeric matrix should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "2");
}

#[test]
fn mixed_logical_complex_matrix_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [true, 2+3i, false]; y = A(1);";
    let prepared = session
        .compile_input(source)
        .expect("compile mixed logical complex matrix");
    assert!(
        prepared.bytecode.layout.is_some(),
        "mixed logical complex matrix should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "1");
}

#[test]
fn cell_2d_range_expansion_is_column_major_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2; 3, 4}; [a, b] = C{2:3}; y = b;";
    let prepared = session
        .compile_input(source)
        .expect("compile 2d cell range expansion");
    assert!(
        prepared.bytecode.layout.is_some(),
        "2d cell range expansion should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "2");
}

#[test]
fn cell_range_paren_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2, 3, 4}; C(2:3) = {8, 9}; y = C{3};";
    let prepared = session
        .compile_input(source)
        .expect("compile cell range paren assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "cell range paren assignment should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| { matches!(instr, runmat_vm::Instr::StoreSlice(..)) }),
        "cell range paren assignment should lower to slice store bytecode"
    );
    assert!(
        !prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::StoreIndex(1))),
        "cell range paren assignment should not rely on StoreIndex fallback"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "9");
}

#[test]
fn cell_range_deletion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2, 3, 4}; C(2:3) = []; y = C{2};";
    let prepared = session
        .compile_input(source)
        .expect("compile cell range deletion");
    assert!(
        prepared.bytecode.layout.is_some(),
        "cell range deletion should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| { matches!(instr, runmat_vm::Instr::StoreSliceDelete(..)) }),
        "cell range deletion should lower to explicit slice deletion bytecode"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "4");
}

#[test]
fn cell_colon_paren_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2}; C(:) = {8, 9}; y = C{2};";
    let prepared = session
        .compile_input(source)
        .expect("compile cell colon paren assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "cell colon paren assignment should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::StoreSlice(..))),
        "cell colon paren assignment should lower to slice store bytecode"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "9");
}

#[test]
fn workspace_read_across_submissions_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(&mut session, "x = 42;").expect("seed workspace");

    let prepared = session.compile_input("x").expect("compile workspace read");
    assert!(
        prepared.bytecode.layout.is_some(),
        "workspace read should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, "x").expect("read workspace value");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("workspace read should return a durable value");
    assert_eq!(value.to_string(), "42");
}

#[test]
fn dynamic_workspace_eval_mutates_and_reads_current_workspace() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        eval('dyn_x = 41;');
        dyn_y = eval('dyn_x + 1');
        eval('dyn_x = 41;', 'dyn_x = 0;');
        assert(eval('error("bad")', 'dyn_x + 1') == 42);
        eval('error("bad")', 'dyn_x = dyn_y - 1;');
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(!outcome
        .streams
        .iter()
        .any(|entry| entry.text.contains("ans =")));
    assert!(outcome_has_named_upsert(
        &outcome,
        "dyn_x",
        &runmat_value::Value::Num(41.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "dyn_y",
        &runmat_value::Value::Num(42.0)
    ));

    let outcome = execute_text_request(&mut session, "dyn_x + dyn_y").expect("read workspace");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("dynamic workspace variables should persist");
    assert_eq!(value.to_string(), "83");
}

#[test]
fn dynamic_workspace_evalc_captures_console_without_stream_leak() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        [captured, value] = evalc('evalc_x = 5; disp(evalc_x); evalc_x + 2');
        after = value + 5;
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    let captured =
        outcome_named_upsert_value(&outcome, "captured").expect("captured should be assigned");
    assert_eq!(
        captured,
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("     5\n"))
    );
    assert_eq!(stdout_text(&outcome), "");
    assert!(outcome_has_named_upsert(
        &outcome,
        "value",
        &runmat_value::Value::Num(7.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "after",
        &runmat_value::Value::Num(12.0)
    ));

    let outcome = execute_text_request(&mut session, "evalc_x").expect("read evalc workspace var");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("evalc assignment should persist");
    assert_eq!(*value, runmat_value::Value::Num(5.0));
}

#[test]
fn scheduler_messages_use_the_installed_session_handler() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let mut other = RunMatSession::with_options(false, false).expect("another session");
    let outcome = execute_text_request(
        &mut session,
        "dctSchedulerMessage(4,'No handler %d',1); setSchedulerMessageHandler(@disp);",
    )
    .expect("install scheduler handler");
    assert!(!outcome.has_errors());
    assert_eq!(stdout_text(&outcome), "");

    let outcome = execute_text_request(
        &mut session,
        r#"
        assert(strcmp(disp('probe'), 'shadowed'));
        dctSchedulerMessage(6,'%s: %d\nnext','job',17)
        function text = disp(value)
            text = 'shadowed';
        end
        "#,
    )
    .expect("deliver scheduler message");
    assert!(!outcome.has_errors());
    assert_eq!(stdout_text(&outcome), "job: 17\nnext\n");

    let outcome = execute_text_request(&mut other, "dctSchedulerMessage(6,'Another session');")
        .expect("run unrelated session");
    assert!(!outcome.has_errors());
    assert_eq!(stdout_text(&outcome), "");
}

#[test]
fn dynamic_workspace_evalc_returns_empty_capture_for_silent_source() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(&mut session, "captured = evalc('silent_x = 9;');")
        .expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "captured",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(""))
    ));

    let outcome = execute_text_request(&mut session, "silent_x").expect("read workspace");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("silent evalc assignment should persist");
    assert_eq!(*value, runmat_value::Value::Num(9.0));
}

#[test]
fn dynamic_workspace_evalc_captures_implicit_expression_display() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let mut direct = RunMatSession::with_options(false, false).expect("session init");
    for source in ["2 + 3", "disp(4); 2 + 3", "2 + 3;"] {
        let displayed = execute_text_request(&mut direct, source).expect("ordinary statement");
        let expected = stdout_text(&displayed);
        assert_eq!(expected.is_empty(), source.ends_with(';'));
        let outcome = execute_text_request(&mut session, &format!("captured = evalc('{source}');"))
            .expect("exec succeeds");
        let expected = runmat_value::Value::CharArray(runmat_value::CharArray::new_row(&expected));
        assert_eq!(
            outcome_named_upsert_value(&outcome, "captured"),
            Some(&expected),
            "evalc capture differs for source `{source}`"
        );
        assert_eq!(stdout_text(&outcome), "");
    }
}

#[test]
fn dynamic_workspace_evalc_rejects_more_outputs_than_source_produces() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let valid = execute_text_request(
        &mut session,
        "[text, a, b] = evalc('disp(2);size(ones(2,3))'); assert(a == 2 && b == 3 && ~isempty(text));",
    ).unwrap();
    assert!(!valid.has_errors());
    assert_eq!(stdout_text(&valid), "");
    // The callee now receives the requested output count and rejects it
    // before evalc can package a result.
    let outcome = execute_text_request(&mut session, "[captured, a, b] = evalc('disp(1)');")
        .expect("exec returns diagnostics");
    assert!(outcome.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RunMat:disp:TooManyOutputs"
            && diagnostic
                .message
                .contains("does not return output arguments")
    }));
}

#[test]
fn runtests_runs_script_test_file_and_restores_workspace() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let _cwd = push_cwd(tmp.path());
    std::fs::write(
        tmp.path().join("testSmoke.m"),
        "assert(1); leaked_from_test = 99;",
    )
    .expect("write test");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        "sentinel = 3; results = runtests('testSmoke.m'); leakVisible = exist('leaked_from_test','var'); after = sentinel + 4;",
    )
    .expect("exec succeeds");

    let results =
        outcome_named_upsert_value(&outcome, "results").expect("results should be assigned");
    let runmat_value::Value::Object(obj) = results else {
        panic!("expected scalar TestResult object, got {results:?}");
    };
    assert!(obj.is_class(runmat_runtime::testing::TEST_RESULT_CLASS));
    assert_eq!(
        obj.properties().get("Passed"),
        Some(&runmat_value::Value::Bool(true))
    );
    assert_eq!(
        obj.properties().get("Failed"),
        Some(&runmat_value::Value::Bool(false))
    );
    assert!(outcome_has_named_upsert(
        &outcome,
        "leakVisible",
        &runmat_value::Value::Num(0.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "after",
        &runmat_value::Value::Num(7.0)
    ));
}

#[test]
fn runtests_records_failing_script_test_as_result() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let _cwd = push_cwd(tmp.path());
    std::fs::write(tmp.path().join("testFailure.m"), "assert(false, 'boom');").expect("write test");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        r#"
        results = runtests('testFailure.m');
        records = results.Details.DiagnosticRecord;
        assert(numel(records) == 1 && contains(records(1).Report, 'boom'));
        "#,
    )
    .expect("exec succeeds");
    assert!(
        outcome.diagnostics.is_empty(),
        "runtests should convert test failure into a result, got {:?}",
        outcome.diagnostics
    );

    let results =
        outcome_named_upsert_value(&outcome, "results").expect("results should be assigned");
    let runmat_value::Value::Object(obj) = results else {
        panic!("expected scalar TestResult object, got {results:?}");
    };
    assert_eq!(
        obj.properties().get("Passed"),
        Some(&runmat_value::Value::Bool(false))
    );
    assert_eq!(
        obj.properties().get("Failed"),
        Some(&runmat_value::Value::Bool(true))
    );
    let text: String = outcome
        .streams
        .iter()
        .map(|entry| entry.text.as_str())
        .collect();
    assert!(
        text.contains("boom") && text.contains("1 failed"),
        "{text:?}"
    );
}

#[test]
fn runtests_discovers_subfolder_tests_when_requested() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let _cwd = push_cwd(tmp.path());
    std::fs::create_dir_all(tmp.path().join("nested")).expect("create nested");
    std::fs::write(tmp.path().join("testRoot.m"), "assert(1);").expect("write root test");
    std::fs::write(tmp.path().join("nested").join("testChild.m"), "assert(1);")
        .expect("write child test");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        "results = runtests('.', 'IncludeSubfolders', true);",
    )
    .expect("exec succeeds");

    let results =
        outcome_named_upsert_value(&outcome, "results").expect("results should be assigned");
    let runmat_value::Value::ObjectArray(array) = results else {
        panic!("expected TestResult object array, got {results:?}");
    };
    assert_eq!(array.shape(), &[1, 2]);
    assert!(array
        .class_name()
        .is(runmat_runtime::testing::TEST_RESULT_CLASS));
    for value in array.data() {
        let runmat_value::Value::Object(obj) = value else {
            panic!("expected TestResult object, got {value:?}");
        };
        assert_eq!(
            obj.properties().get("Passed"),
            Some(&runmat_value::Value::Bool(true))
        );
    }
}

#[test]
fn runtests_no_arg_discovers_current_folder_without_recursing() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let _cwd = push_cwd(tmp.path());
    std::fs::create_dir_all(tmp.path().join("nested")).expect("create nested");
    std::fs::write(tmp.path().join("testRoot.m"), "assert(1);").expect("write root test");
    std::fs::write(
        tmp.path().join("nested").join("testChild.m"),
        "assert(false);",
    )
    .expect("write child test");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(&mut session, "results = runtests;")
        .expect("no-arg runtests succeeds");

    let results =
        outcome_named_upsert_value(&outcome, "results").expect("results should be assigned");
    let runmat_value::Value::Object(obj) = results else {
        panic!("expected only root TestResult object, got {results:?}");
    };
    assert_eq!(
        obj.properties().get("Passed"),
        Some(&runmat_value::Value::Bool(true))
    );
}

#[test]
fn runtests_basefolder_constrains_relative_target_resolution() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let _cwd = push_cwd(tmp.path());
    std::fs::create_dir_all(tmp.path().join("suite")).expect("create suite");
    std::fs::write(tmp.path().join("testScoped.m"), "assert(false);").expect("write root test");
    std::fs::write(tmp.path().join("suite").join("testScoped.m"), "assert(1);")
        .expect("write suite test");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        "results = runtests('testScoped', 'BaseFolder', 'suite');",
    )
    .expect("basefolder runtests succeeds");
    let results =
        outcome_named_upsert_value(&outcome, "results").expect("results should be assigned");
    let runmat_value::Value::Object(obj) = results else {
        panic!("expected suite TestResult object, got {results:?}");
    };
    assert_eq!(
        obj.properties().get("Passed"),
        Some(&runmat_value::Value::Bool(true))
    );
    let test_file = obj
        .properties()
        .get("TestFile")
        .expect("test file")
        .to_string();
    assert!(test_file.contains("suite"), "test file was {test_file:?}");
}

#[test]
fn runtests_accepts_useparallel_false() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let _cwd = push_cwd(tmp.path());
    std::fs::write(tmp.path().join("testSerial.m"), "assert(1);").expect("write test");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        "results = runtests('testSerial.m', 'UseParallel', false);",
    )
    .expect("exec succeeds");
    assert!(
        outcome.diagnostics.is_empty(),
        "UseParallel=false should be accepted, got {:?}",
        outcome.diagnostics
    );
}

#[test]
fn runtests_runs_zero_argument_function_tests() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let _cwd = push_cwd(tmp.path());
    std::fs::write(
        tmp.path().join("functionTests.m"),
        r#"
function helper()
end

function testAlpha()
  assert(1);
end

function out = betaTest()
  out = 0;
  assert(1);
end
"#,
    )
    .expect("write function test file");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(&mut session, "results = runtests('functionTests.m');")
        .expect("exec succeeds");
    let results =
        outcome_named_upsert_value(&outcome, "results").expect("results should be assigned");
    let runmat_value::Value::ObjectArray(array) = results else {
        panic!("expected function TestResult object array, got {results:?}");
    };
    assert_eq!(array.shape(), &[1, 2]);
    assert!(array
        .class_name()
        .is(runmat_runtime::testing::TEST_RESULT_CLASS));
    for value in array.data() {
        let runmat_value::Value::Object(obj) = value else {
            panic!("expected TestResult object, got {value:?}");
        };
        assert_eq!(
            obj.properties().get("Passed"),
            Some(&runmat_value::Value::Bool(true))
        );
    }
}

#[test]
fn testsuite_and_testrunner_share_semantic_core_discovery_and_selection() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let _cwd = push_cwd(tmp.path());
    std::fs::write(
        tmp.path().join("selectionTests.m"),
        r#"
function tests = selectionTests()
  tests = functiontests(localfunctions);
end

function testAlpha(testCase)
  testCase.log('Terse', 'record-this');
  testCase.log('Detailed', 'record-only-when-requested');
  testCase.onFailure(["alpha-failure-context", "alpha-second-context"]);
  testCase.onFailure(@() disp('alpha-callback-context'));
  testCase.verifyEqual(1, 2, 'alpha-failed');
  testCase.onFailure("registered after failure");
end

function testBeta(testCase)
  testCase.log(matlab.automation.Verbosity.Detailed, 'runner-visible-log');
  assert(contains(path(), 'prebuilt-parent-path'));
  rmpath('prebuilt-parent-path');
  assert(~contains(path(), 'prebuilt-parent-path'));
  testCase.verifyThat([1 2], matlab.unittest.constraints.IsFinite());
  testCase.verifyThat(1, matlab.unittest.constraints.IsOfClass("double"));
  testCase.verifyThat(struct('count',1), matlab.unittest.constraints.HasField('count'));
  check = matlab.unittest.constraints.Eventually(matlab.unittest.constraints.IsEqualTo(7), 'WithTimeoutOf', 0);
  testCase.verifyThat(@() 7, check);
  testCase.verifyEqual(check.FinalReturnValue, 7);
  testCase.verifyTrue(true);
end

function testZeta(testCase)
  testCase.onFailure('uncaught-failure-context');
  testCase.onFailure(@() disp('uncaught-callback-context'));
  error('RunMat:Fixture:OriginalError', 'original test exception');
end

function testSkip(testCase)
  testCase.onFailure('assumption ignored by default');
  testCase.onFailure('assumption requested', IncludingAssumptionFailures=true);
  testCase.assumeTrue(false);
end

function setup(testCase)
  testCase.onFailure(@() disp('setup-callback-context'));
end
"#,
    )
    .expect("write function test file");
    std::fs::create_dir(tmp.path().join("prebuilt-parent-path")).expect("caller path directory");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        "addpath('prebuilt-parent-path'); suite = testsuite('selectionTests.m', 'Name', 'selectionTests/testBet?', 'ProcedureName', 'testBeta'); runner = matlab.unittest.TestRunner.withTextOutput('LoggingLevel', matlab.automation.Verbosity.Detailed); results = runner.run(suite); assert(contains(path(), 'prebuilt-parent-path'));",
    )
    .expect("exec succeeds");
    assert!(
        outcome.diagnostics.is_empty(),
        "semantic suite execution should succeed: {:?}",
        outcome.diagnostics
    );
    let suite = outcome_named_upsert_value(&outcome, "suite").expect("suite should be assigned");
    let runmat_value::Value::Object(suite) = suite else {
        panic!("expected selected scalar TestSuite, got {suite:?}");
    };
    assert_eq!(
        suite.properties().get("ProcedureName"),
        Some(&runmat_value::Value::String("testBeta".into()))
    );
    let results =
        outcome_named_upsert_value(&outcome, "results").expect("results should be assigned");
    let runmat_value::Value::Object(result) = results else {
        panic!("expected selected scalar TestResult, got {results:?}");
    };
    assert_eq!(
        result.properties().get("Passed"),
        Some(&runmat_value::Value::Bool(true))
    );
    #[cfg(not(target_arch = "wasm32"))]
    assert!(matches!(
        result.properties().get("Duration"),
        Some(runmat_value::Value::Num(seconds)) if seconds.is_finite() && *seconds > 0.0
    ));
    assert!(matches!(
        result.properties().get("Details"),
        Some(runmat_value::Value::Struct(details)) if details.fields.is_empty()
    ));
    let text: String = outcome
        .streams
        .iter()
        .map(|entry| entry.text.as_str())
        .collect();
    assert!(
        text.contains("1 passed, 0 failed, 0 incomplete"),
        "{text:?}"
    );
    assert!(text.contains("runner-visible-log"), "{text:?}");
    let explicit = execute_text_request(
        &mut session,
        r#"
        import matlab.unittest.plugins.DiagnosticsRecordingPlugin
        recorder = DiagnosticsRecordingPlugin(IncludingPassingDiagnostics=true, ...
            LoggingLevel="Detailed", OutputDetail="None");
        assert(recorder.IncludePassingDiagnostics);
        assert(isa(recorder.LoggingLevel, 'matlab.automation.Verbosity'));
        runner = testrunner("minimal");
        runner.addPlugin(recorder);
        results = runner.run(suite);
        assert(results.Passed);
        records = results.Details.DiagnosticRecord;
        % testBeta logs once and runs four constraints, verifyEqual and verifyTrue.
        assert(numel(records) == 7);
        assert(strcmp(records(1).Event, 'DiagnosticLogged'));
        passing = records.selectPassed();
        assert(numel(passing) == 6);
        for k = 1:6
            assert(strcmp(records(k+1).Event, 'VerificationPassed'));
            assert(strcmp(passing(k).Event, 'VerificationPassed') && isempty(passing(k).Report));
        end
        "#,
    )
    .expect("exec succeeds");
    assert!(
        explicit.diagnostics.is_empty(),
        "{:?}",
        explicit.diagnostics
    );
    assert!(explicit.streams.iter().next().is_none());
    let quiet = execute_text_request(
        &mut session,
        "runner = testrunner('textoutput', 'OutputDetail', 0, 'LoggingLevel', 4); results = runner.run(suite);",
    )
    .expect("exec succeeds");
    assert!(quiet.diagnostics.is_empty(), "{:?}", quiet.diagnostics);
    assert!(quiet.streams.iter().next().is_none());
    let minimal = execute_text_request(
        &mut session,
        "import matlab.unittest.TestRunner; runner = TestRunner.withNoPlugins; assert(isempty(runner.Plugins)); results = runner.run(suite);",
    )
    .expect("exec succeeds");
    assert!(minimal.diagnostics.is_empty(), "{:?}", minimal.diagnostics);
    assert!(minimal.streams.iter().next().is_none());
    let Some(runmat_value::Value::Object(result)) = outcome_named_upsert_value(&minimal, "results")
    else {
        panic!("minimal runner should return the selected test result");
    };
    assert_eq!(
        result.properties().get("Passed"),
        Some(&runmat_value::Value::Bool(true))
    );
    assert!(matches!(
        result.properties().get("Details"),
        Some(runmat_value::Value::Struct(details)) if details.fields.is_empty()
    ));
    std::fs::write(
        tmp.path().join("otherSelectionTests.m"),
        r#"function tests = otherSelectionTests()
    tests = functiontests(localfunctions);
end
function testAlpha(testCase)
    error('RunMat:Fixture:UnexpectedSelection', 'do not run the other testAlpha');
end
function testBeta(testCase)
    testCase.log('Terse', 'exact-ordered-repeat');
    assert(contains(path(), 'prebuilt-parent-path'), 'The prior test must restore the inherited path');
    fixture = matlab.unittest.fixtures.PathFixture('prebuilt-parent-path');
    fixture = testCase.applyFixture(fixture);
    rmpath('prebuilt-parent-path');
    testCase.verifyFalse(contains(path(), 'prebuilt-parent-path'));
end
"#,
    )
    .expect("write second test file with overlapping procedure names");
    let exact = execute_text_request(
        &mut session,
        r#"
        first = testsuite('selectionTests.m', 'ProcedureName', 'testAlpha');
        second = testsuite('otherSelectionTests.m', 'ProcedureName', 'testBeta');
        selected = [second first second];
        assert(isa(selected, 'matlab.unittest.TestSuite') && isequal(size(selected), [1 3]));
        column = [selected([]); second; first];
        assert(isa(column, 'matlab.unittest.TestSuite') && isequal(size(column), [2 1]));
        assert(strcmp(column(1).Name, second.Name) && strcmp(column(2).Name, first.Name));
        runner = testrunner('textoutput', LoggingLevel="Terse");
        ordered = run(runner, selected);
        assert(numel(ordered) == 3);
        assert(strcmp(ordered(1).Name, second.Name) && ordered(1).Passed);
        assert(strcmp(ordered(2).Name, first.Name) && ordered(2).Failed);
        assert(strcmp(ordered(3).Name, second.Name) && ordered(3).Passed);
        assert(isempty(run(runner, selected([]))), 'An empty suite must not run the current folder.');
        direct = otherSelectionTests();
        ranDirect = false;
        for k = 1:numel(direct)
            if strcmp(direct(k).ProcedureName, 'testBeta')
                one = run(testrunner('minimal'), direct(k));
                assert(isscalar(one) && one.Passed);
                ranDirect = true;
            end
        end
        assert(ranDirect, 'The saved functiontests factory must supply its selected test.');
        "#,
    )
    .expect("exec succeeds");
    assert!(exact.diagnostics.is_empty(), "{:?}", exact.diagnostics);
    let text: String = exact
        .streams
        .iter()
        .map(|entry| entry.text.as_str())
        .collect();
    assert_eq!(text.matches("exact-ordered-repeat").count(), 2, "{text:?}");
    assert!(!text.contains("UnexpectedSelection"), "{text:?}");
    let default_run = execute_text_request(
        &mut session,
        r#"
        chosen = testsuite('selectionTests.m', ProcedureName="testAlpha");
        direct = run(chosen);
        dotted = chosen.run();
        assert(direct.Failed && dotted.Failed && ~direct.Incomplete && ~dotted.Incomplete);
        assert(numel(direct.Details.DiagnosticRecord) > 0);
        assert(numel(direct.Details.DiagnosticRecord) == numel(dotted.Details.DiagnosticRecord));
        empty = chosen([]);
        assert(isempty(run(empty)) && isempty(empty.run()));
        "#,
    )
    .expect("execute the default suite methods");
    assert!(
        default_run.diagnostics.is_empty(),
        "{:?}",
        default_run.diagnostics
    );
    let report_path = tmp.path().join("selection-results.xml");
    std::fs::write(&report_path, "replace this report").expect("old report");
    std::fs::write(
        tmp.path().join("OrdinaryPluginMethod.m"),
        r#"classdef OrdinaryPluginMethod
    properties
        Bias = 5
    end
    methods
        function value = addPlugin(obj, amount)
            value = amount + obj.Bias;
        end
    end
end
"#,
    )
    .expect("write ordinary method with the same name");
    let junit = execute_text_request(
        &mut session,
        r#"
        import matlab.unittest.plugins.XMLPlugin
        suite = testsuite('selectionTests.m', 'ProcedureName', 'testAlpha');
        runner = testrunner("minimal");
        plugin = XMLPlugin.producingJUnitFormat('selection-results.xml', 'OutputDetail', 0);
        assert(isa(plugin, 'matlab.unittest.plugins.XMLPlugin'));
        ans = 73;
        runner.addPlugin(plugin)
        assert(ans == 73 && numel(runner.Plugins) == 1);
        secondRunner = testrunner("minimal");
        addPlugin(secondRunner, plugin)
        assert(ans == 73 && numel(secondRunner.Plugins) == 1);
        try
            unexpected = addPlugin(secondRunner, plugin);
            error('RunMat:Fixture:UnexpectedOutput', 'addPlugin unexpectedly returned a value');
        catch err
            assert(strcmp(err.identifier, 'RunMat:Testing:AddPluginOutputs'));
        end
        assert(numel(secondRunner.Plugins) == 1);
        results = runner.run(suite);
        assert(results.Failed && isempty(fieldnames(results.Details)));
        "#,
    )
    .expect("exec succeeds");
    assert!(junit.diagnostics.is_empty(), "{:?}", junit.diagnostics);
    assert!(junit.streams.iter().next().is_none());
    let tap = execute_text_request(
        &mut session,
        r#"
        reporter = testrunner("minimal");
        debuggerRunner = testrunner("minimal");
        debuggerRunner.addPlugin(matlab.unittest.plugins.StopOnFailuresPlugin());
        reporter.addPlugin(matlab.unittest.plugins.TAPPlugin.producingOriginalFormat());
        reporter.addPlugin(matlab.unittest.plugins.TAPPlugin.producingVersion13());
        outcome = reporter.run(suite);
        assert(outcome.Failed);
    "#,
    )
    .expect("produce TAP reports");
    assert!(tap.diagnostics.is_empty(), "{:?}", tap.diagnostics);
    let tap: String = tap
        .streams
        .iter()
        .map(|entry| entry.text.as_str())
        .collect();
    assert!(tap.starts_with("1..1\nnot ok 1 - "), "{tap}");
    assert!(tap.contains("TAP version 13\n1..1\nnot ok 1 - "), "{tap}");
    assert_eq!(tap.matches("testAlpha").count(), 2);
    let xml = std::fs::read_to_string(&report_path).expect("selected report");
    assert!(
        xml.starts_with("<?xml") && xml.contains("name=\"testAlpha\"") && xml.contains("<failure "),
        "{xml}"
    );
    assert!(
        !xml.contains("alpha-failed") && !xml.contains("replace this report"),
        "{xml}"
    );
    let ordinary = execute_text_request(
        &mut session,
        r#"
        receiver = OrdinaryPluginMethod();
        assert(isa(receiver, 'OrdinaryPluginMethod') && receiver.Bias == 5);
        receiver.addPlugin(41)
        assert(ans == 46);
        addPlugin(receiver, 44)
        assert(ans == 49);
        explicit = receiver.addPlugin(10);
        assert(explicit == 15);
        "#,
    )
    .expect("ordinary selected scalar methods still execute");
    assert!(
        ordinary.diagnostics.is_empty(),
        "{:?}",
        ordinary.diagnostics
    );
    #[cfg(all(feature = "jit", not(target_arch = "wasm32")))]
    {
        let mut native = RunMatSession::with_options(true, false).expect("native session");
        native.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
            generic_hot_threshold: 1,
            specialized_hot_threshold: u64::MAX,
            deterministic: true,
            ..Default::default()
        });
        native.use_generic_ready_route_for_testing();
        let registration = r#"
            plugin = matlab.unittest.plugins.XMLPlugin.producingJUnitFormat('native-results.xml');
            first = testrunner("minimal");
            second = testrunner("minimal");
            ans = 79;
            first.addPlugin(plugin)
            addPlugin(second, plugin)
            assert(ans == 79 && numel(first.Plugins) == 1 && numel(second.Plugins) == 1);
        "#;
        let mut used_native = false;
        for _ in 0..3 {
            let result = crate::execute_text_request_for_testing(&mut native, registration)
                .expect("qualify native plugin registration");
            assert!(result.error.is_none(), "{:?}", result.error);
            used_native |= result.used_jit;
        }
        assert!(
            used_native,
            "plugin statement qualification must reach generic native execution"
        );
    }
    let recorded = execute_text_request(
        &mut session,
        r#"
        suite = testsuite('selectionTests.m', 'ProcedureName', 'testAlpha');
        runner = testrunner('OutputDetail', 0);
        results = runner.run(suite);
        records = results.Details.DiagnosticRecord;
        assert(results.Failed);
        assert(numel(records) == 2);
        assert(isa(records, 'matlab.unittest.plugins.diagnosticrecord.DiagnosticRecord'));
        assert(isa(records(1), 'matlab.unittest.plugins.diagnosticrecord.LoggedDiagnosticRecord'));
        assert(strcmp(records(1).Event, 'DiagnosticLogged'));
        assert(strcmp(records(1).LoggedDiagnosticResult.DiagnosticText, 'record-this'));
        assert(numel(records(1).Stack) == 1, 'logged diagnostic should carry its exact source frame');
        assert(endsWith(records(1).Stack.file, 'selectionTests.m'));
        assert(records(1).Stack.line == 7);
        assert(isdatetime(records(1).Timestamp));
        loggedYear = year(records(1).Timestamp);
        assert(isa(records(2), 'matlab.unittest.plugins.diagnosticrecord.QualificationDiagnosticRecord'));
        assert(strcmp(records(2).Event, 'VerificationFailed'));
        assert(isa(records(2).EventScope, 'matlab.unittest.Scope'));
        assert(strcmp(records(2).TestDiagnosticResults.DiagnosticText, 'alpha-failed'));
        assert(contains(records(2).Report, 'Actual: 1'));
        assert(contains(records(2).Report, 'Expected: 2'));
        assert(contains(records(2).FrameworkDiagnosticResults.DiagnosticText, 'verifyEqual'));
        assert(numel(records(2).Stack) == 1, 'failed qualification should carry its exact source frame');
        assert(records(2).Stack.line == 11);
        extra = records(2).AdditionalDiagnosticResults;
        assert(numel(extra) == 4);
        assert(contains(extra(1).DiagnosticText, 'setup-callback-context'));
        assert(strcmp(extra(2).DiagnosticText, 'alpha-failure-context'));
        assert(strcmp(extra(3).DiagnosticText, 'alpha-second-context'));
        assert(contains(extra(4).DiagnosticText, 'alpha-callback-context'));
        logged = records.selectLogged();
        failures = selectFailed(records);
        assert(strcmp(logged.Event, 'DiagnosticLogged'));
        assert(strcmp(failures.Event, 'VerificationFailed'));
        loggedFunction = selectLogged(records);
        failedMethod = records.selectFailed();
        assert(strcmp(loggedFunction.Event, logged.Event));
        assert(strcmp(failedMethod.Event, failures.Event));
        assert(isempty(records.selectIncomplete()) && isempty(selectIncomplete(records)));
        passing = records.selectPassed();
        assert(isempty(passing) && isa(passing, ...
            'matlab.unittest.plugins.diagnosticrecord.QualificationDiagnosticRecord'));
        assert(isempty(selectPassed(records)) && isempty(selectFailed(passing)));
        assert(isa(testrunner('minimal'), 'matlab.unittest.TestRunner'));

        direct = runtests('selectionTests.m', ProcedureName='testAlpha', OutputDetail=0, ...
                         LoggingLevel=matlab.automation.Verbosity.None);
        kept = direct.Details.DiagnosticRecord;
        assert(direct.Failed && numel(kept) == 1);
        assert(strcmp(kept.Event, 'VerificationFailed'));
        assert(strcmp(kept.TestDiagnosticResults.DiagnosticText, 'alpha-failed'));

        suite = testsuite('selectionTests.m', 'ProcedureName', 'testZeta');
        faultResult = runner.run(suite);
        fault = faultResult.Details.DiagnosticRecord;
        assert(faultResult.Failed && faultResult.Incomplete);
        assert(strcmp(fault.Event, 'ExceptionThrown'));
        assert(strcmp(fault.Exception.identifier, 'RunMat:Fixture:OriginalError'));
        assert(strcmp(fault.Exception.message, 'original test exception'));
        incomplete = fault.selectIncomplete();
        assert(strcmp(incomplete.Event, 'ExceptionThrown'));
        assert(isa(fault.AdditionalDiagnosticResults, 'matlab.automation.diagnostics.DiagnosticResult'));
        extra = fault.AdditionalDiagnosticResults;
        assert(numel(extra) == 3);
        assert(contains(extra(1).DiagnosticText, 'setup-callback-context'));
        assert(strcmp(extra(2).DiagnosticText, 'uncaught-failure-context'));
        assert(contains(extra(3).DiagnosticText, 'uncaught-callback-context'));
        assert(~isempty(fault.Stack));
        assert(any([fault.Stack.line] > 0));

        suite = testsuite('selectionTests.m', 'ProcedureName', 'testSkip');
        filtered = runner.run(suite);
        skipped = filtered.Details.DiagnosticRecord;
        assert(~filtered.Failed && filtered.Incomplete);
        assert(strcmp(skipped.Event, 'AssumptionFailed'));
        assert(isempty(skipped.selectFailed()));
        assert(isscalar(skipped.AdditionalDiagnosticResults));
        assert(strcmp(skipped.AdditionalDiagnosticResults.DiagnosticText, 'assumption requested'));
        "#,
    )
    .expect("exec succeeds");
    assert!(
        recorded.diagnostics.is_empty(),
        "{:?}",
        recorded.diagnostics
    );
    assert!(recorded.streams.iter().next().is_none());
    let defaults = execute_text_request(
        &mut session,
        r#"
        import matlab.unittest.TestRunner
        suite = testsuite('selectionTests.m', ProcedureName='testAlpha');
        bare = testrunner;
        assert(isa(bare, 'matlab.unittest.TestRunner'));
        implicitResult = run(bare, suite);
        implicitRecords = implicitResult.Details.DiagnosticRecord;
        assert(implicitResult.Failed && ~implicitResult.Incomplete && numel(implicitRecords) == 2);
        assert(strcmp(implicitRecords(1).LoggedDiagnosticResult.DiagnosticText, 'record-this'));
        classRunner = TestRunner.withDefaultPlugins(OutputDetail=matlab.automation.Verbosity.None, ...
                                                     LoggingLevel="Detailed");
        explicitResult = classRunner.run(suite);
        explicitRecords = explicitResult.Details.DiagnosticRecord;
        assert(explicitResult.Failed && ~explicitResult.Incomplete && numel(explicitRecords) == 3);
        assert(strcmp(explicitRecords(2).LoggedDiagnosticResult.DiagnosticText, ...
                      'record-only-when-requested'));
        assert(strcmp(explicitRecords(3).Event, 'VerificationFailed'));
        "#,
    )
    .expect("execute the bare default and equivalent static factory");
    assert!(
        defaults.diagnostics.is_empty(),
        "{:?}",
        defaults.diagnostics
    );
    let visible: String = defaults
        .streams
        .iter()
        .map(|event| event.text.as_str())
        .collect();
    assert!(visible.contains("record-this"), "{visible:?}");
    assert!(
        !visible.contains("record-only-when-requested"),
        "{visible:?}"
    );
    #[cfg(not(target_arch = "wasm32"))]
    assert!(
        outcome_named_upsert_value(&recorded, "loggedYear").is_some_and(|year| match year {
            runmat_value::Value::Num(year) => *year > 2000.0,
            runmat_value::Value::Tensor(year) => year
                .materialize_f64()
                .first()
                .is_some_and(|year| *year > 2000.0),
            _ => false,
        })
    );
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn testrunner_captures_selected_figure_diagnostics_before_teardown() {
    let temp = tempfile::tempdir().expect("isolated artifact root");
    let source = temp.path().join("figureDiagnosticsTest.m");
    let artifacts = temp.path().join("artifacts");
    std::fs::create_dir(&artifacts).expect("writable artifact root");
    std::fs::write(
        &source,
        r#"function tests = figureDiagnosticsTest()
    tests = functiontests(localfunctions);
end

function testQualification(testCase)
    import matlab.unittest.diagnostics.FigureDiagnostic
    f = figure('Visible', 'off', 'Name', 'Selected artifact Figure');
    testCase.addTeardown(@close, f);
    defaults = FigureDiagnostic(f);
    assert(isequal(defaults.Formats, ["fig" "png"]), 'Default FigureDiagnostic Formats');
    assert(strcmp(defaults.Prefix, 'Figure_'), 'Default FigureDiagnostic Prefix');
    assert(isa(defaults.Figure, 'matlab.ui.Figure'), 'FigureDiagnostic retains its typed Figure');
    defaults.diagnose();
    assert(numel(defaults.Artifacts) == 2, 'Direct diagnose must publish the default FIG and PNG');
    d = FigureDiagnostic(f, Formats={'fig'}, Prefix="Selected_");
    assert(isempty(d.Artifacts), 'New diagnostic must not report artifacts before capture');
    testCase.log('Terse', d);
    first = d.Artifacts.Name;
    testCase.onFailure([d d]);
    testCase.verifyEqual(1, 2, d);
    assert(~strcmp(first, d.Artifacts.Name), 'On-failure callbacks must publish distinct artifacts');
    assert(contains(d.DiagnosticText, d.Artifacts.FullPath), 'Latest diagnostic must describe its saved path');
end

function testUncaught(testCase)
    f = uifigure('Visible', 'off');
    testCase.addTeardown(@close, f);
    d = matlab.unittest.diagnostics.FigureDiagnostic(f, 'Formats', 'fig', 'Prefix', 'Uncaught_');
    testCase.onFailure(d);
    error('RunMat:ArtifactFixture:Original', 'real original exception');
end
"#,
    )
    .expect("save real test source");
    let matlab_path = |path: &std::path::Path| path.to_str().unwrap().replace('\'', "''");
    let mut session = RunMatSession::with_options(false, false).expect("session");
    let outcome = execute_text_request(
        &mut session,
        &format!(
            r#"
suite = testsuite('{}', ProcedureName='testQualification');
runner = testrunner(OutputDetail=0);
runner.ArtifactsRootFolder = '{}';
results = runner.run(suite);
records = results.Details.DiagnosticRecord;
if ~results.Failed || results.Incomplete
    for k = 1:numel(records)
        disp(records(k).Report);
        if strcmp(records(k).Event, 'ExceptionThrown')
            disp(records(k).Exception.identifier);
            disp(records(k).Exception.message);
        end
    end
end
assert(results.Failed && ~results.Incomplete, 'Expected a completed verification failure in FigureDiagnostic suite');
assert(numel(records) == 2);
logged = records(1).LoggedDiagnosticResult.Artifacts;
user = records(2).TestDiagnosticResults.Artifacts;
additionalRecords = records(2).AdditionalDiagnosticResults;
assert(numel(additionalRecords) == 2);
additional = additionalRecords(1).Artifacts;
secondAdditional = additionalRecords(2).Artifacts;
assert(isa(user, 'matlab.automation.diagnostics.FileArtifact'));
assert(contains(records(2).TestDiagnosticResults.DiagnosticText, user.FullPath));
assert(strcmp(logged.Location, user.Location) && strcmp(user.Location, additional.Location));
assert(~strcmp(logged.Name, user.Name) && ~strcmp(user.Name, additional.Name));
assert(~strcmp(additional.Name, secondAdditional.Name));
assert(startsWith(user.Name, 'Selected_') && endsWith(user.Name, '.fig'));
suite = testsuite('{}', ProcedureName='testUncaught');
results = runner.run(suite);
assert(results.Failed && results.Incomplete);
record = results.Details.DiagnosticRecord;
assert(strcmp(record.Exception.identifier, 'RunMat:ArtifactFixture:Original'));
assert(strcmp(record.Exception.message, 'real original exception'));
uncaught = record.AdditionalDiagnosticResults.Artifacts;
assert(startsWith(uncaught.Name, 'Uncaught_') && ~strcmp(uncaught.Location, user.Location));
"#,
            matlab_path(&source),
            matlab_path(&artifacts),
            matlab_path(&source),
        ),
    )
    .expect("execute the native suite");
    let nested: Vec<_> = outcome
        .streams
        .iter()
        .map(|entry| entry.text.as_str())
        .collect();
    assert!(
        outcome.diagnostics.is_empty(),
        "{:?}; nested result: {nested:?}",
        outcome.diagnostics
    );
    let mut counts = std::fs::read_dir(&artifacts)
        .unwrap()
        .map(|folder| {
            std::fs::read_dir(folder.unwrap().path())
                .unwrap()
                .fold(0, |count, artifact| {
                    let artifact = artifact.unwrap().path();
                    let bytes = std::fs::read(&artifact).unwrap();
                    match artifact.extension().and_then(std::ffi::OsStr::to_str) {
                        Some("fig") => assert!(bytes.starts_with(b"RUNMAT-FIGURE-ARCHIVE-V2\n")),
                        Some("png") => assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n")),
                        other => panic!("unexpected figure artifact extension {other:?}"),
                    }
                    count + 1
                })
        })
        .collect::<Vec<_>>();
    counts.sort_unstable();
    assert_eq!(counts, [1, 6], "one directory per selected runner call");
}

#[test]
fn runtests_rejects_parallel_execution_option() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(&mut session, "results = runtests('UseParallel', true);")
        .expect("exec returns diagnostics");
    assert!(outcome.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RunMat:runtests:UnsupportedOption"
            && diagnostic.message.contains("UseParallel=true")
    }));
}

#[test]
fn dynamic_workspace_eval_error_does_not_commit_partial_mutations() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        seed = 5;
        try
            eval('partial = 1; error("RunMat:eval:boom", "boom");');
            err = "NOERR";
        catch e
            err = e.identifier;
        end
        after = seed + 1;
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "err",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:eval:boom"))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "after",
        &runmat_value::Value::Num(6.0)
    ));
    assert!(
        !outcome_has_upsert_name(&outcome, "partial"),
        "failed eval must not publish partially assigned workspace variables"
    );

    let outcome = execute_text_request(&mut session, "exist('partial')").expect("read workspace");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("exist result should be readable");
    assert_eq!(value.to_string(), "0");
}

#[test]
fn dynamic_workspace_evalin_base_and_assignin_update_base_workspace() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        assignin('base', 'base_x', 7);
        base_y = evalin('base', 'base_x + 1');
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "base_x",
        &runmat_value::Value::Num(7.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "base_y",
        &runmat_value::Value::Num(8.0)
    ));

    let outcome = execute_text_request(&mut session, "base_x + base_y").expect("read workspace");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("base workspace variables should persist");
    assert_eq!(value.to_string(), "15");
}

fn read_base_expression(session: &mut RunMatSession, expression: &str) -> String {
    execute_text_request(session, expression)
        .expect("read workspace")
        .flow
        .durable_workspace_value()
        .expect("base workspace value should be readable")
        .to_string()
}

#[test]
fn assignin_from_callback_inside_loop_is_seen_by_later_iterations() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        x = 1;
        acc = 0;
        seen = 0;
        v = rand(1, 8);
        for k = 1:3
            x = x + 1;
            y = v .* 2 + k;
            feval(@(value) assignin('base', 'x', value * 10), x);
            feval(@(value) assignin('base', 'seen', value), k);
            acc = acc + seen;
        end
    "#;
    execute_text_request(&mut session, source).expect("exec succeeds");
    assert_eq!(read_base_expression(&mut session, "x"), "2110");
    assert_eq!(read_base_expression(&mut session, "acc"), "6");
}

/// The statement right after `assignin('base', ...)` must read the new value,
/// whichever frame made the call: the script itself, a callback, or a
/// function. Each loop adds 1, 2 and 3, so a read that lags one statement
/// gives 3 (or 0) instead of 6.
#[test]
fn assignin_base_is_seen_by_the_very_next_statement() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        q = 0; direct = 0;
        for k = 1:3
            assignin('base', 'q', k);
            direct = direct + q;
        end
        q = 0; callback = 0;
        for k = 1:3
            feval(@(v) assignin('base', 'q', v), k);
            callback = callback + q;
        end
        q = 0; handle = 0; f = @(v) assignin('base', 'q', v);
        for k = 1:3
            f(k);
            handle = handle + q;
        end
        q = 0; fromfn = 0;
        for k = 1:3
            set_base_q(k);
            fromfn = fromfn + q;
        end
        q = 0; caller = 0;
        for k = 1:3
            set_caller_q(k);
            caller = caller + q;
        end
        q = 0; viaevalin = 0;
        for k = 1:3
            evalin('base', sprintf('q = %d;', k));
            viaevalin = viaevalin + q;
        end
        function set_base_q(v)
            assignin('base', 'q', v);
        end
        function set_caller_q(v)
            assignin('caller', 'q', v);
        end
    "#;
    execute_text_request(&mut session, source).expect("exec succeeds");
    for name in [
        "direct",
        "callback",
        "handle",
        "fromfn",
        "caller",
        "viaevalin",
    ] {
        assert_eq!(read_base_expression(&mut session, name), "6", "{name}");
    }
}

#[test]
fn assignin_base_from_timer_callback_is_seen_after_wait() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        q = 0; s = 0;
        for k = 1:3
            t = timer('TimerFcn', @(~, ~) assignin('base', 'q', k), 'StartDelay', 0);
            start(t);
            wait(t);
            s = s + q;
            delete(t);
        end
    "#;
    execute_text_request(&mut session, source).expect("exec succeeds");
    assert_eq!(read_base_expression(&mut session, "s"), "6");
}

#[test]
fn evalin_base_from_builtin_inside_loop_is_seen_by_the_next_statement() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        z = 0;
        t = 0;
        for k = 1:4
            w = k + 1;
            evalin('base', 'z = z + w;');
            t = t + z;
        end
    "#;
    execute_text_request(&mut session, source).expect("exec succeeds");
    assert_eq!(read_base_expression(&mut session, "z"), "14");
    assert_eq!(read_base_expression(&mut session, "t"), "30");
}

#[test]
fn dynamic_workspace_assignin_session_delta_preserves_all_integer_classes() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        assignin('base', 'ai_i8', int8([-128 127]));
        assignin('base', 'ai_i16', int16([-32768 32767]));
        assignin('base', 'ai_i32', int32([-2147483648 2147483647]));
        assignin('base', 'ai_i64', int64([-7 9]));
        assignin('base', 'ai_u8', uint8([0 255]));
        assignin('base', 'ai_u16', uint16([0 65535]));
        assignin('base', 'ai_u32', uint32([0 4294967295]));
        base = uint64(9007199254740992);
        assignin('base', 'ai_u64', base + uint64([1 2]));
    "#;
    let outcome = execute_text_request(&mut session, source).expect("assign exact integer values");
    for (name, expected) in [
        ("ai_i8", runmat_value::IntegerStorage::I8(vec![-128, 127])),
        (
            "ai_i16",
            runmat_value::IntegerStorage::I16(vec![-32768, 32767]),
        ),
        (
            "ai_i32",
            runmat_value::IntegerStorage::I32(vec![i32::MIN, i32::MAX]),
        ),
        ("ai_i64", runmat_value::IntegerStorage::I64(vec![-7, 9])),
        ("ai_u8", runmat_value::IntegerStorage::U8(vec![0, u8::MAX])),
        (
            "ai_u16",
            runmat_value::IntegerStorage::U16(vec![0, u16::MAX]),
        ),
        (
            "ai_u32",
            runmat_value::IntegerStorage::U32(vec![0, u32::MAX]),
        ),
        (
            "ai_u64",
            runmat_value::IntegerStorage::U64(vec![9_007_199_254_740_993, 9_007_199_254_740_994]),
        ),
    ] {
        assert!(
            matches!(
                outcome_named_upsert_value(&outcome, name),
                Some(runmat_value::Value::Tensor(tensor))
                    if tensor.integer_storage() == Some(&expected)
            ),
            "missing exact session upsert {name}={expected:?}"
        );
    }
}

#[test]
fn dynamic_workspace_evalin_caller_from_function_targets_script_workspace() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        outer_x = 5;
        y = helper();

        function out = helper()
            out = evalin('caller', 'outer_x + 2');
            assignin('caller', 'caller_z', 11);
        end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(7.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "caller_z",
        &runmat_value::Value::Num(11.0)
    ));

    let outcome = execute_text_request(&mut session, "caller_z + y").expect("read workspace");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("caller-assigned workspace variables should persist");
    assert_eq!(value.to_string(), "18");
}

#[test]
fn dynamic_workspace_evalin_caller_from_nested_function_targets_parent_function_workspace() {
    run_deep_semantic_test(|| {
        let mut session = RunMatSession::with_options(false, false).expect("session init");
        let source = r#"
            outer_y = outer();

            function y = outer()
                local_x = 6;
                y = nested();
                assert(nested_assigned == 14);
                y = y + eval('nested_assigned');

                function out = nested()
                    out = evalin('caller', 'local_x + 3');
                    assignin('caller', 'nested_assigned', 14);
                end
            end
        "#;
        let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
        assert!(outcome_has_named_upsert(
            &outcome,
            "outer_y",
            &runmat_value::Value::Num(23.0)
        ));
    });
}

#[test]
fn dynamic_workspace_evalin_base_and_assignin_base_work_from_path_source_function() {
    // The source files are real files; a test that installs another
    // filesystem provider must not run while they are read.
    let _filesystem = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let source_path = tmp.path().join("dynamic_workspace_path.m");
    std::fs::write(
        &source_path,
        r#"
        path_seed = 2;
        path_result = path_helper();

        function out = path_helper()
            assignin('base', 'path_base', 19);
            out = evalin('base', 'path_seed + path_base');
        end
    "#,
    )
    .expect("write dynamic workspace path source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute path source");
    assert!(outcome_has_named_upsert(
        &outcome,
        "path_base",
        &runmat_value::Value::Num(19.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "path_result",
        &runmat_value::Value::Num(21.0)
    ));
}

#[test]
fn dynamic_workspace_eval_preserves_source_context_in_path_source() {
    // The source files are real files; a test that installs another
    // filesystem provider must not run while they are read.
    let _filesystem = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let source_path = tmp.path().join("dynamic_workspace_mfilename.m");
    std::fs::write(
        &source_path,
        r#"
        eval_name = eval('mfilename()');
        eval_full = eval('mfilename("fullpath")');
        direct_full = mfilename("fullpath");
    "#,
    )
    .expect("write dynamic workspace mfilename source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute path source");
    assert!(
        outcome_has_named_upsert(
            &outcome,
            "eval_name",
            &mfilename_char("dynamic_workspace_mfilename")
        ),
        "eval should inherit the active file identity; outcome={outcome:?}"
    );

    let assert_named_path = |name: &str, expected: PathBuf| {
        let actual = outcome_named_upsert_value(&outcome, name)
            .and_then(|value| {
                if let runmat_value::Value::CharArray(text) = value {
                    text.row_string()
                } else {
                    None
                }
            })
            .unwrap_or_else(|| {
                panic!(
                    "expected {name} to contain a string path; upserts={:?}; diagnostics={:?}",
                    outcome.workspace_delta.upserts, outcome.diagnostics
                )
            });
        let expected = expected.to_string_lossy().to_string();
        assert_eq!(
            comparable_path_text(&actual),
            comparable_path_text(&expected),
            "expected {name} path {expected:?}, got {actual:?}; upserts={:?}; diagnostics={:?}",
            outcome.workspace_delta.upserts,
            outcome.diagnostics
        );
    };

    let expected_full = source_path.with_extension("");
    assert_named_path("eval_full", expected_full.clone());
    assert_named_path("direct_full", expected_full);
}

#[test]
fn dynamic_workspace_eval_resolves_active_registry_functions() {
    // The source files are real files; a test that installs another
    // filesystem provider must not run while they are read.
    let _filesystem = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let source_path = tmp.path().join("dynamic_workspace_registry.m");
    let private_dir = tmp.path().join("private");
    let package_dir = tmp.path().join("+pkg");
    std::fs::create_dir_all(&private_dir).expect("create private dir");
    std::fs::create_dir_all(&package_dir).expect("create package dir");
    std::fs::write(
        &source_path,
        r#"
        seed = 3;
        local_value = eval('local_helper(seed)');
        sibling_value = eval('sibling_helper(5)');
        private_value = eval('private_helper(7)');
        package_value = eval('pkg.package_helper(9)');

        function out = local_helper(x)
            out = x + 10;
        end
    "#,
    )
    .expect("write dynamic workspace registry source");
    std::fs::write(
        tmp.path().join("sibling_helper.m"),
        r#"
        function out = sibling_helper(x)
            eval('args = {x};');
            [out, original] = local_offset(x);
            assert(original == x && local_offset(args{:}) == out);
            eval('local_offset = [17 19];');
            assert(local_offset(2) == 19);
        end
        function [out, original] = local_offset(x)
            out = x + 20;
            original = x;
        end
        "#,
    )
    .expect("write sibling helper");
    std::fs::write(
        private_dir.join("private_helper.m"),
        "function out = private_helper(x)\n  out = x + 30;\nend\n",
    )
    .expect("write private helper");
    std::fs::write(
        package_dir.join("package_helper.m"),
        "function out = package_helper(x)\n  out = x + 40;\nend\n",
    )
    .expect("write package helper");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute path source");
    assert!(outcome_has_named_upsert(
        &outcome,
        "local_value",
        &runmat_value::Value::Num(13.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "sibling_value",
        &runmat_value::Value::Num(25.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "private_value",
        &runmat_value::Value::Num(37.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "package_value",
        &runmat_value::Value::Num(49.0)
    ));
}

#[test]
fn dynamic_workspace_eval_does_not_discover_files_outside_active_registry() {
    // The source files are real files; a test that installs another
    // filesystem provider must not run while they are read.
    let _filesystem = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let source_dir = tmp.path().join("src");
    let hidden_dir = tmp.path().join("hidden");
    std::fs::create_dir_all(&source_dir).expect("create source dir");
    std::fs::create_dir_all(&hidden_dir).expect("create hidden dir");
    let source_path = source_dir.join("dynamic_workspace_boundary.m");
    std::fs::write(
        &source_path,
        r#"
        try
            hidden_value = eval('hidden_helper(1)');
            err = "NOERR";
        catch e
            err = e.identifier;
        end
    "#,
    )
    .expect("write source");
    std::fs::write(
        hidden_dir.join("hidden_helper.m"),
        "function out = hidden_helper(x)\n  out = x + 1;\nend\n",
    )
    .expect("write hidden helper");
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "err",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:UndefinedFunction"
        ))
    ));
    assert!(
        !outcome_has_upsert_name(&outcome, "hidden_value"),
        "unregistered helper should not be discovered from eval text"
    );
}

#[test]
fn dynamic_workspace_execute_request_can_disable_dynamic_eval_host_policy() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = block_on(session.execute_request(abi::ExecutionRequest {
        source: abi::SourceInput::Text {
            name: "dynamic-eval-policy.m".into(),
            text: "eval('policy_x = 1');".to_string(),
        },
        compatibility: CompatMode::Matlab,
        host_policy: abi::HostExecutionPolicy {
            top_level_await: true,
            dynamic_eval: false,
        },
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: session.workspace_handle(),
    }))
    .result
    .expect("request should return an outcome with a policy diagnostic");
    assert_eq!(outcome.diagnostics.len(), 1);
    assert_eq!(outcome.diagnostics[0].code, "RunMat:DynamicEvalDisabled");
    assert!(
        !outcome_has_upsert_name(&outcome, "policy_x"),
        "disabled eval must not mutate the workspace"
    );
}

#[test]
fn dynamic_workspace_execute_request_dynamic_eval_policy_does_not_block_assignin() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = block_on(session.execute_request(abi::ExecutionRequest {
        source: abi::SourceInput::Text {
            name: "dynamic-eval-policy-assignin.m".into(),
            text: "assignin('base', 'policy_assign', 12);".to_string(),
        },
        compatibility: CompatMode::Matlab,
        host_policy: abi::HostExecutionPolicy {
            top_level_await: true,
            dynamic_eval: false,
        },
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: session.workspace_handle(),
    }))
    .result
    .expect("assignin should remain available");
    assert!(outcome.diagnostics.is_empty());
    assert!(outcome_has_named_upsert(
        &outcome,
        "policy_assign",
        &runmat_value::Value::Num(12.0)
    ));
}

#[test]
fn dynamic_workspace_evalin_invalid_selector_is_catchable() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        try
            evalin('workspace', '1');
            err = "BAD";
        catch e
            err = e.identifier;
        end
    "#;
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "err",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:DynamicWorkspaceSelector"
        ))
    ));
}

#[test]
fn run_executes_script_file_in_current_workspace() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        temp.path().join("worker.m"),
        r#"
        generated = local_double(seed);
        fresh.value = generated;
        fresh.other = seed;
        captured = evalc('disp(fresh.other)');
        assert(~isempty(captured));
        prior.added = fresh.value;
        items{1} = fresh.other;
        assert(prior.original == seed && prior.added == generated && items{1} == seed);

        function out = local_double(x)
            out = x * 2;
        end
    "#,
    )
    .expect("write worker script");
    let _cwd = push_cwd(temp.path());

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        r#"
        seed = 21;
        prior = struct('original', seed);
        run('worker');
        after_run = generated + 1;
        check_child();
        function check_child()
            seed = 8;
            prior = struct('original', seed);
            run('worker');
            assert(prior.original == 8 && prior.added == 16);
        end
    "#,
    )
    .expect("run script succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "generated",
        &runmat_value::Value::Num(42.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "after_run",
        &runmat_value::Value::Num(43.0)
    ));
}

#[test]
fn run_exposes_script_variables_to_following_call_syntax() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        temp.path().join("workspace_call_worker.m"),
        r#"
        generated = [11 22 33];
        sin = [5 8 13];
        rand = 9;
        f = @rand;
    "#,
    )
    .expect("write worker script");
    let _cwd = push_cwd(temp.path());

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        r#"
        run('workspace_call_worker');
        second_value = generated(2);
        shadowed_builtin_value = sin(2);
        builtin_fallback_value = cos(0);
        constant_fallback_value = pi;
        shadowed_bare_builtin_value = rand;
        bare_builtin_fallback_value = randn;
        loaded_function_handle_call = f();
        generated(1);
        after_standalone_call = 7;
    "#,
    )
    .expect("post-run call syntax succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "second_value",
        &runmat_value::Value::Num(22.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "shadowed_builtin_value",
        &runmat_value::Value::Num(8.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "builtin_fallback_value",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "constant_fallback_value",
        &runmat_value::Value::Num(std::f64::consts::PI)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "shadowed_bare_builtin_value",
        &runmat_value::Value::Num(9.0)
    ));
    assert!(matches!(
        outcome_named_upsert_value(&outcome, "bare_builtin_fallback_value"),
        Some(runmat_value::Value::Num(value)) if value.is_finite()
    ));
    assert!(matches!(
        outcome_named_upsert_value(&outcome, "loaded_function_handle_call"),
        Some(runmat_value::Value::Num(value)) if value.is_finite()
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "after_standalone_call",
        &runmat_value::Value::Num(7.0)
    ));
}

#[test]
fn run_script_variables_shadow_builtin_constants() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        temp.path().join("constant_worker.m"),
        r#"
        u = 17;
        save('values.mat','u');
        loaded = load('values.mat');
        assert(loaded.u == 17 && true && ~false && pi > 3);
        clear u;
        load('values.mat');
        assert(u == 17 && true && ~false && pi > 3);
        pi = 4;
        assert(pi == 4);
    "#,
    )
    .expect("write worker");
    let _cwd = push_cwd(temp.path());

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        r#"
        run('constant_worker');
        shadowed_constant_value = pi;
    "#,
    )
    .expect("post-run constant shadowing succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "shadowed_constant_value",
        &runmat_value::Value::Num(4.0)
    ));
}

#[test]
fn run_script_variables_shadow_imported_static_properties() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        temp.path().join("RunStaticShadowFixture.m"),
        r#"
classdef RunStaticShadowFixture
  properties(Static)
    runStaticShadowValue = 42
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        temp.path().join("static_worker.m"),
        "runStaticShadowValue = 9;\n",
    )
    .expect("write worker");
    std::fs::write(
        temp.path().join("main.m"),
        r#"
import RunStaticShadowFixture.*;
run('static_worker');
shadowed_static_value = runStaticShadowValue;
"#,
    )
    .expect("write main script");
    let _cwd = push_cwd(temp.path());

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = temp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("post-run static property shadowing succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "shadowed_static_value",
        &runmat_value::Value::Num(9.0)
    ));
}

#[test]
fn run_keeps_imported_static_property_fallback_after_external_visibility() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        temp.path().join("RunStaticFallbackFixture.m"),
        r#"
classdef RunStaticFallbackFixture
  properties(Static)
    runStaticFallbackValue = 42
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(temp.path().join("empty_worker.m"), "worker_marker = 1;\n")
        .expect("write worker");
    std::fs::write(
        temp.path().join("main.m"),
        r#"
import RunStaticFallbackFixture.*;
run('empty_worker');
fallback_static_value = runStaticFallbackValue;
"#,
    )
    .expect("write main script");
    let _cwd = push_cwd(temp.path());

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = temp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("post-run static property fallback succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "fallback_static_value",
        &runmat_value::Value::Num(42.0)
    ));
}

#[test]
fn run_replays_script_stdout_to_request_streams() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        temp.path().join("display_worker.m"),
        r#"
        disp('from run');
        display_worker_value = 4;
    "#,
    )
    .expect("write display worker");
    std::fs::write(
        temp.path().join("entry_worker.m"),
        "function entry_worker()\ndisp(local_value());\nend\nfunction y=local_value()\ny='from function';\nend\n",
    ).expect("write function worker");
    let _cwd = push_cwd(temp.path());

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        "run('display_worker'); run('entry_worker.m');",
    )
    .expect("run display worker");
    let stdout = outcome
        .streams
        .iter()
        .filter(|entry| entry.stream == ExecutionStreamKind::Stdout)
        .map(|entry| entry.text.as_str())
        .collect::<String>();
    assert_eq!(stdout, "from run\nfrom function\n");
    assert!(outcome_has_named_upsert(
        &outcome,
        "display_worker_value",
        &runmat_value::Value::Num(4.0)
    ));
}

#[test]
fn run_command_syntax_resolves_scripts_on_search_path() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    let scripts = temp.path().join("scripts");
    std::fs::create_dir_all(&scripts).expect("create scripts dir");
    std::fs::write(scripts.join("path_worker.m"), "path_value = 17;\n").expect("write path worker");
    let _cwd = push_cwd(temp.path());

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        r#"
        addpath('scripts');
        run path_worker
        path_after = path_value + 3;
        run('path_worker.m');
        path_after_string = path_value + 4;
    "#,
    )
    .expect("run command syntax succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "path_after",
        &runmat_value::Value::Num(20.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "path_after_string",
        &runmat_value::Value::Num(21.0)
    ));
}

#[test]
fn addpath_command_syntax_resolves_scripts_on_search_path() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    let source_dir = temp.path().join("SourceCode");
    std::fs::create_dir_all(&source_dir).expect("create source dir");
    std::fs::write(
        source_dir.join("path_worker.m"),
        "path_command_value = 29;\n",
    )
    .expect("write path worker");
    let _cwd = push_cwd(temp.path());
    let _path = push_path_state("");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        r#"
        addpath ./SourceCode
        run path_worker
        path_command_after = path_command_value + 2;
    "#,
    )
    .expect("addpath command syntax succeeds");

    assert!(outcome_has_named_upsert(
        &outcome,
        "path_command_after",
        &runmat_value::Value::Num(31.0)
    ));
}

#[test]
fn addpath_makes_function_callable_in_same_execution() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    let functions = temp.path().join("functions");
    std::fs::create_dir_all(&functions).expect("create functions dir");
    std::fs::write(
        functions.join("input.m"),
        "function v = input(varargin)\n v=42;\nend\n",
    )
    .expect("write prompt replacement");
    std::fs::write(
        functions.join("uiputfile.m"),
        "function [f,p] = uiputfile(varargin)\n f='picked.mat'; p='folder';\nend\n",
    )
    .expect("write dialog replacement");
    std::fs::write(
        functions.join("path_increment.m"),
        "function y = path_increment(x)\n  y = x + 1;\nend\n",
    )
    .expect("write function");
    std::fs::write(
        functions.join("Counter.m"),
        r#"
classdef Counter
    methods (Static)
        function y = next(x)
            y = Counter.increment(x);
        end
    end
    methods (Static, Access = private)
        function y = increment(x)
            y = x + Counter.step();
        end
        function y = step()
            y = 1;
        end
    end
end
"#,
    )
    .expect("write class");
    let _cwd = push_cwd(temp.path());
    let _path = push_path_state("");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        r#"addpath('functions');
        assert(input('answer')==42);
        [file,folder]=uiputfile('*.mat');
        assert(strcmp(file,'picked.mat') && strcmp(folder,'folder'));
        located = which('path_increment');
        y = path_increment(41);
        assert(Counter.next(41) == y && Counter.next(0) == 1);
        try
            bypass = Counter.step();
            denied = false;
        catch e
            denied = strcmp(e.identifier, 'RunMat:MethodPrivate');
        end"#,
    )
    .expect("path function call succeeds");

    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(42.0)
    ));
    let located = outcome_named_upsert_value(&outcome, "located")
        .and_then(|value| match value {
            runmat_value::Value::String(value) => value.as_str().map(str::to_owned),
            runmat_value::Value::CharArray(value) => value.row_string(),
            _ => None,
        })
        .expect("which result");
    assert!(located.ends_with("path_increment.m"));
    assert!(outcome_has_named_upsert(
        &outcome,
        "denied",
        &runmat_value::Value::Bool(true)
    ));
}

#[test]
fn bare_name_resolves_against_path_and_folder_when_the_statement_runs() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    for folder in ["on_path", "sub"] {
        std::fs::create_dir_all(temp.path().join(folder)).expect("create folder");
    }
    std::fs::write(
        temp.path().join("on_path").join("bare_path_fn.m"),
        "function y = bare_path_fn()\n  y = 41;\nend\n",
    )
    .expect("write path function");
    std::fs::write(
        temp.path().join("sub").join("bare_cd_fn.m"),
        "function y = bare_cd_fn()\n  y = 42;\nend\n",
    )
    .expect("write folder function");
    let _cwd = push_cwd(temp.path());
    let _path = push_path_state("");

    // MATLAB resolves `bare_path_fn` and `bare_cd_fn` when each statement
    // runs, after addpath and cd change the search; neither is visible when
    // the script compiles.
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        "addpath('on_path'); a = bare_path_fn; cd('sub'); b = bare_cd_fn; cd('..'); \
         try, c = bare_name_nowhere; catch err, id = err.identifier; msg = err.message; end",
    )
    .expect("bare names resolve at run time");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(41.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(42.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "id",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "MATLAB:UndefinedFunction"
        ))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "msg",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "Unrecognized function or variable 'bare_name_nowhere'."
        ))
    ));
}

#[test]
fn same_folder_pcode_function_runs_by_bare_name_before_its_m_file() {
    use runmat_runtime::builtins::io::repl_fs::pcode::{encode_pcode_source, PcodeAlgorithm};
    let temp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        temp.path().join("pcode_only_fn.p"),
        encode_pcode_source(
            "function y = pcode_only_fn()\n  y = 5;\nend\n",
            "pcode_only_fn.m",
            PcodeAlgorithm::R2022a,
        ),
    )
    .expect("write p-code");
    std::fs::write(
        temp.path().join("both_fn.m"),
        "function y = both_fn()\n  y = 1;\nend\n",
    )
    .expect("write m file");
    std::fs::write(
        temp.path().join("both_fn.p"),
        encode_pcode_source(
            "function y = both_fn()\n  y = 2;\nend\n",
            "both_fn.m",
            PcodeAlgorithm::R2022a,
        ),
    )
    .expect("write p-code twin");
    let main = temp.path().join("main.m");
    std::fs::write(&main, "a = pcode_only_fn;\nb = both_fn;\n").expect("write script");
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_path_request(&mut session, main.to_string_lossy().as_ref())
        .expect("same-folder p-code functions run by bare name");
    assert!(outcome_has_named_upsert(
        &outcome,
        "a",
        &runmat_value::Value::Num(5.0)
    ));
    // MATLAB runs name.p before name.m in the same folder.
    assert!(outcome_has_named_upsert(
        &outcome,
        "b",
        &runmat_value::Value::Num(2.0)
    ));
}

#[test]
fn addpath_persists_for_later_repl_executions() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    let functions = temp.path().join("functions");
    std::fs::create_dir_all(&functions).expect("create functions dir");
    std::fs::write(
        functions.join("later_increment.m"),
        "function y = later_increment(x)\n  y = x + 2;\nend\n",
    )
    .expect("write function");
    let _cwd = push_cwd(temp.path());
    let _path = push_path_state("");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(&mut session, "addpath('functions');").expect("add path");
    let outcome =
        execute_text_request(&mut session, "y = later_increment(40);").expect("call function");

    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(42.0)
    ));
}

#[test]
fn path_function_resolution_supports_feval_and_function_handles() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    let functions = temp.path().join("functions");
    std::fs::create_dir_all(&functions).expect("create functions dir");
    std::fs::write(
        functions.join("path_pair.m"),
        "function [a, b] = path_pair(x)\n  a = x + 1;\n  b = x + 2;\nend\n",
    )
    .expect("write function");
    let _cwd = push_cwd(temp.path());
    let _path = push_path_state("");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        "addpath('functions'); [a, b] = feval('path_pair', 40); f = @path_pair; [c, d] = f(40);",
    )
    .expect("dynamic invocation forms succeed");

    for (name, expected) in [("a", 41.0), ("b", 42.0), ("c", 41.0), ("d", 42.0)] {
        assert!(
            outcome_has_named_upsert(&outcome, name, &runmat_value::Value::Num(expected)),
            "{name} did not equal {expected}; outcome={outcome:?}"
        );
    }
}

#[test]
fn genpath_package_private_and_callback_resolution_share_the_runtime_path() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    let root = temp.path().join("root");
    let nested = root.join("nested");
    let package = root.join("+tools");
    let private = root.join("private");
    for directory in [&nested, &package, &private] {
        std::fs::create_dir_all(directory).expect("create source directory");
    }
    std::fs::write(
        nested.join("callback_increment.m"),
        "function y = callback_increment(x)\n  y = x + 1;\nend\n",
    )
    .expect("write callback function");
    std::fs::write(
        package.join("package_value.m"),
        "function y = package_value()\n  y = 20;\nend\n",
    )
    .expect("write package function");
    std::fs::write(
        root.join("private_entry.m"),
        "function y = private_entry(x)\n  y = private_increment(x);\nend\n",
    )
    .expect("write private entry");
    std::fs::write(
        private.join("private_increment.m"),
        "function y = private_increment(x)\n  y = x + 10;\nend\n",
    )
    .expect("write private function");
    let _cwd = push_cwd(temp.path());
    let _path = push_path_state("");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(&mut session, "addpath(genpath('root'));").expect("add generated path");
    for (source, name, expected) in [
        ("a = tools.package_value();", "a", 20.0),
        ("b = private_entry(12);", "b", 22.0),
        (
            "values = arrayfun(@callback_increment, [1, 2, 3]); c = values(3);",
            "c",
            4.0,
        ),
    ] {
        let outcome =
            execute_text_request(&mut session, source).expect("runtime path invocation succeeds");
        assert!(
            outcome_has_named_upsert(&outcome, name, &runmat_value::Value::Num(expected)),
            "{name} did not equal {expected}; outcome={outcome:?}"
        );
    }
}

#[test]
fn path_precedence_and_rmpath_reselect_callable_source() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    for (directory, value) in [("first", 1), ("second", 2)] {
        let path = temp.path().join(directory);
        std::fs::create_dir_all(&path).expect("create function directory");
        std::fs::write(
            path.join("selected_value.m"),
            format!("function y = selected_value()\n  y = {value};\nend\n"),
        )
        .expect("write selected function");
    }
    let _cwd = push_cwd(temp.path());
    let _path = push_path_state("");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        concat!(
            "addpath('first'); addpath('second'); ",
            "before = selected_value(); ",
            "rmpath('second'); after = selected_value();"
        ),
    )
    .expect("path reselection succeeds");

    assert!(outcome_has_named_upsert(
        &outcome,
        "before",
        &runmat_value::Value::Num(2.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "after",
        &runmat_value::Value::Num(1.0)
    ));
}

#[test]
fn path_function_cache_recompiles_changed_source() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    let functions = temp.path().join("functions");
    std::fs::create_dir_all(&functions).expect("create functions dir");
    let source = functions.join("changing_value.m");
    std::fs::write(&source, "function y = changing_value()\n  y = 1;\nend\n")
        .expect("write function");
    let _cwd = push_cwd(temp.path());
    let _path = push_path_state("");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(&mut session, "addpath('functions'); y = changing_value();")
        .expect("initial call");
    std::fs::write(&source, "function y = changing_value()\n  y = 2;\nend\n")
        .expect("update function");
    let outcome =
        execute_text_request(&mut session, "y = changing_value();").expect("updated call");

    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(2.0)
    ));
}

#[test]
fn rehash_path_invalidates_session_source_cache_without_clearing_workspace() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    let functions = temp.path().join("functions");
    std::fs::create_dir_all(&functions).expect("create functions dir");
    let source = functions.join("changing_value.m");
    std::fs::write(&source, "function y = changing_value()\n  y = 1;\nend\n")
        .expect("initial function");
    let _cwd = push_cwd(temp.path());
    let _path = push_path_state("");
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "addpath('functions'); kept = 9; y = changing_value();",
    )
    .expect("populate source cache");
    assert_eq!(session.cached_source_count(), 1);
    let before = session
        .runtime_context()
        .search_path()
        .expect("session search path")
        .generation();
    std::fs::write(&source, "function y = changing_value()\n  y = 2;\nend\n")
        .expect("updated function");
    execute_text_request(&mut session, "rehash('path');").expect("refresh source cache");
    assert_eq!(session.cached_source_count(), 0);
    let outcome = execute_text_request(&mut session, "y = changing_value();")
        .expect("call updated function after refresh");
    assert_eq!(session.cached_source_count(), 1);
    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(2.0)
    ));
    assert_eq!(
        session
            .runtime_context()
            .search_path()
            .expect("session search path")
            .generation(),
        before + 1,
    );
    let outcome = execute_text_request(&mut session, "kept_out = kept;")
        .expect("rehash must not clear workspace values");
    assert!(outcome_has_named_upsert(
        &outcome,
        "kept_out",
        &runmat_value::Value::Num(9.0)
    ));

    let first = temp.path().join("priority");
    std::fs::create_dir(&first).unwrap();
    std::fs::write(
        functions.join("caller_value.m"),
        "function y = caller_value()\ny = changing_value();\nend\n",
    )
    .unwrap();
    std::fs::write(
        first.join("changing_value.m"),
        "function y = changing_value()\ny = 7;\nend\n",
    )
    .unwrap();
    for command in [
        "rehash('path'); assert(caller_value() == 2);",
        "addpath('priority'); rehash('path'); assert(caller_value() == 7);",
        "rmpath('priority'); rehash('path'); assert(caller_value() == 2);",
    ] {
        execute_text_request(&mut session, command)
            .expect("follow the active path through a caller");
    }
}

#[test]
fn path_function_cache_recompiles_changed_project_companion() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    let sources = temp.path().join("src");
    std::fs::create_dir_all(&sources).expect("create source directory");
    std::fs::write(
        temp.path().join("runmat.toml"),
        r#"
[package]
name = "cache-revision"

[sources]
roots = ["src"]
"#,
    )
    .expect("write manifest");
    std::fs::write(
        sources.join("changing_value.m"),
        "function y = changing_value()\n  assert(isempty(str2num('unknown_dimension')));\n  [bad, ok] = str2num('max'); assert(isempty(bad) && ~ok);\n  y = helper_value() + str2num('2+3');\nend\n",
    )
    .expect("write function");
    let draft = sources.join("unrelated_draft.m");
    std::fs::write(&draft, "function y = unrelated_draft()\n  y = ;\nend\n")
        .expect("write malformed draft");
    let helper = sources.join("helper_value.m");
    std::fs::write(&helper, "function y = helper_value()\n  y = 1;\nend\n").expect("write helper");
    let _cwd = push_cwd(temp.path());
    let _path = push_path_state("");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let first = execute_text_request(&mut session, "addpath('src'); y = changing_value();")
        .expect("unreferenced draft must not block project startup");
    assert!(outcome_has_named_upsert(
        &first,
        "y",
        &runmat_value::Value::Num(6.0)
    ));
    let prepared = session.cached_source_count();
    assert!(prepared > 0);
    std::fs::write(&draft, "function y = unrelated_draft()\n  y = ( ;\nend\n").expect("edit draft");
    let repeat = execute_text_request(&mut session, "z = changing_value();").expect("repeat call");
    assert!(outcome_has_named_upsert(
        &repeat,
        "z",
        &runmat_value::Value::Num(6.0)
    ));
    assert_eq!(session.cached_source_count(), prepared);
    std::fs::write(&helper, "function y = helper_value()\n  y = 2;\nend\n").expect("update helper");
    let outcome =
        execute_text_request(&mut session, "y = changing_value();").expect("updated call");

    assert!(outcome_has_named_upsert(
        &outcome,
        "y",
        &runmat_value::Value::Num(7.0)
    ));
}

#[test]
fn addpath_state_is_isolated_between_sessions() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    let first = temp.path().join("first");
    let second = temp.path().join("second");
    std::fs::create_dir_all(&first).expect("create first dir");
    std::fs::create_dir_all(&second).expect("create second dir");
    std::fs::write(
        first.join("session_value.m"),
        "function y = session_value()\n  y = 1;\nend\n",
    )
    .expect("write first function");
    std::fs::write(
        second.join("session_value.m"),
        "function y = session_value()\n  y = 2;\nend\n",
    )
    .expect("write second function");
    let _cwd = push_cwd(temp.path());
    let _path = push_path_state("");

    let mut first_session = RunMatSession::with_options(false, false).expect("first session");
    let mut second_session = RunMatSession::with_options(false, false).expect("second session");
    execute_text_request(&mut first_session, "addpath('first');").expect("first path");
    execute_text_request(&mut second_session, "addpath('second');").expect("second path");
    let first_outcome =
        execute_text_request(&mut first_session, "y = session_value();").expect("first call");
    let second_outcome =
        execute_text_request(&mut second_session, "y = session_value();").expect("second call");

    assert!(outcome_has_named_upsert(
        &first_outcome,
        "y",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &second_outcome,
        "y",
        &runmat_value::Value::Num(2.0)
    ));
}

#[test]
fn filesystem_command_syntax_executes_path_word_builtins() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(temp.path().join("seed.txt"), "provider text").expect("write seed file");
    let _cwd = push_cwd(temp.path());

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        r#"
        mkdir ./workspace
        cd ./workspace
        cd ..
        copyfile ./seed.txt ./workspace/copied.txt
        movefile ./workspace/copied.txt ./workspace/moved.txt
        dir ./workspace
        ls ./workspace
        delete ./workspace/moved.txt
        rmdir ./workspace
        filesystem_command_after = 42;
    "#,
    )
    .expect("filesystem command syntax succeeds");

    assert!(outcome_has_named_upsert(
        &outcome,
        "filesystem_command_after",
        &runmat_value::Value::Num(42.0)
    ));
    assert!(
        !temp.path().join("workspace").exists(),
        "rmdir command syntax should remove the workspace directory"
    );
}

#[test]
fn run_preserves_script_source_context() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    let source_path = temp.path().join("context_worker.m");
    std::fs::write(
        &source_path,
        r#"
        run_name = mfilename();
        run_full = mfilename("fullpath");
    "#,
    )
    .expect("write context worker");
    let _cwd = push_cwd(temp.path());

    std::fs::write(
        temp.path().join("caller.m"),
        "a=7; increment; assert(a==8); outer(); assert(a==8);",
    )
    .unwrap();
    std::fs::write(
        temp.path().join("outer.m"),
        "function outer()\na=1; increment; assert(a==2); run('increment'); assert(a==3);\nend",
    )
    .unwrap();
    std::fs::write(temp.path().join("increment.m"), "a=a+1;").unwrap();
    let mut caller = RunMatSession::with_options(false, false).unwrap();
    execute_path_request(&mut caller, "caller.m")
        .expect("bare scripts update only the calling workspace");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome =
        execute_text_request(&mut session, "run('context_worker');").expect("run context worker");
    assert!(outcome_has_named_upsert(
        &outcome,
        "run_name",
        &mfilename_char("context_worker")
    ));

    let actual = outcome_named_upsert_value(&outcome, "run_full")
        .and_then(|value| {
            if let runmat_value::Value::CharArray(text) = value {
                text.row_string()
            } else {
                None
            }
        })
        .expect("run_full string upsert");
    let expected = std::fs::canonicalize(&source_path)
        .unwrap_or_else(|_| source_path.clone())
        .with_extension("")
        .to_string_lossy()
        .to_string();
    assert_eq!(
        comparable_path_text(&actual),
        comparable_path_text(&expected),
        "run_full should point at the executed script"
    );
}

#[test]
fn run_error_commits_script_mutations_before_the_error() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        temp.path().join("failing_worker.m"),
        r#"
        partial_run_value = 99;
        error("RunMat:run:testBoom", "boom");
    "#,
    )
    .expect("write failing worker");
    let _cwd = push_cwd(temp.path());

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        r#"
        try
            run('failing_worker');
            run_err = "NOERR";
        catch e
            run_err = e.identifier;
        end
        after_failure = 5;
    "#,
    )
    .expect("run failure should be catchable");
    assert!(outcome_has_named_upsert(
        &outcome,
        "run_err",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:run:testBoom"))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "after_failure",
        &runmat_value::Value::Num(5.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "partial_run_value",
        &runmat_value::Value::Num(99.0)
    ));
}

#[test]
fn top_level_error_preserves_prior_base_workspace_assignment() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        "published_before_error = 73; error('RunMat:test:boom', 'boom');",
    )
    .expect("runtime failure is reported in the execution outcome");

    assert!(outcome
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RunMat:test:boom"));
    assert_eq!(
        session
            .get_variables()
            .unwrap()
            .get("published_before_error"),
        Some(&runmat_value::Value::Num(73.0))
    );
    assert!(outcome_has_named_upsert(
        &outcome,
        "published_before_error",
        &runmat_value::Value::Num(73.0)
    ));
}

#[test]
fn workspace_delta_includes_assignments_published_at_intermediate_effect_safepoints() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(&mut session, "before_effect = 1; who; after_effect = 2;")
        .expect("workspace reads should not hide earlier assignments from the result delta");

    assert!(outcome_has_named_upsert(
        &outcome,
        "before_effect",
        &runmat_value::Value::Num(1.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "after_effect",
        &runmat_value::Value::Num(2.0)
    ));
}

#[test]
fn run_missing_file_and_output_errors_are_catchable() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(temp.path().join("ok_worker.m"), "ok_value = 1;\n").expect("write worker");
    std::fs::write(temp.path().join("empty_worker.m"), "% no assignments\n")
        .expect("write empty worker");
    let _cwd = push_cwd(temp.path());

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        r#"
        try
            run('missing_worker');
            missing_err = "NOERR";
        catch e
            missing_err = e.identifier;
        end

        try
            output_value = run('ok_worker');
            output_err = "NOERR";
        catch e
            output_err = e.identifier;
        end

        try
            run('empty_worker');
            missing_after_run_value = missing_after_run;
            missing_after_run_err = "NOERR";
        catch e
            missing_after_run_err = e.identifier;
        end
    "#,
    )
    .expect("run errors should be catchable");
    assert!(outcome_has_named_upsert(
        &outcome,
        "missing_err",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:run:FileNotFound"
        ))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "output_err",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "RunMat:run:TooManyOutputs"
        ))
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "missing_after_run_err",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
            "MATLAB:UndefinedFunction"
        ))
    ));
    assert!(
        !outcome_has_upsert_name(&outcome, "ok_value"),
        "run with requested output must fail before executing the target script"
    );
}

#[test]
fn run_respects_dynamic_eval_host_policy() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        temp.path().join("policy_worker.m"),
        "policy_run_value = 12;\n",
    )
    .expect("write worker");
    let _cwd = push_cwd(temp.path());

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = block_on(session.execute_request(abi::ExecutionRequest {
        source: abi::SourceInput::Text {
            name: "run-policy.m".into(),
            text: "run('policy_worker');".to_string(),
        },
        compatibility: CompatMode::Matlab,
        host_policy: abi::HostExecutionPolicy {
            top_level_await: true,
            dynamic_eval: false,
        },
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: session.workspace_handle(),
    }))
    .result
    .expect("request should return an outcome with a policy diagnostic");
    assert_eq!(outcome.diagnostics.len(), 1);
    assert_eq!(outcome.diagnostics[0].code, "RunMat:DynamicEvalDisabled");
    assert!(
        !outcome_has_upsert_name(&outcome, "policy_run_value"),
        "disabled dynamic execution must not run script files"
    );
}

#[test]
fn char_literal_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let prepared = session
        .compile_input("w = 'hello';")
        .expect("compile char literal assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "char literal assignment should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, "w = 'hello';").expect("exec succeeds");
    assert!(outcome.flow.is_no_value());
    assert_eq!(outcome.type_info, Some("1x5 char array".to_string()));
}

#[test]
fn direct_display_builtins_use_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let prepared = session
        .compile_input("disp('alpha')")
        .expect("compile disp call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "disp should compile through semantic HIR/MIR/VM"
    );
    let outcome = execute_text_request(&mut session, "disp('alpha')").expect("exec disp");
    let stdout = outcome
        .streams
        .iter()
        .filter(|entry| entry.stream == ExecutionStreamKind::Stdout)
        .map(|entry| entry.text.as_str())
        .collect::<String>();
    assert_eq!(stdout, "alpha\n");

    let prepared = session
        .compile_input("fprintf('foo')")
        .expect("compile fprintf call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "fprintf should compile through semantic HIR/MIR/VM"
    );
    let outcome = execute_text_request(&mut session, "fprintf('foo')").expect("exec fprintf");
    let stdout = outcome
        .streams
        .iter()
        .filter(|entry| entry.stream == ExecutionStreamKind::Stdout)
        .map(|entry| entry.text.as_str())
        .collect::<String>();
    assert_eq!(stdout, "foo");
}

#[test]
fn diary_logs_command_window_output_to_file_provider() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    let _cwd = push_cwd(temp.path());
    runmat_runtime::console::set_diary_enabled(false);

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "diary runmat_session.log; disp('diary-line'); diary off;",
    )
    .expect("diary request succeeds");

    let text = std::fs::read_to_string(temp.path().join("runmat_session.log")).expect("read diary");
    assert!(text.contains("diary-line\n"), "diary text was {text:?}");
    assert!(!runmat_runtime::console::diary_enabled());
}

#[test]
fn diary_state_is_isolated_between_sessions() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    let _cwd = push_cwd(temp.path());

    let mut session_a = RunMatSession::with_options(false, false).expect("session init");
    let mut session_b = RunMatSession::with_options(false, false).expect("session init");

    execute_text_request(&mut session_a, "diary session_a.log; disp('from-a-1');")
        .expect("session a starts diary");
    execute_text_request(&mut session_b, "disp('from-b');").expect("session b writes stdout");
    execute_text_request(&mut session_a, "disp('from-a-2'); diary off;")
        .expect("session a stops diary");

    let text = std::fs::read_to_string(temp.path().join("session_a.log")).expect("read diary");
    assert!(text.contains("from-a-1\n"), "diary text was {text:?}");
    assert!(text.contains("from-a-2\n"), "diary text was {text:?}");
    assert!(!text.contains("from-b"), "diary text was {text:?}");
}

#[test]
fn diary_rejects_explicit_outputs() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    let _cwd = push_cwd(temp.path());
    runmat_runtime::console::set_diary_enabled(false);

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(&mut session, "out = diary('session.log');")
        .expect("exec returns diagnostics");
    assert!(outcome.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RunMat:diary:TooManyOutputs"
            && diagnostic.message.contains("expected no output arguments")
    }));
}

#[test]
fn simple_builtin_call_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let prepared = session.compile_input("sin(0)").expect("compile sin call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "simple builtin call should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, "sin(0)").expect("exec sin");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("sin should return a value");
    assert_eq!(value.to_string(), "0");
}

#[test]
fn null_row_reduction_builtin_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [1 2 3; 2 4 6]; Z = null(A, 'r');";
    let prepared = session.compile_input(source).expect("compile null call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "null should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    let expected = runmat_value::Value::Tensor(
        runmat_value::Tensor::new(vec![-2.0, 1.0, 0.0, -3.0, 0.0, 1.0], vec![3, 2])
            .expect("expected null basis"),
    );
    assert!(outcome_has_named_upsert(&outcome, "Z", &expected));
}

#[test]
fn multi_assign_deal_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let prepared = session
        .compile_input("[a, b] = deal(1, 2)")
        .expect("compile multi-assign");
    assert!(
        prepared.bytecode.layout.is_some(),
        "multi-assign should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, "[a, b] = deal(1, 2)").expect("exec succeeds");
    let stdout = outcome
        .streams
        .iter()
        .filter(|entry| entry.stream == ExecutionStreamKind::Stdout)
        .map(|entry| entry.text.trim().to_string())
        .collect::<Vec<_>>();
    assert_eq!(stdout, vec!["a = 1", "b = 2"]);
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "1"
    }));
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "b")
            && upsert.value.to_string() == "2"
    }));
}

#[test]
fn elementwise_logical_ops_use_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "a = 1 & 0; b = 1 | 0; c = ~0;";
    let prepared = session
        .compile_input(source)
        .expect("compile elementwise logical ops");
    assert!(
        prepared.bytecode.layout.is_some(),
        "elementwise logical ops should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::LogicalAnd)),
        "elementwise and should lower to typed logical bytecode"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::LogicalOr)),
        "elementwise or should lower to typed logical bytecode"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::LogicalNot)),
        "logical not should lower to typed logical bytecode"
    );
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CallBuiltinMulti(name, _, _)
                if matches!(name.as_str(), "and" | "or" | "not")
        )),
        "semantic logical ops should not lower through string-keyed builtin calls"
    );
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "0"
    }));
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "b")
            && upsert.value.to_string() == "1"
    }));
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "c")
            && upsert.value.to_string() == "1"
    }));
}

#[test]
fn short_circuit_logical_ops_use_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "a = 0 && 1; b = 1 || 0;";
    let prepared = session
        .compile_input(source)
        .expect("compile short-circuit logical ops");
    assert!(
        prepared.bytecode.layout.is_some(),
        "short-circuit logical ops should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "0"
    }));
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "b")
            && upsert.value.to_string() == "1"
    }));
}

#[test]
fn metaclass_literal_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source =
        "c = ?handle; lookup = meta.class.fromName('handle'); assert(strcmp(lookup.Name,c.Name));";
    let prepared = session
        .compile_input(source)
        .expect("compile metaclass literal");
    assert!(
        prepared.bytecode.layout.is_some(),
        "metaclass literals should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "c",
        &runmat_value::Value::ClassRef("handle".into())
    ));

    // `?Name` is a meta.class value with MATLAB's meta.class properties.
    let outcome = execute_text_request(
        &mut session,
        "k = class(?handle); n = c.Name; h = c.HandleCompatible; e = c.Enumeration;",
    )
    .expect("meta.class properties");
    for (name, expected) in [
        ("k", mfilename_char("meta.class")),
        ("n", mfilename_char("handle")),
        ("h", runmat_value::Value::Bool(true)),
        ("e", runmat_value::Value::Bool(false)),
    ] {
        assert!(
            outcome_has_named_upsert(&outcome, name, &expected),
            "{name} should be {expected:?}"
        );
    }

    // MATLAB answers an empty meta.class array for a name that is not a class.
    let outcome = execute_text_request(
        &mut session,
        "u = ?NoSuchMetaClassLiteral; ue = isempty(u) && isempty(meta.class.fromName('NoSuchMetaClassLiteral')); uk = class(u); us = size(u);",
    )
    .expect("unknown class literal");
    assert!(outcome_has_named_upsert(
        &outcome,
        "ue",
        &runmat_value::Value::Bool(true)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "uk",
        &mfilename_char("meta.class")
    ));
}

#[test]
fn metaclass_list_properties_describe_sibling_classdef_members() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("MetaShape.m"),
        r#"
classdef MetaShape < handle
  properties
    Width = 2
  end
  properties (SetAccess = private)
    Height
  end
  events
    Resized
  end
  methods
    function area = computeArea(obj)
      area = obj.Width;
    end
  end
end
"#,
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        concat!(
            "byName = meta.class.fromName('MetaShape'); assert(strcmp(byName.SuperclassList.Name,'handle')); s = MetaShape(); mc = metaclass(s);\n",
            "p = mc.PropertyList; pk = class(p); np = numel(p);\n",
            "names = strjoin(sort({p.Name}), ',');\n",
            "w = p(strcmp({p.Name}, 'Width'));\n",
            "wd = w.HasDefault; wv = w.DefaultValue; wc = w.DefiningClass.Name;\n",
            "h = p(strcmp({p.Name}, 'Height')); hs = h.SetAccess;\n",
            "m = mc.MethodList; mk = class(m);\n",
            "hasArea = any(strcmp({m.Name}, 'computeArea'));\n",
            "e = mc.EventList; ek = class(e); en = e(1).Name;\n",
            "sup = mc.SuperclassList; sn = sup.Name; assert(strcmp(mc.SuperclassList(1).Name,sn));\n",
            "em = mc.EnumerationMemberList; ee = isempty(em);\n",
        ),
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    for (name, expected) in [
        ("pk", mfilename_char("meta.property")),
        ("np", runmat_value::Value::Num(2.0)),
        ("names", mfilename_char("Height,Width")),
        ("wd", runmat_value::Value::Bool(true)),
        ("wv", runmat_value::Value::Num(2.0)),
        ("wc", mfilename_char("MetaShape")),
        ("hs", mfilename_char("private")),
        ("mk", mfilename_char("meta.method")),
        ("hasArea", runmat_value::Value::Bool(true)),
        ("ek", mfilename_char("meta.event")),
        ("en", mfilename_char("Resized")),
        ("sn", mfilename_char("handle")),
        ("ee", runmat_value::Value::Bool(true)),
    ] {
        assert!(
            outcome_has_named_upsert(&outcome, name, &expected),
            "{name} should be {expected:?}"
        );
    }
}

#[test]
fn metaclass_lists_several_superclasses_and_refuses_absent_defaults() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    for (file, source) in [
        (
            "MetaLeft.m",
            "classdef MetaLeft < handle\n  properties\n    Plain\n  end\nend\n",
        ),
        (
            "MetaRight.m",
            "classdef MetaRight < handle\n  properties\n    Given = 3\n  end\nend\n",
        ),
        (
            "MetaBoth.m",
            "classdef MetaBoth < MetaLeft & MetaRight\nend\n",
        ),
    ] {
        std::fs::write(tmp.path().join(file), source).expect("write class source");
    }
    std::fs::write(
        tmp.path().join("main.m"),
        concat!(
            "mc = metaclass(MetaBoth());\n",
            "sl = mc.SuperclassList; sk = class(sl); ns = numel(sl);\n",
            "s1 = sl(1).Name; s2 = sl(2).Name;\n",
            "p = mc.PropertyList;\n",
            "plain = p(strcmp({p.Name}, 'Plain')); hd = plain.HasDefault;\n",
            "derr = false;\n",
            "try\n  v = plain.DefaultValue;\ncatch err\n  derr = true; did = err.identifier;\nend\n",
            "given = p(strcmp({p.Name}, 'Given')); gv = given.DefaultValue;\n",
        ),
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");

    for (name, expected) in [
        ("sk", mfilename_char("meta.class")),
        ("ns", runmat_value::Value::Num(2.0)),
        ("s1", mfilename_char("MetaLeft")),
        ("s2", mfilename_char("MetaRight")),
        ("hd", runmat_value::Value::Bool(false)),
        ("derr", runmat_value::Value::Bool(true)),
        ("did", mfilename_char("RunMat:class:NoDefaultValue")),
        ("gv", runmat_value::Value::Num(3.0)),
    ] {
        assert!(
            outcome_has_named_upsert(&outcome, name, &expected),
            "{name} should be {expected:?}"
        );
    }
}

#[test]
fn builtin_function_handle_call_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [0, pi/2]; B = arrayfun(@sin, A);";
    let prepared = session
        .compile_input(source)
        .expect("compile builtin handle call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "builtin function handle call should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "B")
    }));
}

#[test]
fn anonymous_function_handle_call_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [1, 2, 3]; B = arrayfun(@(x) x.^2, A);";
    let prepared = session
        .compile_input(source)
        .expect("compile anonymous handle call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "anonymous function handle call should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    let b = outcome
        .workspace_delta
        .upserts
        .iter()
        .find(|upsert| {
            matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "B")
        })
        .expect("B should be exported");
    assert_eq!(
        b.value.to_string().split_whitespace().collect::<Vec<_>>(),
        vec!["1", "4", "9"]
    );
}

#[test]
fn local_function_call_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "y = inc(2);\nfunction z = inc(x)\n  z = x + 1;\nend";
    let prepared = session
        .compile_input(source)
        .expect("compile local function call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "local function call should compile through semantic HIR/MIR/VM"
    );
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn builtin_call_with_cell_expansion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2}; y = plus(C{:});";
    let prepared = session
        .compile_input(source)
        .expect("compile builtin expansion call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "builtin call with cell expansion should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn builtin_call_with_paren_index_argument_does_not_infer_expansion() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "T = [1, 2; 3, 4]; y = max(T(:));";
    let prepared = session
        .compile_input(source)
        .expect("compile builtin call with paren-index argument");
    assert!(
        !prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::CallFevalMulti(_, _))),
        "paren indexing on a bound value must not be rewritten to dynamic feval"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "4");
}

#[test]
fn builtin_call_with_cell_end_expansion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2}; y = plus(C{end}, 1);";
    let prepared = session
        .compile_input(source)
        .expect("compile builtin cell end expansion call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "builtin call with cell end expansion should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn builtin_call_with_cell_end_offset_expansion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2, 3}; y = plus(C{end-1}, 1);";
    let prepared = session
        .compile_input(source)
        .expect("compile builtin cell end-offset expansion call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "builtin call with cell end-offset expansion should compile through semantic HIR/MIR/VM"
    );
    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "3");
}

#[test]
fn multi_assign_builtin_with_cell_expansion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2}; [a, b] = deal(C{:});";
    let prepared = session
        .compile_input(source)
        .expect("compile multi-assign builtin expansion call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "multi-assign builtin expansion should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "1"
    }));
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "b")
            && upsert.value.to_string() == "2"
    }));
}

#[test]
fn multi_assign_cell_expansion_rhs_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2}; [a, b] = C{:};";
    let prepared = session
        .compile_input(source)
        .expect("compile multi-assign cell expansion rhs");
    assert!(
        prepared.bytecode.layout.is_some(),
        "multi-assign cell expansion RHS should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "1"
    }));
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "b")
            && upsert.value.to_string() == "2"
    }));
}

#[test]
fn multi_assign_cell_end_rhs_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2}; [a] = C{end};";
    let prepared = session
        .compile_input(source)
        .expect("compile multi-assign cell end rhs");
    assert!(
        prepared.bytecode.layout.is_some(),
        "multi-assign cell end rhs should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "a").expect("read a");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("a should be readable from workspace");
    assert_eq!(value.to_string(), "2");
}

#[test]
fn multi_assign_cell_end_offset_rhs_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2, 3}; [a] = C{end-1};";
    let prepared = session
        .compile_input(source)
        .expect("compile multi-assign cell end-offset rhs");
    assert!(
        prepared.bytecode.layout.is_some(),
        "multi-assign cell end-offset rhs should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "a").expect("read a");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("a should be readable from workspace");
    assert_eq!(value.to_string(), "2");
}

#[test]
fn cell_end_indexing_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2}; y = C{end};";
    let prepared = session
        .compile_input(source)
        .expect("compile cell end indexing");
    assert!(
        prepared.bytecode.layout.is_some(),
        "cell end indexing should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "2"
    }));
}

#[test]
fn cell_end_offset_indexing_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2, 3}; y = C{end-1};";
    let prepared = session
        .compile_input(source)
        .expect("compile cell end-offset indexing");
    assert!(
        prepared.bytecode.layout.is_some(),
        "cell end-offset indexing should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "2");
}

#[test]
fn cell_end_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2}; C{end} = 9; y = C{2};";
    let prepared = session
        .compile_input(source)
        .expect("compile cell end assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "cell end assignment should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "9"
    }));
}

#[test]
fn cell_end_offset_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2, 3}; C{end-1} = 9; y = C{2};";
    let prepared = session
        .compile_input(source)
        .expect("compile cell end-offset assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "cell end-offset assignment should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "9"
    }));
}

#[test]
fn cell_end_offset_range_paren_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2, 3, 4}; C(1:end-1) = {9, 8, 7}; y = C{3};";
    let prepared = session
        .compile_input(source)
        .expect("compile cell end-offset range paren assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "cell end-offset range paren assignment should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::StoreSlice(..))),
        "cell end-offset range paren assignment should lower to slice store bytecode"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "7");
}

#[test]
fn cell_end_offset_range_paren_deletion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {1, 2, 3, 4}; C(1:end-1) = []; y = C{1};";
    let prepared = session
        .compile_input(source)
        .expect("compile cell end-offset range paren deletion");
    assert!(
        prepared.bytecode.layout.is_some(),
        "cell end-offset range paren deletion should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::StoreSliceDelete(..))),
        "cell end-offset range paren deletion should lower to slice deletion bytecode"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "4");
}

#[test]
fn end_offset_range_deletion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "A = [1, 2, 3, 4]; A(1:end-1) = []; y = A(1);";
    let prepared = session
        .compile_input(source)
        .expect("compile end-offset range deletion");
    assert!(
        prepared.bytecode.layout.is_some(),
        "end-offset range deletion should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::StoreSliceDelete(..))),
        "end-offset range deletion should lower to slice deletion bytecode"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "4");
}

#[test]
fn feval_anonymous_handle_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "f = @(x) x + 1; y = feval(f, 2);";
    let prepared = session.compile_input(source).expect("compile feval call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "feval over anonymous handle should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::CallFevalMulti(1, 1))),
        "feval should lower from dynamic MIR callee to the VM feval ABI instruction"
    );
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CallBuiltinMulti(name, _, _) if name == "feval"
        )),
        "feval should not lower as a string-keyed builtin call"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn feval_string_local_function_uses_semantic_registry() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "y = feval('inc', 2);\nfunction z = inc(x)\n  z = x + 1;\nend";
    let prepared = session
        .compile_input(source)
        .expect("compile feval string local function call");
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateBoundFunctionHandle(_, name, _) if name == "inc"
        )),
        "textual feval keeps runtime name selection instead of freezing a handle"
    );
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn dynamic_function_handle_call_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "f = @sin; y = f(0);";
    let prepared = session
        .compile_input(source)
        .expect("compile dynamic function handle call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "dynamic function handle call should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateFunctionHandle(name) if name == "sin"
        )),
        "function handle literals should lower to typed function-handle bytecode"
    );
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CallBuiltinMulti(name, 1, _) if name == "make_handle"
        )),
        "function handle literals should not lower through the internal make_handle builtin"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "0");
}

#[test]
fn dynamic_function_handle_tensor_arg_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "f = @sum; y = f([1, 2, 3]);";
    let prepared = session
        .compile_input(source)
        .expect("compile dynamic function handle tensor-arg call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "dynamic function handle tensor-arg call should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateFunctionHandle(name) if name == "sum"
        )),
        "builtin function handle literal should lower to typed function-handle bytecode"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "6");
}

#[test]
fn local_function_handle_uses_semantic_handle() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "f = @inc; y = f(2);\nfunction z = inc(x)\n  z = x + 1;\nend";
    let prepared = session
        .compile_input(source)
        .expect("compile local function handle call");
    assert!(
        prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateBoundFunctionHandle(_, name, _) if name == "inc"
        )),
        "local function handles should lower to semantic function handles"
    );
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateSemanticClosure(_, name, 0, _) if name == "inc"
        )),
        "zero-capture local function handles should not lower as closures"
    );
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn dynamic_anonymous_handle_call_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "f = @(x) x + 1; y = f(2);";
    let prepared = session
        .compile_input(source)
        .expect("compile dynamic anonymous handle call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "dynamic anonymous handle call should compile through semantic HIR/MIR/VM"
    );

    execute_text_request(&mut session, source).expect("exec succeeds");
    let outcome = execute_text_request(&mut session, "y").expect("read y");
    let value = outcome
        .flow
        .durable_workspace_value()
        .expect("y should be readable from workspace");
    assert_eq!(value.to_string(), "3");
}

#[test]
fn local_function_multi_output_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "[a, b] = pair(2);\nfunction [x, y] = pair(n)\n  x = n;\n  y = n + 1;\nend";
    let prepared = session
        .compile_input(source)
        .expect("compile local multi-output function call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "local multi-output function call should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "2"
    }));
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "b")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn dynamic_function_handle_multi_output_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source =
        "f = @pair; [a, b] = feval(f, 2);\nfunction [x, y] = pair(n)\n  x = n;\n  y = n + 1;\nend";
    let prepared = session
        .compile_input(source)
        .expect("compile dynamic multi-output function handle call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "dynamic multi-output function handle call should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::CallFevalMulti(_, 2))),
        "dynamic multi-output function handle call should lower to typed feval multi-output bytecode"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "2"
    }));
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "b")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn dynamic_function_handle_multi_output_with_expansion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "f = @pair; C = {2}; [a, b] = feval(f, C{:});\nfunction [x, y] = pair(n)\n  x = n;\n  y = n + 1;\nend";
    let prepared = session
        .compile_input(source)
        .expect("compile dynamic multi-output expansion call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "dynamic multi-output expansion call should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::CallFevalExpandMultiOutput(_, 2))),
        "dynamic multi-output expansion call should lower to typed feval expansion bytecode"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "2"
    }));
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "b")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn hess_compiled_forms_reconstruct_and_preserve_triangular_structure() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    let result = execute_text_request(
        &mut session,
        concat!(
            "A = [1 2 3;4 5 6;7 8 10];\n",
            "H = hess(A); [P, H2] = hess(A);\n",
            "assert(norm(H-H2) < 1e-10 && H(3,1) == 0);\n",
            "assert(norm(P*H2*P'-A) < 1e-9 && norm(P'*P-eye(3)) < 1e-9);\n",
            "S = A+A'; [U,T] = hess(S);\n",
            "assert(T(1,3)==0 && T(3,1)==0 && norm(U*T*U'-S)<1e-9);\n",
            "B = [1 0 1;2 0 1;3 0 1];\n",
            "C = A + 1i*eye(3);\n",
            "[AA,BB,Q,Z] = hess(C,B);\n",
            "assert(abs(AA(3,1)) < 1e-10 && norm(tril(BB,-1)) < 1e-10);\n",
            "assert(norm(Q*C*Z-AA) < 1e-9 && norm(Q*B*Z-BB) < 1e-9);\n",
            "assert(norm(Q'*Q-eye(3)) < 1e-9 && norm(Z'*Z-eye(3)) < 1e-9);\n",
            "AAonly = hess(C,B); [AApair,BBpair] = hess(C,B);\n",
            "assert(norm(AA-AAonly) < 1e-10 && norm(AA-AApair) < 1e-10);\n",
            "assert(norm(BB-BBpair) < 1e-10);\n",
            "[AAt,BBt,Qt] = hess(C,B);\n",
            "assert(norm(AA-AAt) < 1e-10 && norm(BB-BBt) < 1e-10 && norm(Q-Qt) < 1e-10);\n",
            "[Ps,Hs] = hess(single(A)); assert(isa(Ps,'single') && isa(Hs,'single'));\n",
        ),
    )
    .expect("compile and execute the public hess forms");
    assert!(!result.has_errors(), "{result:?}");
}

#[test]
fn try_catch_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "try\n  error('boom');\n  y = 1;\ncatch\n  y = 2;\nend";
    let prepared = session.compile_input(source).expect("compile try/catch");
    assert!(
        prepared.bytecode.layout.is_some(),
        "try/catch should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::EnterTry {
                catch_var: None,
                ..
            }
        )),
        "try/catch should lower to typed exception bytecode"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "2"
    }));

    // Independent handlers each contribute a protected region to the portable product.
    for count in [10, 100, 400] {
        let text = format!("x=0;\n{}", "try\nx=x+1;\ncatch\nx=-1;\nend\n".repeat(count));
        let unit = block_on(session.compile_executable_unit(
            ExecutableSource::new(format!("handlers@{count}"), "handlers.m", text),
            None,
        ))
        .expect("compile independent handlers");
        let envelope = unit.portable_envelope().expect("admit handler components");
        for kind in runmat_execution::ExecutableComponentKind::REQUIRED {
            let bytes = envelope
                .component(kind)
                .expect("required component")
                .bytes
                .len();
            eprintln!("{count} handlers {kind:?} {bytes} bytes");
        }
        runmat_vm::admit_executable_unit(&envelope.canonical_bytes().unwrap())
            .expect("admit complete script");
    }
}

#[test]
fn try_catch_binding_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = concat!(
        "try\n",
        "  error('boom');\n",
        "catch err\n",
        "  y = err.message;\n",
        "  frame = err.stack; line = frame.line; file = frame.file;\n",
        "  noCause = iscell(err.cause) && isempty(err.cause);\n",
        "end",
    );
    let prepared = session
        .compile_input(source)
        .expect("compile try/catch binding");
    assert!(
        prepared.bytecode.layout.is_some(),
        "try/catch binding should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::EnterTry {
                catch_var: Some(_),
                ..
            }
        )),
        "try/catch binding should lower the catch binding into exception bytecode"
    );

    let outcome = execute_text_request_named_source(&mut session, "exception_stack.m", source)
        .expect("exec succeeds");
    assert!(!outcome.has_errors(), "{outcome:?}");
    assert!(
        outcome_has_named_upsert(
            &outcome,
            "y",
            &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("boom")),
        ),
        "try/catch binding should materialize the exact exception text"
    );
    assert!(outcome_has_named_upsert(
        &outcome,
        "line",
        &runmat_value::Value::Num(2.0),
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "file",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("exception_stack.m")),
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "noCause",
        &runmat_value::Value::Bool(true),
    ));

    let nested = execute_text_request(
        &mut session,
        "fail = @() error('Client:Nested', 'nested failure');\ntry\n  value = 1 + fail();\ncatch err\n  seen = err.identifier;\nend\ntry\n  fail();\ncatch err\n  direct = err.identifier;\nend\nvalue = 7;",
    )
    .expect("caller catches a failed function handle invocation");
    assert!(outcome_has_named_upsert(
        &nested,
        "seen",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("MATLAB:maxlhs")),
    ));
    assert!(outcome_has_named_upsert(
        &nested,
        "direct",
        &runmat_value::Value::CharArray(runmat_value::CharArray::new_row("Client:Nested")),
    ));
    assert!(outcome_has_named_upsert(
        &nested,
        "value",
        &runmat_value::Value::Num(7.0),
    ));

    let traced = execute_text_request_named_source(
        &mut session,
        "exception_chain.m",
        concat!(
            "try\n",
            "  stack_middle();\n",
            "catch e\n",
            "  firstStack = e.stack;\n",
            "  try\n",
            "    rethrow(e);\n",
            "  catch reraised\n",
            "    secondStack = reraised.stack;\n",
            "  end\n",
            "end\n",
            "function stack_middle()\n",
            "  stack_inner();\n",
            "end\n",
            "function stack_inner()\n",
            "  error('RunMat:StackFixture', 'selected dispatch failure');\n",
            "end\n",
        ),
    )
    .expect("the selected exception unwinds through local callees");
    assert!(!traced.has_errors(), "{traced:?}");
    let first = traced
        .workspace_delta
        .upserts
        .iter()
        .find(|upsert| upsert.name.0 == "firstStack")
        .expect("published exact caller chain");
    let runmat_value::Value::StructArray(stack) = &first.value else {
        panic!("expected a three-frame stack, got {:?}", first.value);
    };
    assert_eq!(stack.shape(), &[3, 1]);
    assert_eq!(
        stack.field_values("line").unwrap(),
        [
            runmat_value::Value::Num(15.0),
            runmat_value::Value::Num(12.0),
            runmat_value::Value::Num(2.0),
        ]
    );
    let char_row = |text| runmat_value::Value::CharArray(runmat_value::CharArray::new_row(text));
    let names = stack.field_values("name").unwrap();
    assert_eq!(names[0], char_row("stack_inner"));
    assert_eq!(names[1], char_row("stack_middle"));
    assert!(outcome_has_named_upsert(
        &traced,
        "secondStack",
        &first.value
    ));

    let authored = execute_text_request_named_source(
        &mut session,
        "authored_causes.m",
        concat!(
            "try\n",
            "  error('RunMat:CauseBase', 'base');\n",
            "catch base\n",
            "  try\n",
            "    error('RunMat:CauseFirst', 'first');\n",
            "  catch first\n",
            "    try\n",
            "      error('RunMat:CauseSecond', 'second');\n",
            "    catch second\n",
            "      nested = first.addCause(second);\n",
            "      combined = addCause(base, nested);\n",
            "      combined = combined.addCause(second);\n",
            "      ans = 37;\n",
            "      try\n",
            "        rethrow(combined)\n",
            "      catch actual\n",
            "        causes = actual.cause;\n",
            "        one = causes{1}; two = causes{2};\n",
            "        inner = one.cause; nestedOne = inner{1};\n",
            "        idsOK = strcmp(actual.identifier, 'RunMat:CauseBase') && ",
            "strcmp(one.identifier, 'RunMat:CauseFirst') && ",
            "strcmp(two.identifier, 'RunMat:CauseSecond') && ",
            "strcmp(nestedOne.identifier, 'RunMat:CauseSecond');\n",
            "        geometryOK = size(causes, 1) == 2 && size(causes, 2) == 1;\n",
            "        originalsOK = isempty(base.cause) && isempty(first.cause);\n",
            "        methodOK = ismethod(base, 'addCause');\n",
            "        rethrowAnsOK = ans == 37;\n",
            "      end\n",
            "    end\n",
            "  end\n",
            "end\n",
        ),
    )
    .expect("authored exception method dispatch");
    assert!(!authored.has_errors(), "{authored:?}");
    for name in [
        "idsOK",
        "geometryOK",
        "originalsOK",
        "methodOK",
        "rethrowAnsOK",
    ] {
        assert!(
            outcome_has_named_upsert(&authored, name, &runmat_value::Value::Bool(true)),
            "missing authored cause proof {name}: {authored:?}"
        );
    }

    let thrown = execute_text_request_named_source(
        &mut session,
        "authored_throw.m",
        concat!(
            "custom = MException(\"Project:New\", 'slot %d: %s (100%%)', 7, \"bad\");\n",
            "leaf = MException('Project:Leaf', 'underlying issue');\n",
            "originalStack = custom.stack;\n",
            "emptyStackOK = size(originalStack, 1) == 0 && size(originalStack, 2) == 1;\n",
            "custom = addCause(custom, leaf); ans = 53;\n",
            "try\n",
            "  throw(custom)\n",
            "catch raised\n",
            "  priorStack = raised.stack; raisedChild = raised.cause{1};\n",
            "  raisedOK = strcmp(raised.identifier, 'Project:New') && ",
            "strcmp(raised.message, 'slot 7: bad (100%)') && ",
            "strcmp(raisedChild.identifier, 'Project:Leaf');\n",
            "  try\n",
            "    raised.throw();\n",
            "  catch fresh\n",
            "    newStack = fresh.stack; newChild = fresh.cause{1};\n",
            "    causesOK = strcmp(newChild.identifier, 'Project:Leaf') && isempty(newChild.stack);\n",
            "    throwSitesOK = priorStack.line == 7 && newStack.line == 12 && ",
            "strcmp(newStack.file, 'authored_throw.m');\n",
            "    try\n",
            "      rethrow(fresh);\n",
            "    catch repeat\n",
            "      repeatStack = repeat.stack;\n",
            "      rethrowSiteOK = repeatStack.line == 12 && ans == 53;\n",
            "    end\n",
            "  end\n",
            "end\n",
            "try\n",
            "  unexpected = throw(custom);\n",
            "catch wrongDemand\n",
            "  explicitDemandOK = strcmp(wrongDemand.identifier, 'RunMat:MException:ThrowOutputs');\n",
            "end\n",
            "blank = MException('', ''); assert(isempty(blank.identifier) && isempty(blank.message));\n",
            "uncoded = MException('', 'detail'); assert(isempty(uncoded.identifier) && strcmp(uncoded.message, 'detail'));\n",
        ),
    )
    .expect("authored construction and selected throw dispatch");
    assert!(!thrown.has_errors(), "{thrown:?}");
    for name in [
        "emptyStackOK",
        "raisedOK",
        "causesOK",
        "throwSitesOK",
        "rethrowSiteOK",
        "explicitDemandOK",
    ] {
        assert!(
            outcome_has_named_upsert(&thrown, name, &runmat_value::Value::Bool(true)),
            "missing authored throw proof {name}: {thrown:?}"
        );
    }
}

#[test]
fn indexed_member_slice_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "s = struct(); s.a = [1 2 3]; s.a(2:3) = [4 5]; y = s.a(3);";
    let prepared = session
        .compile_input(source)
        .expect("compile indexed member slice assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "indexed member slice assignment should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| { matches!(instr, runmat_vm::Instr::BeginFixedAssignment { .. }) }),
        "indexed member slice assignment should retain its typed prepared destination"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "5"
    }));
}

#[test]
fn dotted_member_index_call_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "s = struct(); s.a = [1 2 3]; y = s.a(2);";
    let prepared = session
        .compile_input(source)
        .expect("compile dotted member index call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "dotted member index call should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::ReadSubscriptPath {
                selection: runmat_types::SequenceUse::RequireSingle,
                ..
            }
        )),
        "dotted member index call should lower to typed method/member-index bytecode"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "2"
    }));
}

#[test]
fn dotted_member_index_expansion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "s = struct(); s.a = [10 20 30]; C = {2}; y = s.a(C{:});";
    let prepared = session
        .compile_input(source)
        .expect("compile expanded dotted member index call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "expanded dotted member index call should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::ReadSubscriptPath {
                selection: runmat_types::SequenceUse::RequireSingle,
                ..
            }
        )),
        "expanded dotted member index call should lower to typed expansion bytecode"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "20"
    }));
}

#[test]
fn feval_with_cell_expansion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "f = @(x) x + 1; C = {2}; y = feval(f, C{:});";
    let prepared = session
        .compile_input(source)
        .expect("compile feval expansion call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "feval with cell expansion should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::CallFevalExpandMultiOutput(_, 1))),
        "expanded feval should use the VM feval ABI instruction"
    );
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CallBuiltinMulti(name, _, _) if name == "feval"
        )),
        "expanded feval should not lower as a string-keyed builtin call"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn feval_with_2d_cell_expansion_is_column_major_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "f = @(a, b, c, d) c; C = {1, 2; 3, 4}; y = feval(f, C{:});";
    let prepared = session
        .compile_input(source)
        .expect("compile 2d feval expansion call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "2d feval expansion should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::CallFevalExpandMultiOutput(_, 1))),
        "2d expanded feval should use the VM feval ABI instruction"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "2"
    }));
}

#[test]
fn local_function_with_cell_expansion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {2}; y = inc(C{:});\nfunction z = inc(x)\n  z = x + 1;\nend";
    let prepared = session
        .compile_input(source)
        .expect("compile local function expansion call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "local function with cell expansion should compile through semantic HIR/MIR/VM"
    );
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn cellfun_named_local_function_uses_semantic_callback() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source =
        "C = {2}; B = cellfun('inc', C); y = B(1);\nfunction z = inc(x)\n  z = x + 1;\nend";
    let prepared = session
        .compile_input(source)
        .expect("compile named local function callback");
    assert!(
        prepared.bytecode.layout.is_some(),
        "named local callback should compile through semantic HIR/MIR/VM"
    );
    assert!(
        prepared
            .bytecode
            .function_registry
            .resolve_name("inc")
            .is_some(),
        "local callback target should be available as semantic function bytecode"
    );
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateBoundFunctionHandle(_, name, _) if name == "inc"
        )),
        "textual callbacks retain runtime name selection rather than freezing a handle"
    );
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn cellfun_runtime_string_callback_uses_semantic_resolver() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "name = 'inc'; C = {2}; B = cellfun(name, C); y = B(1);\nfunction z = inc(x)\n  z = x + 1;\nend";
    let prepared = session
        .compile_input(source)
        .expect("compile runtime string callback");
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateBoundFunctionHandle(_, name, _) if name == "inc"
        )),
        "runtime string callback variables should not be compile-time literal rewrites"
    );
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn cellfun_session_function_uses_semantic_registry() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction z = inc(x)\n  z = x + 1;\nend",
    )
    .expect("define session function");

    let source = "C = {2}; B = cellfun('inc', C); y = B(1);";
    let prepared = session
        .compile_input(source)
        .expect("compile callback using session function");
    let inc_id = prepared
        .bytecode
        .function_registry
        .resolve_name("inc")
        .expect("session callback target should resolve through semantic function registry");
    assert!(
        prepared
            .bytecode
            .function_registry
            .get(inc_id)
            .and_then(|function| function.source_id)
            .is_some(),
        "session semantic callback target should retain source metadata"
    );
    let inc_source = prepared
        .bytecode
        .function_registry
        .get(inc_id)
        .and_then(|function| function.source_id)
        .expect("inc source metadata");
    assert!(
        prepared
            .bytecode
            .function_registry
            .functions_for_source_ref(inc_source)
            .contains(&inc_id),
        "session semantic callback target should be indexed by source ownership"
    );
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateBoundFunctionHandle(_, name, _) if name == "inc"
        )),
        "textual session callbacks retain runtime name selection"
    );
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn arrayfun_named_local_function_uses_semantic_callback() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.set_compat_mode(runmat_parser::CompatMode::RunMat);
    let source =
        "A = [2, 3]; B = arrayfun('inc', A); y = B(2);\nfunction z = inc(x)\n  z = x + 1;\nend";
    let prepared = session
        .compile_input(source)
        .expect("compile named local arrayfun callback");
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateBoundFunctionHandle(_, name, _) if name == "inc"
        )),
        "textual arrayfun callbacks retain runtime name selection"
    );
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "4"
    }));
}

#[test]
fn arrayfun_session_function_uses_semantic_registry() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.set_compat_mode(runmat_parser::CompatMode::RunMat);
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction z = inc(x)\n  z = x + 1;\nend",
    )
    .expect("define session function");

    let source = "A = [2, 3]; B = arrayfun('inc', A); y = B(2);";
    let prepared = session
        .compile_input(source)
        .expect("compile session arrayfun callback");
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateBoundFunctionHandle(_, name, _) if name == "inc"
        )),
        "textual session arrayfun callbacks retain runtime name selection"
    );
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "4"
    }));
}

#[test]
fn arrayfun_runtime_string_callback_uses_semantic_resolver() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.set_compat_mode(runmat_parser::CompatMode::RunMat);
    let source = "name = 'inc'; A = [2, 3]; B = arrayfun(name, A); y = B(2);\nfunction z = inc(x)\n  z = x + 1;\nend";
    let prepared = session
        .compile_input(source)
        .expect("compile runtime arrayfun string callback");
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateBoundFunctionHandle(_, name, _) if name == "inc"
        )),
        "runtime arrayfun string callback variables should not be compile-time literal rewrites"
    );
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "4"
    }));
}

#[test]
fn cellfun_unresolved_external_callback_reports_undefined_function_identifier() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(&mut session, "C = {2}; y = cellfun('pkg.callback', C);")
        .expect("unresolved external cellfun callback should surface a runtime diagnostic");
    assert!(outcome.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RunMat:UndefinedFunction"
            && matches!(diagnostic.severity, abi::DiagnosticSeverity::Error)
    }));
}

#[test]
fn arrayfun_unresolved_external_callback_reports_undefined_function_identifier() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.set_compat_mode(runmat_parser::CompatMode::RunMat);
    let outcome =
        execute_text_request(&mut session, "A = [2, 3]; y = arrayfun('pkg.callback', A);")
            .expect("unresolved external arrayfun callback should surface a runtime diagnostic");
    assert!(outcome.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RunMat:UndefinedFunction"
            && matches!(diagnostic.severity, abi::DiagnosticSeverity::Error)
    }));
}

#[test]
fn command_form_clc_clears_without_ans_display() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");

    let outcome = execute_text_request(&mut session, "clc").expect("clc succeeds");

    assert!(outcome.flow.is_no_value());
    assert!(outcome.display_events.is_empty());
    assert!(!outcome_has_upsert_name(&outcome, "ans"));
    assert_eq!(stdout_text(&outcome), "");
    assert_eq!(
        outcome
            .streams
            .iter()
            .filter(|entry| entry.stream == ExecutionStreamKind::ClearScreen)
            .count(),
        1
    );
}

#[test]
fn direct_session_function_call_uses_semantic_registry() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction z = inc(x)\n  z = x + 1;\nend",
    )
    .expect("define session function");

    let prepared = session
        .compile_input("y = inc(2);")
        .expect("compile direct session function call");
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| is_external_function_call_multi(instr, 1, 1)),
        "direct session call should lower to an external semantic function call"
    );
    let outcome = execute_text_request(&mut session, "y = inc(2);").expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn expression_statement_zero_output_local_function_requests_zero_outputs() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "function show_value(x)\n  disp(x)\nend\nshow_value(7)";

    let prepared = session
        .compile_input(source)
        .expect("compile zero-output local function statement");
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::CallSemanticFunctionMulti(_, 1, 0))),
        "zero-output statement call should request zero semantic outputs"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(!outcome.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RunMat:TooManyOutputs"
            && matches!(diagnostic.severity, abi::DiagnosticSeverity::Error)
    }));
    assert!(outcome.flow.is_no_value());
    assert!(outcome.display_events.is_empty());
    assert!(!outcome_has_upsert_name(&outcome, "ans"));
    assert_eq!(stdout_text(&outcome), "     7\n");
}

#[test]
fn expression_statement_zero_output_nested_function_requests_zero_outputs() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source =
        "function outer()\n  inner(9)\n  function inner(x)\n    disp(x)\n  end\nend\nouter()";

    let prepared = session
        .compile_input(source)
        .expect("compile zero-output nested function statement");
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::CallSemanticFunctionMulti(_, 0, 0))),
        "top-level call into the zero-output outer function should request zero semantic outputs"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(!outcome.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RunMat:TooManyOutputs"
            && matches!(diagnostic.severity, abi::DiagnosticSeverity::Error)
    }));
    assert!(outcome.flow.is_no_value());
    assert!(outcome.display_events.is_empty());
    assert!(!outcome_has_upsert_name(&outcome, "ans"));
    assert_eq!(stdout_text(&outcome), "     9\n");
}

#[test]
fn expression_statement_zero_output_persisted_function_requests_zero_outputs() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(&mut session, "function show_value(x)\n  disp(x)\nend")
        .expect("define session function");

    let prepared = session
        .compile_input("show_value(11)")
        .expect("compile zero-output persisted function statement");
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| is_external_function_call_multi(instr, 1, 0)),
        "persisted zero-output statement call should request zero semantic outputs"
    );

    let outcome = execute_text_request(&mut session, "show_value(11)").expect("exec succeeds");
    assert!(outcome.flow.is_no_value());
    assert!(outcome.display_events.is_empty());
    assert!(!outcome_has_upsert_name(&outcome, "ans"));
    assert_eq!(stdout_text(&outcome), "    11\n");
}

// MATLAB R2026a: a call statement runs with nargout = 0, displayed or
// suppressed, and ans takes the first output the callee assigned.
// https://www.mathworks.com/help/matlab/ref/nargout.html (Tips),
// https://www.mathworks.com/help/matlab/ref/ans.html
#[test]
fn expression_statement_persisted_function_arity_survives_local_function_id_collision() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(&mut session, "function y = inc(x)\n  y = x + 1;\nend")
        .expect("define session function");
    let source = "function local_zero()\nend\ninc(2)";

    let prepared = session
        .compile_input(source)
        .expect("compile mixed persisted and local function statement");
    assert!(
        prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CallAutomaticStatement {
                identity: runmat_hir::CallableIdentity::ExternalFunction { display_name, .. },
                requested_outputs: 0,
                ..
            } if display_name == "inc"
        )),
        "persisted function statement should call `inc` at nargout 0 despite local id reuse"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(
        matches!(
            outcome.flow,
            abi::RuntimeFlow::Single(runmat_value::Value::Num(value)) if value == 3.0
        ),
        "persisted function call should return 3; outcome={outcome:?}"
    );
    assert_eq!(outcome.display_events.len(), 1);
    assert_eq!(
        outcome.display_events[0].value,
        runmat_value::Value::Num(3.0)
    );
    assert!(outcome_has_named_upsert(
        &outcome,
        "ans",
        &runmat_value::Value::Num(3.0)
    ));
}

#[test]
fn dynamic_eval_zero_output_persisted_function_requests_zero_outputs() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(&mut session, "function show_value(x)\n  disp(x)\nend")
        .expect("define session function");

    let outcome = execute_text_request(&mut session, "eval('show_value(12)');")
        .expect("dynamic eval succeeds");
    assert!(
        outcome.diagnostics.is_empty(),
        "unexpected diagnostics: {:?}",
        outcome.diagnostics
    );
    assert!(outcome.flow.is_no_value());
    assert!(outcome.display_events.is_empty());
    assert!(!outcome_has_upsert_name(&outcome, "ans"));
    assert_eq!(stdout_text(&outcome), "    12\n");
    execute_text_request(
        &mut session,
        "function y = report_count()\n disp(nargout);\n if nargout > 0, y = 42; end\nend",
    )
    .expect("define function with optional output");
    let outcome = execute_text_request(
        &mut session,
        r#"
        text = evalc('report_count();');
        assert(strcmp(strtrim(text), '0'));
        [text, y] = evalc('report_count()');
        assert(strcmp(strtrim(text), '1') && y == 42);
    "#,
    )
    .expect("only additional evalc outputs request a value");
    assert!(outcome.diagnostics.is_empty(), "{:?}", outcome.diagnostics);
    assert_eq!(stdout_text(&outcome), "");
}

#[test]
fn dynamic_eval_persisted_function_call_survives_eval_local_function_id_collision() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(&mut session, "function show_value(x)\n  disp(x)\nend")
        .expect("define session function");

    let outcome = execute_text_request(
        &mut session,
        "eval('function local_zero(); end; show_value(12);');",
    )
    .expect("dynamic eval succeeds");
    assert!(
        outcome.diagnostics.is_empty(),
        "unexpected diagnostics: {:?}",
        outcome.diagnostics
    );
    assert!(outcome.flow.is_no_value());
    assert_eq!(stdout_text(&outcome), "    12\n");
}

#[test]
fn dynamic_eval_persisted_function_handle_survives_eval_local_function_id_collision() {
    run_deep_semantic_test(|| {
        let mut session = RunMatSession::with_options(false, false).expect("session init");
        execute_text_request(&mut session, "function y = inc(x)\n  y = x + 1;\nend")
            .expect("define session function");

        let outcome = execute_text_request(
            &mut session,
            "eval('function local_zero(); end; f = @inc; y = f(2);');",
        )
        .expect("dynamic eval succeeds");
        assert!(outcome.diagnostics.is_empty());
        assert!(outcome_has_named_upsert(
            &outcome,
            "y",
            &runmat_value::Value::Num(3.0)
        ));
    });
}

#[test]
fn identifier_statement_zero_output_local_function_requests_zero_outputs() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "function show_zero()\n  disp(5)\nend\nshow_zero";

    let prepared = session
        .compile_input(source)
        .expect("compile identifier zero-output local function statement");
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::CallSemanticFunctionMulti(_, 0, 0))),
        "identifier zero-output statement call should request zero semantic outputs"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.flow.is_no_value());
    assert!(outcome.display_events.is_empty());
    assert!(!outcome_has_upsert_name(&outcome, "ans"));
    assert_eq!(stdout_text(&outcome), "     5\n");
}

#[test]
fn identifier_statement_zero_output_persisted_function_requests_zero_outputs() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(&mut session, "function show_zero()\n  disp(6)\nend")
        .expect("define session function");

    let prepared = session
        .compile_input("show_zero")
        .expect("compile identifier zero-output persisted function statement");
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| is_external_function_call_multi(instr, 0, 0)),
        "identifier persisted zero-output call should request zero semantic outputs"
    );

    let outcome = execute_text_request(&mut session, "show_zero").expect("exec succeeds");
    assert!(outcome.flow.is_no_value());
    assert!(outcome.display_events.is_empty());
    assert!(!outcome_has_upsert_name(&outcome, "ans"));
    assert_eq!(stdout_text(&outcome), "     6\n");
}

#[test]
fn expression_statement_shadowed_zero_output_function_name_indexes_variable() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "function foo()\n  disp(100)\nend\nfoo = [10 20];\nfoo(2)";

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(matches!(
        outcome.flow,
        abi::RuntimeFlow::Single(runmat_value::Value::Num(value)) if value == 20.0
    ));
    assert_eq!(outcome.display_events.len(), 1);
    assert_eq!(
        outcome.display_events[0].value,
        runmat_value::Value::Num(20.0)
    );
    assert_eq!(stdout_text(&outcome), "ans = 20\n");
}

// MATLAB R2026a: a call statement runs with nargout = 0, displayed or
// suppressed, and ans takes the first output the callee assigned.
// https://www.mathworks.com/help/matlab/ref/nargout.html (Tips),
// https://www.mathworks.com/help/matlab/ref/ans.html
#[test]
fn expression_statement_one_output_function_keeps_ans_display() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    // A lexical function shadows the catalogued no-output exception method.
    let source = "function y = throw(x)\n  y = x + 1;\nend\nthrow(2)";

    let prepared = session
        .compile_input(source)
        .expect("compile one-output local function statement");
    assert!(
        prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CallAutomaticStatement {
                identity: runmat_hir::CallableIdentity::BoundFunction(_),
                requested_outputs: 0,
                ..
            }
        )),
        "one-output statement call should run at nargout 0 and keep its first output for ans"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(matches!(
        outcome.flow,
        abi::RuntimeFlow::Single(runmat_value::Value::Num(value)) if value == 3.0
    ));
    assert_eq!(outcome.display_events.len(), 1);
    assert_eq!(
        outcome.display_events[0].value,
        runmat_value::Value::Num(3.0)
    );
    assert!(outcome_has_named_upsert(
        &outcome,
        "ans",
        &runmat_value::Value::Num(3.0)
    ));
}

// MATLAB R2026a: a call statement runs with nargout = 0, displayed or
// suppressed, and ans takes the first output the callee assigned.
// https://www.mathworks.com/help/matlab/ref/nargout.html (Tips),
// https://www.mathworks.com/help/matlab/ref/ans.html
#[test]
fn expression_statement_varargout_function_keeps_ans_display() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source =
        "function varargout = first_value(x)\n  varargout{1} = x + 1;\nend\nfirst_value(4)";

    let prepared = session
        .compile_input(source)
        .expect("compile varargout local function statement");
    assert!(
        prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CallAutomaticStatement {
                identity: runmat_hir::CallableIdentity::BoundFunction(_),
                requested_outputs: 0,
                ..
            }
        )),
        "varargout statement call should run at nargout 0 and keep its first output for ans"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(matches!(
        outcome.flow,
        abi::RuntimeFlow::Single(runmat_value::Value::Num(value)) if value == 5.0
    ));
    assert_eq!(outcome.display_events.len(), 1);
    assert_eq!(
        outcome.display_events[0].value,
        runmat_value::Value::Num(5.0)
    );
    assert!(outcome_has_named_upsert(
        &outcome,
        "ans",
        &runmat_value::Value::Num(5.0)
    ));
}

#[test]
fn direct_session_function_multi_output_uses_semantic_registry() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction [x, y] = pair(n)\n  x = n;\n  y = n + 1;\nend",
    )
    .expect("define session function");

    let prepared = session
        .compile_input("[a, b] = pair(2);")
        .expect("compile direct session multi-output function call");
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| is_external_function_call_multi(instr, 1, 2)),
        "direct multi-output session call should lower to an external semantic function call"
    );
    let outcome = execute_text_request(&mut session, "[a, b] = pair(2);").expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "2"
    }));
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "b")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn direct_session_function_cell_expansion_uses_semantic_registry() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction z = inc(x)\n  z = x + 1;\nend",
    )
    .expect("define session function");

    let prepared = session
        .compile_input("C = {2}; y = inc(C{:});")
        .expect("compile direct session expansion function call");
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| is_external_function_expand_multi(instr, 1)),
        "direct expansion session call should lower to an external semantic function call"
    );
    let outcome =
        execute_text_request(&mut session, "C = {2}; y = inc(C{:});").expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn direct_session_function_expansion_multi_output_uses_semantic_registry() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction [x, y] = pair(n)\n  x = n;\n  y = n + 1;\nend",
    )
    .expect("define session function");

    let prepared = session
        .compile_input("C = {2}; [a, b] = pair(C{:});")
        .expect("compile direct session expansion multi-output function call");
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| is_external_function_expand_multi(instr, 2)),
        "direct expansion multi-output session call should lower to an external semantic function call"
    );
    let outcome =
        execute_text_request(&mut session, "C = {2}; [a, b] = pair(C{:});").expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "2"
    }));
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "b")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn session_function_handle_uses_semantic_registry() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction z = inc(x)\n  z = x + 1;\nend",
    )
    .expect("define session function");

    let prepared = session
        .compile_input("f = @inc; y = f(2);")
        .expect("compile function handle session call");
    assert!(
        prepared
            .bytecode
            .function_registry
            .resolve_name("inc")
            .is_some(),
        "function handle target should be present in semantic registry"
    );
    assert!(
        prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateExternalBoundFunctionHandle(_, name, _) if name == "inc"
        )),
        "session function handles should carry semantic identity"
    );
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateFunctionHandle(name) if name == "inc"
        )),
        "session function handles should not remain name-only handles"
    );
    let outcome = execute_text_request(&mut session, "f = @inc; name = func2str(f); y = f(2);")
        .expect("function handle call succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "3"
    }));
    // MATLAB: func2str returns a character row.
    assert!(outcome_has_named_upsert(
        &outcome,
        "name",
        &mfilename_char("inc")
    ));
}

#[test]
fn function_handle_name_value_arguments_execute_as_name_value_pairs() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function [n, first_name, first_value, second_name, second_value] = collect(varargin)
            n = nargin;
            first_name = varargin{1};
            first_value = varargin{2};
            second_name = varargin{3};
            second_value = varargin{4};
        end

        f = @collect;
        [n, first_name, first_value, second_name, second_value] = f(Name=7, Mode="fast");
    "#;
    let prepared = session
        .compile_input(source)
        .expect("compile function handle name-value call");
    assert!(
        prepared.bytecode.instructions.iter().any(|instr| {
            matches!(
                instr,
                runmat_vm::Instr::CallFevalMulti(4, 5)
                    | runmat_vm::Instr::CallFevalMultiUsingOutputSlot(4, _)
            )
        }),
        "name-value function handle call should lower to four runtime arguments"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "n",
        &runmat_value::Value::Num(4.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "first_name",
        &runmat_value::Value::String("Name".to_string().into())
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "first_value",
        &runmat_value::Value::Num(7.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "second_name",
        &runmat_value::Value::String("Mode".to_string().into())
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "second_value",
        &runmat_value::Value::String("fast".to_string().into())
    ));
}

#[test]
fn one_output_function_handle_name_value_call_uses_dynamic_dispatch() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function n = count_inputs(varargin)
            n = nargin;
        end

        f = @count_inputs;
        n = f(Name=7);
    "#;
    let prepared = session
        .compile_input(source)
        .expect("compile one-output function handle name-value call");
    assert!(
        prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CallFevalMulti(2, 1)
                | runmat_vm::Instr::CallFevalMultiUsingOutputSlot(2, _)
        )),
        "one-output name-value function handle call should use dynamic call dispatch"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "n",
        &runmat_value::Value::Num(2.0)
    ));
}

#[test]
fn name_value_brace_value_executes_as_single_value_argument() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = r#"
        function [n, value] = collect(varargin)
            n = nargin;
            value = varargin{2};
        end

        C = {7};
        [n, value] = collect(Name=C{:});
    "#;
    let prepared = session
        .compile_input(source)
        .expect("compile name-value brace value call");
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::CallSemanticFunctionMulti(_, 2, 2))),
        "brace value inside name-value syntax should remain one runtime argument"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome_has_named_upsert(
        &outcome,
        "n",
        &runmat_value::Value::Num(2.0)
    ));
    assert!(outcome_has_named_upsert(
        &outcome,
        "value",
        &runmat_value::Value::Num(7.0)
    ));
}

#[test]
fn session_function_handle_feval_multi_output_uses_semantic_registry() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction [x, y] = pair(n)\n  x = n;\n  y = n + 1;\nend",
    )
    .expect("define session function");

    let prepared = session
        .compile_input("f = @pair; [a, b] = feval(f, 2);")
        .expect("compile feval multi-output session handle call");
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::CallFevalMulti(_, 2))),
        "function handle feval multi-output call should use typed feval bytecode"
    );
    let outcome = execute_text_request(&mut session, "f = @pair; [a, b] = feval(f, 2);")
        .expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "2"
    }));
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "b")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn session_feval_string_multi_output_uses_semantic_registry() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction [x, y] = pair(n)\n  x = n;\n  y = n + 1;\nend",
    )
    .expect("define session function");

    let prepared = session
        .compile_input("[a, b] = feval('pair', 2);")
        .expect("compile feval string multi-output session call");
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateBoundFunctionHandle(_, name, _) if name == "pair"
        )),
        "textual feval must not freeze a session definition into a handle"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::CallFevalMulti(_, 2))),
        "session feval string multi-output call should use typed feval bytecode"
    );
    let outcome =
        execute_text_request(&mut session, "[a, b] = feval('pair', 2);").expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "2"
    }));
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "b")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn session_function_handle_feval_expansion_uses_semantic_registry() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction z = add2(a, b)\n  z = a + b;\nend",
    )
    .expect("define session function");

    let prepared = session
        .compile_input("f = @add2; C = {2, 3}; y = feval(f, C{:});")
        .expect("compile feval expansion session handle call");
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::CallFevalExpandMultiOutput(_, 1))),
        "function handle feval expansion call should use typed feval expansion bytecode"
    );
    let outcome = execute_text_request(&mut session, "f = @add2; C = {2, 3}; y = feval(f, C{:});")
        .expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "5"
    }));
}

#[test]
fn session_feval_string_expansion_uses_semantic_registry() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction z = add2(a, b)\n  z = a + b;\nend",
    )
    .expect("define session function");

    let prepared = session
        .compile_input("C = {2, 3}; y = feval('add2', C{:});")
        .expect("compile feval string expansion session call");
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateBoundFunctionHandle(_, name, _) if name == "add2"
        )),
        "textual feval expansion must not freeze a session definition into a handle"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::CallFevalExpandMultiOutput(_, 1))),
        "session feval string expansion call should use typed feval expansion bytecode"
    );
    let outcome = execute_text_request(&mut session, "C = {2, 3}; y = feval('add2', C{:});")
        .expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "5"
    }));
}

#[test]
fn session_function_handle_feval_expansion_multi_output_uses_semantic_registry() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction [x, y] = pair(n)\n  x = n;\n  y = n + 1;\nend",
    )
    .expect("define session function");

    let prepared = session
        .compile_input("f = @pair; C = {2}; [a, b] = feval(f, C{:});")
        .expect("compile feval expansion multi-output session handle call");
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::CallFevalExpandMultiOutput(_, 2))),
        "function handle feval expansion multi-output call should use typed feval expansion bytecode"
    );
    let outcome =
        execute_text_request(&mut session, "f = @pair; C = {2}; [a, b] = feval(f, C{:});")
            .expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "2"
    }));
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "b")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn session_feval_string_expansion_multi_output_uses_semantic_registry() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction [x, y] = pair(n)\n  x = n;\n  y = n + 1;\nend",
    )
    .expect("define session function");

    let prepared = session
        .compile_input("C = {2}; [a, b] = feval('pair', C{:});")
        .expect("compile feval string expansion multi-output session call");
    assert!(
        !prepared.bytecode.instructions.iter().any(|instr| matches!(
            instr,
            runmat_vm::Instr::CreateBoundFunctionHandle(_, name, _) if name == "pair"
        )),
        "textual feval expansion must not freeze a session definition into a handle"
    );
    assert!(
        prepared
            .bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::CallFevalExpandMultiOutput(_, 2))),
        "session feval string expansion multi-output call should use typed feval expansion bytecode"
    );
    let outcome = execute_text_request(&mut session, "C = {2}; [a, b] = feval('pair', C{:});")
        .expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "2"
    }));
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "b")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn session_semantic_registry_replaces_redefined_function() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction z = inc(x)\n  z = x + 1;\nend",
    )
    .expect("define first function");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction z = inc(x)\n  z = x + 10;\nend",
    )
    .expect("redefine function");

    let source = "C = {2}; B = cellfun('inc', C); y = B(1);";
    let prepared = session
        .compile_input(source)
        .expect("compile callback using redefined session function");
    assert_eq!(
        prepared
            .bytecode
            .function_registry
            .functions
            .values()
            .filter(|function| function.display_name == "inc")
            .count(),
        1,
        "semantic registry should retire the old definition"
    );
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "12"
    }));
}

#[test]
fn session_semantic_registry_retires_replaced_source_group() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction z = inc(x)\n  z = x + 1;\nend\nfunction z = dec(x)\n  z = x - 1;\nend",
    )
    .expect("define source function group");
    let published = session.published_function_registry_for_testing();
    assert!(published.resolve_name("inc").is_some());
    assert!(published.resolve_name("dec").is_some());
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction z = inc(x)\n  z = x + 10;\nend",
    )
    .expect("replace one function from group");

    let prepared = session
        .compile_input("y = inc(2);")
        .expect("compile using replacement function");
    assert!(
        prepared
            .bytecode
            .function_registry
            .resolve_name("inc")
            .is_some(),
        "replacement function should remain in semantic registry"
    );
    assert!(
        prepared
            .bytecode
            .function_registry
            .resolve_name("dec")
            .is_none(),
        "other functions from the replaced source should be retired"
    );
    let outcome =
        execute_text_request(&mut session, "y = inc(2);").expect("call the replacement body");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "12"
    }));
}

#[test]
fn local_function_multi_output_with_cell_expansion_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source =
        "C = {2}; [a, b] = pair(C{:});\nfunction [x, y] = pair(n)\n  x = n;\n  y = n + 1;\nend";
    let prepared = session
        .compile_input(source)
        .expect("compile local multi-output expansion call");
    assert!(
        prepared.bytecode.layout.is_some(),
        "local multi-output expansion should compile through semantic HIR/MIR/VM"
    );
    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "a")
            && upsert.value.to_string() == "2"
    }));
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "b")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn struct_member_access_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "s = struct(); s.a = 3; y = s.a;";
    let prepared = session
        .compile_input(source)
        .expect("compile struct member access");
    assert!(
        prepared.bytecode.layout.is_some(),
        "struct member access should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn nested_struct_member_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "s = struct(); s.a.b = 3; y = s.a.b;";
    let prepared = session
        .compile_input(source)
        .expect("compile nested struct member assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "nested struct member assignment should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "3"
    }));
}

#[test]
fn nested_dynamic_member_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "s = struct(); name = 'a'; s.(name).b = 4; y = s.a.b;";
    let prepared = session
        .compile_input(source)
        .expect("compile nested dynamic member assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "nested dynamic member assignment should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "4"
    }));
}

#[test]
fn indexed_cell_member_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {struct()}; C{1}.a = 5; y = C{1}.a;";
    let prepared = session
        .compile_input(source)
        .expect("compile indexed cell member assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "indexed cell member assignment should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "5"
    }));
}

#[test]
fn cell_member_access_requires_indexing_the_cell_contents() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {struct(), struct()}; C{1}.a = 5; C{2}.a = 6; D = C.a;";
    let prepared = session
        .compile_input(source)
        .expect("compile cell member access");
    assert!(
        prepared.bytecode.layout.is_some(),
        "cell member access should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert_eq!(outcome.diagnostics.len(), 1);
    assert_eq!(outcome.diagnostics[0].code, "RunMat:LoadMember");
    let verification = execute_text_request(
        &mut session,
        "assert(iscell(C)); assert(C{1}.a == 5); assert(C{2}.a == 6);",
    )
    .expect("inspect the preserved cells after rejection");
    assert!(!verification.has_errors(), "{:?}", verification.diagnostics);
}

#[test]
fn cell_member_assignment_does_not_reclassify_cells_as_structure_arrays() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {struct(), struct()}; C.a = 9;";
    let prepared = session
        .compile_input(source)
        .expect("compile cell member assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "cell member assignment should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert_eq!(outcome.diagnostics.len(), 1);
    assert_eq!(outcome.diagnostics[0].code, "RunMat:StoreMember");
    let verification = execute_text_request(
        &mut session,
        "assert(iscell(C)); assert(isempty(fieldnames(C{1}))); assert(isempty(fieldnames(C{2})));",
    )
    .expect("inspect the unchanged cells after rejection");
    assert!(!verification.has_errors(), "{:?}", verification.diagnostics);
}

#[test]
fn indexed_cell_end_offset_member_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "C = {struct(), struct(), struct()}; C{end-1}.a = 7; y = C{2}.a;";
    let prepared = session
        .compile_input(source)
        .expect("compile indexed cell end-offset member assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "indexed cell end-offset member assignment should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "7"
    }));
}

#[test]
fn scalar_struct_paren_member_assignment_uses_semantic_vm() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "s = struct(); s(1).a = 5; y = s(1).a;
        for k=1:2, results(k)=struct('passed',k); end
        assert(isequal([results.passed],[1 2]));";
    let prepared = session
        .compile_input(source)
        .expect("compile scalar struct paren member assignment");
    assert!(
        prepared.bytecode.layout.is_some(),
        "scalar struct paren member assignment should compile through semantic HIR/MIR/VM"
    );

    let outcome = execute_text_request(&mut session, source).expect("exec succeeds");
    assert!(outcome.workspace_delta.upserts.iter().any(|upsert| {
        matches!(&upsert.key, abi::WorkspaceBindingKey::Interactive { name, .. } if name.0 == "y")
            && upsert.value.to_string() == "5"
    }));
}

#[test]
fn workspace_reports_datetime_array_shape() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "d = datetime([739351; 739352], 'ConvertFrom', 'datenum');",
    )
    .expect("exec succeeds");
    let entry = block_on(session.materialize_variable(
        WorkspaceMaterializeTarget::Name("d".to_string()),
        WorkspaceMaterializeOptions::default(),
    ))
    .expect("workspace entry for d");
    assert_eq!(entry.class_name, "datetime");
    assert_eq!(entry.shape, vec![2, 1]);
}

#[test]
fn workspace_state_roundtrip_replace_only() {
    let mut source_session = RunMatSession::with_options(false, false).expect("session init");
    let _ =
        execute_text_request(&mut source_session, "x = 42; y = [1, 2, 3];").expect("exec succeeds");

    let bytes = block_on(source_session.export_workspace_state(WorkspaceExportMode::Force))
        .expect("workspace export")
        .expect("workspace bytes");

    let mut restore_session = RunMatSession::with_options(false, false).expect("session init");
    let _ = execute_text_request(&mut restore_session, "z = 99;").expect("seed workspace");
    restore_session
        .import_workspace_state(&bytes)
        .expect("workspace import");

    let _restored =
        execute_text_request(&mut restore_session, "r = x + y(2);").expect("post-import exec");

    let x = block_on(restore_session.materialize_variable(
        WorkspaceMaterializeTarget::Name("x".to_string()),
        WorkspaceMaterializeOptions::default(),
    ))
    .expect("x should exist after import");
    assert_eq!(x.name, "x");

    let y = block_on(restore_session.materialize_variable(
        WorkspaceMaterializeTarget::Name("y".to_string()),
        WorkspaceMaterializeOptions::default(),
    ))
    .expect("y should exist after import");
    assert_eq!(y.name, "y");

    let z = block_on(restore_session.materialize_variable(
        WorkspaceMaterializeTarget::Name("z".to_string()),
        WorkspaceMaterializeOptions::default(),
    ));
    match z {
        Ok(value) => panic!(
            "replace-only import should drop stale z variable, but materialized: {:?}",
            value.name
        ),
        Err(err) => assert_eq!(err.to_string(), "Variable 'z' not found in workspace"),
    }
}

#[test]
fn workspace_state_import_rejects_invalid_payload() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let err = session
        .import_workspace_state(&[1, 2, 3, 4])
        .expect_err("invalid payload should be rejected");
    let runtime_err = err
        .downcast_ref::<runmat_runtime::RuntimeError>()
        .expect("error should preserve runtime replay details");
    assert_eq!(
        runtime_err.identifier(),
        Some("RunMat:ReplayDecodeFailed"),
        "invalid payload should map to replay decode identifier"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn generic_native_entry_publication_reuses_exact_units_and_invalidates_only_dependencies() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "seed = 0;\nfunction y = cacheDependency(x)\ny = x + 1;\nend",
    )
    .expect("define first dependency");

    let source = ExecutableSource::new(
        "core-native-cache-test@1",
        "nativeCacheCaller.m",
        "function y = nativeCacheCaller(x)\ny = cacheDependency(x);\nend\n",
    );
    let first_unit = block_on(session.compile_executable_unit(source.clone(), None))
        .expect("compile first unit");
    let published_function = first_unit
        .functions()
        .resolve_name("nativeCacheCaller")
        .expect("published function identity");
    let analysis_function = first_unit
        .functions()
        .get(published_function)
        .unwrap()
        .portable_function;
    assert!(first_unit.mir().bodies.contains_key(&published_function));
    assert!(first_unit.analysis().function(analysis_function).is_some());
    assert!(first_unit
        .vm_layout()
        .functions
        .contains_key(&published_function));
    let published_portable_function = first_unit
        .functions()
        .get(published_function)
        .expect("published function body")
        .portable_function;
    let envelope = first_unit
        .portable_envelope_for(Some("nativeCacheCaller"))
        .expect("portable product");
    assert_eq!(
        first_unit
            .functions()
            .get(published_function)
            .expect("published function body")
            .binding_origin,
        Some(
            runmat_execution::FunctionBindingOrigin::from_revision(
                &envelope.manifest.identity.program,
                published_portable_function,
            )
            .expect("published immutable origin")
        )
    );
    assert_eq!(
        envelope.manifest.identity.entrypoint_function.unwrap(),
        published_portable_function
    );
    assert_eq!(
        runmat_vm::admit_executable_unit(
            &envelope
                .canonical_bytes()
                .expect("canonical portable bytes")
        )
        .expect("admit portable product")
        .entrypoint_origin()
        .expect("admitted exact entrypoint"),
        runmat_execution::FunctionBindingOrigin::from_revision(
            &envelope.manifest.identity.program,
            published_portable_function,
        )
        .expect("entrypoint origin")
    );
    let mut mismatched_entrypoint = envelope.clone();
    mismatched_entrypoint.manifest.identity.entrypoint_function = Some(
        runmat_types::ProgramFunctionId(published_portable_function.0.saturating_add(10_000)),
    );
    let mismatch = runmat_vm::admit_executable_unit(
        &mismatched_entrypoint
            .canonical_bytes()
            .expect("canonical mismatched portable bytes"),
    )
    .expect_err("manifest entrypoint must match the admitted body");
    assert!(mismatch
        .to_string()
        .contains("executable entrypoint identity disagrees"));
    let invocation = ProcedureInvocation {
        target: ProcedureTarget::Function("nativeCacheCaller".into()),
        arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(2.0)]),
        requested_outputs: 1,
    };
    let first = block_on(session.invoke_executable(
        &first_unit,
        invocation.clone(),
        &InvocationControl::default().force_generic_native(),
    ))
    .expect("invoke first publication");
    assert_single_output(&first, runmat_value::Value::Num(3.0));
    assert_eq!(session.generic_native_cache_counts(), (1, 1));

    let repeated = block_on(session.invoke_executable(
        &first_unit,
        invocation.clone(),
        &InvocationControl::default().force_generic_native(),
    ))
    .expect("reuse exact publication");
    assert_eq!(repeated, first);
    assert_eq!(session.generic_native_cache_counts(), (1, 1));

    execute_text_request(
        &mut session,
        "seed = 0;\nfunction y = unrelatedNativeCacheFunction(x)\ny = x * 2;\nend",
    )
    .expect("publish unrelated definition");
    let after_unrelated = block_on(session.invoke_executable(
        &first_unit,
        invocation.clone(),
        &InvocationControl::default().force_generic_native(),
    ))
    .expect("reuse after unrelated definition");
    assert_eq!(after_unrelated, first);
    assert_eq!(session.generic_native_cache_counts(), (1, 1));

    execute_text_request(
        &mut session,
        "seed = 0;\nfunction y = cacheDependency(x)\ny = x + 10;\nend",
    )
    .expect("redefine exact dependency");
    assert_eq!(session.generic_native_cache_counts(), (1, 0));

    let second_unit = block_on(session.compile_executable_unit(source, None))
        .expect("compile unit after dependency redefinition");
    let second = block_on(session.invoke_executable(
        &second_unit,
        invocation,
        &InvocationControl::default().force_generic_native(),
    ))
    .expect("invoke replacement publication");
    assert_single_output(&second, runmat_value::Value::Num(12.0));
    assert_eq!(session.generic_native_cache_counts(), (2, 1));
}

#[test]
fn executable_function_interface_preserves_source_parameters_and_static_facts() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = ExecutableSource::new(
        "function-interface-test@1",
        "signals.m",
        "function y = signals(amplitude, width)\narguments\n  amplitude (1,1) double\n  width (1,1) double = 0.5\nend\ny = amplitude * width;\nend\n",
    );
    let unit = block_on(session.compile_executable_unit(source, None)).expect("compile unit");
    let interface = unit
        .primary_function_interface("signals")
        .expect("primary function interface");

    assert_eq!(
        interface
            .inputs
            .iter()
            .map(|input| (input.name.as_str(), input.arity))
            .collect::<Vec<_>>(),
        vec![
            ("amplitude", runmat_types::OperationParameterArity::Required),
            ("width", runmat_types::OperationParameterArity::Optional),
        ]
    );
    assert_eq!(interface.outputs.len(), 1);
    assert!(unit.primary_function_interface("missing").is_err());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn portable_entrypoint_rejects_matching_function_id_from_another_revision() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = ExecutableSource::new(
        "entrypoint-origin-test@1",
        "entrypointOrigin.m",
        "function y = entrypointOrigin(x)\ny = x + 1;\nend\n",
    );
    let unit = block_on(session.compile_executable_unit(source, None))
        .expect("compile canonical executable unit");
    let mut envelope = unit
        .portable_envelope_for(Some("entrypointOrigin"))
        .expect("portable function product");
    let portable_function = envelope.manifest.identity.entrypoint_function.unwrap();
    let wrong_revision = runmat_execution::ProgramRevision::new(
        *envelope.manifest.identity.program.graph_digest(),
        runmat_execution::Digest::sha256(b"different-entrypoint-source-revision"),
        envelope.manifest.identity.program.environment(),
    )
    .expect("valid distinct revision");
    let wrong_origin =
        runmat_execution::FunctionBindingOrigin::from_revision(&wrong_revision, portable_function)
            .expect("valid wrong-revision origin");

    let payload = envelope
        .payloads
        .iter_mut()
        .find(|payload| payload.kind == runmat_execution::ExecutableComponentKind::FunctionRegistry)
        .expect("function registry payload");
    let mut registry: runmat_vm::FunctionRegistry =
        serde_json::from_slice(&payload.bytes).expect("canonical function registry");
    let function = registry
        .resolve_name("entrypointOrigin")
        .expect("entrypoint function");
    let body = registry
        .functions
        .get_mut(&function)
        .expect("entrypoint body");
    assert_eq!(body.portable_function, portable_function);
    body.binding_origin = Some(wrong_origin);
    payload.bytes = serde_json::to_vec(&registry).expect("re-encode function registry");
    let descriptor = envelope
        .manifest
        .components
        .iter_mut()
        .find(|descriptor| {
            descriptor.kind == runmat_execution::ExecutableComponentKind::FunctionRegistry
        })
        .expect("function registry descriptor");
    *descriptor = runmat_execution::ExecutableComponentDescriptor::from_payload(
        descriptor.kind,
        descriptor.schema_version,
        &payload.bytes,
    )
    .expect("updated function registry descriptor");

    let error = runmat_vm::admit_executable_unit(
        &envelope
            .canonical_bytes()
            .expect("canonical mismatched executable"),
    )
    .expect_err("matching portable ID from another revision is not entrypoint authority");
    assert!(
        error
            .to_string()
            .contains("executable entrypoint identity disagrees with its admitted function body: original origin is absent"),
        "{error}"
    );
}

/// File-local functions stay in their source module and publish no global
/// name. Select one from a decoded registry by its module-scoped display name.
pub(crate) fn local_function_named(
    registry: &runmat_vm::FunctionRegistry,
    name: &str,
) -> Option<runmat_hir::FunctionId> {
    let mut matches = registry
        .functions
        .values()
        .filter(|function| !function.publishes_global_name() && function.display_name == name)
        .map(|function| function.function);
    let selected = matches.next();
    assert!(
        matches.next().is_none(),
        "local function {name} is ambiguous"
    );
    selected
}

#[test]
fn portable_product_preserves_and_validates_explicit_interop_contract() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "core-interop-manifest-test@1",
            "interop_manifest.m",
            "answer = localPlusOne(41);\nfunction output = localPlusOne(input)\noutput = input + 1;\nend\n",
        ),
        None,
    ))
    .expect("compile portable unit");
    let interop = runmat_types::InteropManifest {
        schema_version: runmat_types::INTEROP_MANIFEST_SCHEMA_VERSION,
        foreign_types: Vec::new(),
        adapters: vec![runmat_types::ForeignAdapterRequirement {
            adapter: runmat_types::ForeignAdapterId::new("native-test").unwrap(),
            minimum_version: 1,
            capabilities: runmat_types::CapabilitySet(std::collections::BTreeSet::from([
                runmat_types::CapabilityRequirement::NativeCode,
            ])),
            execution_stack: runmat_types::ExecutionStackRequirement::Process,
            artifact_identities: vec![runmat_types::ForeignArtifactIdentity::new(
                "native-test:fixture",
            )
            .unwrap()],
        }],
        adapter_contracts: Vec::new(),
    };

    let first = unit
        .portable_envelope_for_with_interop(None, interop.clone())
        .expect("explicit interop product");
    let second = unit
        .portable_envelope_for_with_interop(None, interop.clone())
        .expect("deterministic explicit interop product");
    assert_eq!(first.manifest.interop, interop);
    assert_eq!(
        first.manifest.identity.entrypoint_kind,
        runmat_execution::ExecutableEntrypointKind::Script
    );
    let registry_payload = first
        .component(runmat_execution::ExecutableComponentKind::FunctionRegistry)
        .expect("script function registry");
    let registry: runmat_vm::FunctionRegistry =
        serde_json::from_slice(&registry_payload.bytes).expect("decode script function registry");
    assert!(registry.resolve_name("localPlusOne").is_none());
    assert!(local_function_named(&registry, "localPlusOne").is_some());
    assert!(registry.functions.values().all(|function| {
        Some(function.portable_function) != first.manifest.identity.entrypoint_function
    }));
    assert!(first
        .manifest
        .capabilities
        .0
        .contains(&runmat_types::CapabilityRequirement::ForeignRuntime));
    assert!(first
        .manifest
        .capabilities
        .0
        .contains(&runmat_types::CapabilityRequirement::NativeCode));
    assert_eq!(
        first.canonical_bytes().unwrap(),
        second.canonical_bytes().unwrap()
    );
    let admitted_script = runmat_vm::admit_executable_unit(
        &first
            .canonical_bytes()
            .expect("canonical script executable"),
    )
    .expect("admit script executable with its synthetic body identity");
    assert_eq!(
        admitted_script.entrypoint_origin().unwrap(),
        runmat_execution::FunctionBindingOrigin::from_revision(
            &first.manifest.identity.program,
            first.manifest.identity.entrypoint_function.unwrap(),
        )
        .unwrap()
    );

    let mut invalid = first.manifest.interop;
    invalid.schema_version += 1;
    assert!(unit
        .portable_envelope_for_with_interop(None, invalid)
        .unwrap_err()
        .contains("interop.schema_version"));
}

#[test]
fn portable_product_binds_explicit_accelerator_requirements_from_analysis() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "core-accelerator-manifest-test@1",
            "accelerator_manifest.m",
            "function output = onDevice(input)\noutput = gpuArray(input);\nend\n",
        ),
        None,
    ))
    .expect("compile accelerator unit");

    let envelope = unit
        .portable_envelope_for(Some("onDevice"))
        .expect("portable accelerator product");
    assert!(envelope
        .manifest
        .capabilities
        .0
        .contains(&runmat_types::CapabilityRequirement::Accelerator));
    let function = unit
        .functions()
        .resolve_name("onDevice")
        .and_then(|function| unit.functions().get(function))
        .expect("compiled function");
    assert!(function
        .capabilities
        .0
        .contains(&runmat_types::CapabilityRequirement::Accelerator));
    let requests = runmat_execution::resource::accelerator_requirements_for_capabilities(
        &envelope.manifest.capabilities,
    )
    .expect("typed accelerator requirements");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].class.as_str(), "gpu");
    assert_eq!(requests[0].count, 1);
    assert!(requests[0].provider.is_none());
}

#[test]
fn portable_product_preserves_analyzed_parfor_contracts() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "core-parfor-manifest-test@1",
            "parallel_manifest.m",
            "input = ones(1, 4); output = zeros(1, 4); parfor (index = 1:4, 2); output(index) = input(index); end;\n",
        ),
        None,
    ))
    .expect("compile portable unit");

    let envelope = unit.portable_envelope().expect("portable parallel product");
    assert_eq!(envelope.manifest.parallel.parfor_regions.len(), 1);
    assert_eq!(
        envelope.manifest.parallel.parfor_regions[0].maximum_workers,
        Some(runmat_types::LabCount(2))
    );
    let executable = unit
        .bytecode()
        .parfor_regions
        .first()
        .expect("compiled parfor executable");
    assert_eq!(
        executable.contract,
        envelope.manifest.parallel.parfor_regions[0]
    );
    assert_ne!(executable.header.pc, executable.body.pc);
    assert_ne!(executable.header.pc, executable.exit.pc);
    assert_eq!(
        executable
            .variables
            .iter()
            .find(|variable| variable.contract.value == executable.contract.loop_variable)
            .map(|variable| variable.slot),
        Some(executable.loop_slot)
    );
    envelope
        .manifest
        .validate()
        .expect("parallel contract remains valid in the executable manifest");
    let mut altered = envelope.clone();
    altered.manifest.parallel.parfor_regions[0].maximum_workers = Some(runmat_types::LabCount(3));
    let altered = altered
        .canonical_bytes()
        .expect("structurally valid altered parallel manifest");
    let error = runmat_vm::admit_executable_unit(&altered)
        .expect_err("worker must reject a manifest that differs from compiled parfor bytecode");
    assert!(
        error
            .to_string()
            .contains("selected parfor manifest differs from its compiled region contracts"),
        "unexpected parallel import error: {error}"
    );
}

#[test]
fn parfor_break_is_rejected_before_execution() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let error = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "core-parfor-legality-test@1",
            "parallel_legality.m",
            "parfor index = 1:2; break; end;\n",
        ),
        None,
    ))
    .expect_err("an unclassified parfor must not produce executable bytecode");
    let rendered = error.to_string();
    assert!(
        rendered.contains("break cannot leave a parfor region"),
        "unexpected parfor compilation error: {rendered}"
    );
}

#[test]
fn parfor_has_a_deterministic_serial_execution_fallback() {
    for source in [
        "total = 0; parfor index = 1:4; total = total + index; end;",
        "total = 0; parfor (index = 1:4, 0); total = total + index; end;",
    ] {
        let mut session = RunMatSession::with_options(false, false).expect("session init");
        execute_text_request(&mut session, source)
            .expect("execute parfor through serial scheduler fallback");
        assert_eq!(
            session.get_variables().unwrap().get("total"),
            Some(&runmat_value::Value::Num(10.0)),
            "serial parfor source: {source}"
        );
    }
}

#[test]
fn spmd_executes_in_an_isolated_rank_context_and_retains_composite_outputs() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(&mut session,
        "spmd(0); localValue = spmdIndex()+spmdSize(); end; assert(localValue{1}==2); assert(isempty(gcp('nocreate')));",
    ).expect("local SPMD retains one entry without creating a pool");
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "core-spmd-test@1",
            "spmd_test.m",
            "spmd; workerIndex = spmdIndex(); workerCount = spmdSize(); labBarrier(); end;",
        ),
        None,
    ))
    .expect("compile compiler-bound SPMD region");
    assert_eq!(unit.bytecode().spmd_regions[0].outputs.len(), 2);
    execute_text_request(
        &mut session,
        "spmd; workerIndex = spmdIndex(); workerCount = spmdSize(); labBarrier(); end;",
    )
    .expect("execute compiler-bound SPMD region");

    let variables = session.get_variables().unwrap();
    let Some(runmat_value::Value::Composite(index)) = variables.get("workerIndex") else {
        panic!(
            "SPMD worker index must leave a Composite in the driver workspace: {:?}",
            variables
        );
    };
    let Some(runmat_value::Value::Composite(count)) = variables.get("workerCount") else {
        panic!("SPMD worker count must leave a Composite in the driver workspace");
    };
    assert_eq!(index.gang.labs, runmat_types::LabCount(1));
    assert_eq!(count.gang, index.gang);
    assert_eq!(count.owner_region, index.owner_region);
    assert_ne!(count.id, index.id);
}

#[test]
fn modern_spmd_point_to_point_surface_executes_through_typed_bytecode() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "spmd; spmdSend(0x0020000000000001u64, 1, 7); [received, source, tag] = spmdReceive(\"any\", 7); exchanged = spmdSendReceive(1, 1, uint16(5)); total = spmdPlus(uint32(2)); spmdBarrier(); end;",
    )
    .expect("execute modern SPMD point-to-point and reduction operations");
    for name in ["received", "source", "tag", "exchanged", "total"] {
        assert!(
            matches!(
                session.get_variables().unwrap().get(name),
                Some(runmat_value::Value::Composite(_))
            ),
            "{name} must be retained as a compiler-declared Composite output: {:?}",
            session.get_variables().unwrap()
        );
    }
    execute_text_request(
        &mut session,
        "receivedValue = received{1}; sourceValue = source{1}; tagValue = tag{1}; exchangedValue = exchanged{1}; totalValue = total{1};",
    )
    .expect("read retained Composite entries through explicit driver indexing");
    let variables = session.get_variables().unwrap();
    assert_eq!(
        variables.get("receivedValue"),
        Some(&runmat_value::Value::Int(runmat_value::IntValue::U64(
            9_007_199_254_740_993,
        )))
    );
    assert_eq!(
        variables.get("sourceValue"),
        Some(&runmat_value::Value::Num(1.0))
    );
    assert_eq!(
        variables.get("tagValue"),
        Some(&runmat_value::Value::Int(runmat_value::IntValue::U64(7)))
    );
    assert_eq!(
        variables.get("exchangedValue"),
        Some(&runmat_value::Value::Int(runmat_value::IntValue::U16(5)))
    );
    assert_eq!(
        variables.get("totalValue"),
        Some(&runmat_value::Value::Int(runmat_value::IntValue::U32(2)))
    );
}

#[test]
fn modern_and_legacy_spmd_aggregate_surfaces_use_runtime_language_semantics() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = "spmd; modernCat = spmdCat(uint16([1, 2]), 2); modernReduce = spmdReduce(@plus, uint32(3)); legacyCat = gcat(int16([4, 5]), 2, 1); legacyReduce = gop(@plus, uint64(6), 1); end;";
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new("core-spmd-aggregate-test@1", "aggregate_spmd.m", source),
        None,
    ))
    .expect("compile aggregate SPMD surface");
    assert_eq!(unit.bytecode().spmd_regions[0].outputs.len(), 4);
    let outcome = execute_text_request(&mut session, source)
        .expect("execute rank-ordered concatenation and callable reductions");
    assert!(
        outcome.diagnostics.is_empty(),
        "aggregate SPMD execution diagnostics: {:?}",
        outcome.diagnostics
    );
    for name in ["modernCat", "modernReduce", "legacyCat", "legacyReduce"] {
        assert!(
            matches!(
                session.get_variables().unwrap().get(name),
                Some(runmat_value::Value::Composite(_))
            ),
            "{name} must be retained as a Composite output: {:?}",
            session.get_variables().unwrap()
        );
    }
    execute_text_request(
        &mut session,
        "modernCatValue = modernCat{1}; modernReduceValue = modernReduce{1}; legacyCatValue = legacyCat{1}; legacyReduceValue = legacyReduce{1};",
    )
    .expect("read aggregate Composite entries");
    let variables = session.get_variables().unwrap();
    assert_eq!(
        variables.get("modernCatValue"),
        Some(&runmat_value::Value::Tensor(
            runmat_value::Tensor::new_integer(
                runmat_value::IntegerStorage::U16(vec![1, 2]),
                vec![1, 2],
            )
            .unwrap()
        ))
    );
    assert_eq!(
        variables.get("modernReduceValue"),
        Some(&runmat_value::Value::Int(runmat_value::IntValue::U32(3)))
    );
    assert_eq!(
        variables.get("legacyCatValue"),
        Some(&runmat_value::Value::Tensor(
            runmat_value::Tensor::new_integer(
                runmat_value::IntegerStorage::I16(vec![4, 5]),
                vec![1, 2],
            )
            .unwrap()
        ))
    );
    assert_eq!(
        variables.get("legacyReduceValue"),
        Some(&runmat_value::Value::Int(runmat_value::IntValue::U64(6)))
    );
}

#[test]
fn local_multi_rank_spmd_preserves_rank_order_and_collective_results() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.install_execution_services(std::rc::Rc::new(InProcessMultiLabExecutionService::new(3)));
    let outcome = execute_text_request(
        &mut session,
        "pool = parpool(3); spmd; labNumber = spmdIndex(); joined = spmdCat(uint16(labNumber), 2); total = spmdReduce(@plus, uint32(labNumber)); end;",
    )
    .expect("execute a three-rank SPMD region");
    assert!(outcome.diagnostics.is_empty(), "{:?}", outcome.diagnostics);
    for name in ["labNumber", "joined", "total"] {
        assert!(
            matches!(
                session.get_variables().unwrap().get(name),
                Some(runmat_value::Value::Composite(_))
            ),
            "{name} must be retained as a compiler-declared Composite output: {:?}",
            session.get_variables().unwrap()
        );
    }
    execute_text_request(
        &mut session,
        "firstRank = labNumber{1}; secondRank = labNumber{2}; thirdRank = labNumber{3}; joinedValue = joined{1}; totalValue = total{1};",
    )
    .expect("read rank-ordered multi-lab Composite entries");
    execute_text_request(&mut session,"c = Composite(pool,[2 3]); c{1}=10; c{2}=11; c{3}=12; spmd; localResult=c+spmdIndex(); end; assert(localResult{1}==11 && localResult{2}==13 && localResult{3}==15);").expect("select one assigned entry on each worker");
    assert!(execute_text_request(&mut session, "c{4}=99;").is_err());
    execute_text_request(&mut session, "assert(c{3}==12);")
        .expect("invalid writes preserve valid entries");
    let variables = session.get_variables().unwrap();
    assert_eq!(
        variables.get("firstRank"),
        Some(&runmat_value::Value::Num(1.0))
    );
    assert_eq!(
        variables.get("secondRank"),
        Some(&runmat_value::Value::Num(2.0))
    );
    assert_eq!(
        variables.get("thirdRank"),
        Some(&runmat_value::Value::Num(3.0))
    );
    assert_eq!(
        variables.get("joinedValue"),
        Some(&runmat_value::Value::Tensor(
            runmat_value::Tensor::new_integer(
                runmat_value::IntegerStorage::U16(vec![1, 2, 3]),
                vec![1, 3],
            )
            .unwrap()
        ))
    );
    assert_eq!(
        variables.get("totalValue"),
        Some(&runmat_value::Value::Int(runmat_value::IntValue::U32(6)))
    );
}

#[test]
fn spmd_context_names_share_one_rank_and_size_contract() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.install_execution_services(std::rc::Rc::new(InProcessMultiLabExecutionService::new(2)));
    execute_text_request(
        &mut session,
        "serialIndex = spmdIndex(); serialSize = spmdSize(); pool = parpool(2); spmd; rank = labindex; count = numlabs; end; firstRank = rank{1}; secondRank = rank{2}; firstCount = count{1}; secondCount = count{2};",
    )
    .expect("execute compatible SPMD context names");

    let variables = session.get_variables().unwrap();
    for (name, expected) in [
        ("serialIndex", 1.0),
        ("serialSize", 1.0),
        ("firstRank", 1.0),
        ("secondRank", 2.0),
        ("firstCount", 2.0),
        ("secondCount", 2.0),
    ] {
        assert_eq!(
            variables.get(name),
            Some(&runmat_value::Value::Num(expected)),
            "{name}"
        );
    }
}

#[test]
fn local_spmd_reports_a_typed_collective_deadlock_without_a_timeout() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.install_execution_services(std::rc::Rc::new(InProcessMultiLabExecutionService::new(2)));
    let outcome = execute_text_request(
        &mut session,
        "pool = parpool(2); spmd(2); if spmdIndex() == 1; value = spmdReceive(2, 7); else; spmdBarrier(); end; end;",
    )
    .expect("deadlocked SPMD execution returns a structured diagnostic");
    assert!(
        outcome.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == "RunMat:parallel:Collective"
                && diagnostic.message.contains("SPMD collective deadlock")
                && diagnostic.message.contains("waits for labs")
        }),
        "{:?}",
        outcome.diagnostics
    );
}

#[test]
fn local_spmd_detects_a_collective_wait_after_its_peer_finishes() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.install_execution_services(std::rc::Rc::new(InProcessMultiLabExecutionService::new(2)));
    let outcome = execute_text_request(
        &mut session,
        "pool = parpool(2); spmd(2); if spmdIndex() == 1; value = spmdReceive(2, 7); else; value = uint16(2); end; end;",
    )
    .expect("completed-peer deadlock returns a structured diagnostic");
    assert!(
        outcome.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == "RunMat:parallel:Collective"
                && diagnostic.message.contains("SPMD collective deadlock")
                && diagnostic.message.contains("completed labs 2")
        }),
        "{:?}",
        outcome.diagnostics
    );
}

#[test]
fn local_spmd_preserves_the_originating_rank_failure_while_releasing_waiting_peers() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.install_execution_services(std::rc::Rc::new(InProcessMultiLabExecutionService::new(2)));
    let outcome = execute_text_request(
        &mut session,
        "pool = parpool(2); spmd(2); if spmdIndex() == 1; value = spmdReceive(2, 7); else; values = [1, 2]; value = values(3); end; end;",
    )
    .expect("a rank failure returns a structured diagnostic without stranding its peer");
    assert!(
        outcome.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == "RunMat:IndexOutOfBounds"
                && diagnostic.message.contains("out of bounds")
        }),
        "originating failure was not retained: {:?}",
        outcome.diagnostics
    );
    assert!(
        outcome
            .diagnostics
            .iter()
            .all(|diagnostic| diagnostic.code != "RunMat:parallel:Collective"),
        "peer termination replaced the originating rank failure: {:?}",
        outcome.diagnostics
    );
}

#[test]
fn distributed_values_preserve_typed_local_storage_through_compiler_lowering() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "source = uint64([1, 9007199254740993]); value = distributed(source); local = getLocalPart(value);",
    )
    .expect("execute compiler-bound distributed operations");
    let variables = session.get_variables().unwrap();
    assert!(matches!(
        variables.get("value"),
        Some(runmat_value::Value::Distributed(_))
    ));
    assert_eq!(variables.get("local"), variables.get("source"));
}

#[test]
fn distributed_builtin_mapping_retains_partition_facts_in_the_compiled_unit() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "core-distributed-fact-test@1",
            "mappedDistributed.m",
            "function y = mappedDistributed(); source = distributed(int16([-1, 2])); y = abs(source); end",
        ),
        None,
    ))
    .expect("compile distributed mapping unit");
    let function = unit
        .functions()
        .resolve_name("mappedDistributed")
        .expect("mappedDistributed identity");
    let analysis = unit
        .analysis()
        .function(unit.functions().get(function).unwrap().portable_function)
        .expect("mappedDistributed analysis");
    let runmat_types::ValueKindFact::Distributed(distributed) = &analysis.outputs[0].kind else {
        panic!("mapped output must remain a distributed fact");
    };
    assert_eq!(
        distributed.value.kind,
        runmat_types::ValueKindFact::Numeric(runmat_types::NumericFact {
            class: runmat_types::NumericClass::Int16,
            domain: runmat_types::NumericDomain::Real,
        })
    );
    assert_eq!(
        distributed.value.shape,
        runmat_types::ShapeFact::from(vec![Some(1), Some(2)])
    );
}

#[test]
fn codistributor_factory_and_codistributed_inspection_use_canonical_runtime_values() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "defaultCodist = codistributor(); blockCodist = codistributor('2dbc', uint32([1, 1]), uint64(8)); completeCodist = codistributor1d(uint32(1), uint64(4), uint64([4, 1])); defaultComplete = isComplete(defaultCodist); complete = isComplete(completeCodist); plain = iscodistributed(uint16(7)); value = distributed(uint16([1, 2])); distributedFlag = iscodistributed(value);",
    )
    .expect("execute codistributor factory and handle inspection surface");
    let variables = session.get_variables().unwrap();
    assert!(matches!(
        variables.get("defaultCodist"),
        Some(runmat_value::Value::Object(object)) if object.class_name().is(runmat_types::StaticClassIdentity::new("codistributor1d"))
    ));
    assert!(matches!(
        variables.get("blockCodist"),
        Some(runmat_value::Value::Object(object)) if object.class_name().is(runmat_types::StaticClassIdentity::new("codistributor2dbc"))
    ));
    assert_eq!(
        variables.get("defaultComplete"),
        Some(&runmat_value::Value::Bool(false))
    );
    assert_eq!(
        variables.get("complete"),
        Some(&runmat_value::Value::Bool(true))
    );
    assert_eq!(
        variables.get("plain"),
        Some(&runmat_value::Value::Bool(false))
    );
    assert_eq!(
        variables.get("distributedFlag"),
        Some(&runmat_value::Value::Bool(true))
    );
}

#[test]
fn compatible_codistributed_client_construction_preserves_exact_indices() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "source = uint64([1, 9007199254740993]); value = codistributed(source); local = getLocalPart(value); indices = globalIndices(value, uint32(2), uint32(1)); [first, last] = globalIndices(value, uint32(2), uint32(1)); codist = getCodistributor(value);",
    )
    .expect("execute compatible client codistributed construction");
    let variables = session.get_variables().unwrap();
    assert_eq!(variables.get("local"), variables.get("source"));
    assert_eq!(
        variables.get("indices"),
        Some(&runmat_value::Value::Tensor(
            runmat_value::Tensor::new_integer(
                runmat_value::IntegerStorage::U64(vec![1, 2]),
                vec![1, 2],
            )
            .unwrap()
        ))
    );
    assert_eq!(
        variables.get("first"),
        Some(&runmat_value::Value::Int(runmat_value::IntValue::U64(1)))
    );
    assert_eq!(
        variables.get("last"),
        Some(&runmat_value::Value::Int(runmat_value::IntValue::U64(2)))
    );
    assert!(matches!(
        variables.get("codist"),
        Some(runmat_value::Value::Object(object)) if object.class_name().is(runmat_types::StaticClassIdentity::new("codistributor1d"))
    ));
}

#[test]
fn cooperative_codistributed_build_keeps_partition_payloads_worker_owned() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.install_execution_services(std::rc::Rc::new(InProcessMultiLabExecutionService::new(2)));
    execute_text_request(
        &mut session,
        "pool = parpool(2); spmd(2); if spmdIndex() == 1; local = uint64([1, 2]); onlyFirst = uint64([9, 10]); else; local = uint64([3, 4]); end; codist = codistributor1d(uint32(2), uint64([2, 2]), uint64([1, 4])); value = codistributed.build(local, codist); part = getLocalPart(value); indices = globalIndices(value, uint32(2)); end; assembled = gather(value); part1 = part{1}; part2 = part{2}; firstPartial = onlyFirst{1}; indices1 = indices{1}; indices2 = indices{2};",
    )
    .expect("build a codistributed value from worker-local partitions");
    let variables = session.get_variables().unwrap();
    assert!(matches!(
        variables.get("value"),
        Some(runmat_value::Value::Distributed(_))
    ));
    assert_eq!(
        variables.get("assembled"),
        Some(&runmat_value::Value::Tensor(
            runmat_value::Tensor::new_integer(
                runmat_value::IntegerStorage::U64(vec![1, 2, 3, 4]),
                vec![1, 4],
            )
            .unwrap()
        ))
    );
    for (name, values) in [
        ("part1", vec![1, 2]),
        ("part2", vec![3, 4]),
        ("firstPartial", vec![9, 10]),
    ] {
        assert_eq!(
            variables.get(name),
            Some(&runmat_value::Value::Tensor(
                runmat_value::Tensor::new_integer(
                    runmat_value::IntegerStorage::U64(values),
                    vec![1, 2],
                )
                .unwrap()
            ))
        );
    }
    for (name, values) in [("indices1", vec![1, 2]), ("indices2", vec![3, 4])] {
        assert_eq!(
            variables.get(name),
            Some(&runmat_value::Value::Tensor(
                runmat_value::Tensor::new_integer(
                    runmat_value::IntegerStorage::U64(values),
                    vec![1, 2],
                )
                .unwrap()
            ))
        );
    }
}

#[test]
fn cooperative_codistributed_construction_selects_the_typed_source_mode() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.install_execution_services(std::rc::Rc::new(InProcessMultiLabExecutionService::new(2)));
    let outcome = execute_text_request(
        &mut session,
        "pool = parpool(2); shared = uint64([1, 0x0020000000000001u64]); spmd(2); rank = spmdIndex(); local = uint64([10 * rank + 1, 10 * rank + 2]); codist = codistributor1d(uint32(2), uint64([1, 1]), uint64([1, 2])); replicated = codistributed(shared, codist); fromSecond = codistributed(local, uint32(2)); fromFirstWithCodist = codistributed(local, uint32(1), codist); end; replicatedValue = gather(replicated); secondValue = gather(fromSecond); firstValue = gather(fromFirstWithCodist);",
    )
    .expect("construct codistributed values through each worker-scoped source mode");
    assert!(
        outcome.diagnostics.is_empty(),
        "codistributed construction diagnostics: {:?}",
        outcome.diagnostics
    );
    let variables = session.get_variables().unwrap();
    for (name, expected) in [
        ("replicatedValue", vec![1, 9_007_199_254_740_993]),
        ("secondValue", vec![21, 22]),
        ("firstValue", vec![11, 12]),
    ] {
        assert_eq!(
            variables.get(name),
            Some(&runmat_value::Value::Tensor(
                runmat_value::Tensor::new_integer(
                    runmat_value::IntegerStorage::U64(expected),
                    vec![1, 2],
                )
                .unwrap()
            ))
        );
    }
}

#[test]
fn two_dimensional_global_indices_use_the_authoritative_block_cyclic_layout() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.install_execution_services(std::rc::Rc::new(InProcessMultiLabExecutionService::new(4)));
    execute_text_request(
        &mut session,
        "pool = parpool(4); source = uint64(reshape(1:16, 4, 4)); original = distributed(source); codist = codistributor2dbc(uint32([2, 2]), uint64(1), 'row', uint64([4, 4])); value = redistribute(original, codist); rows1 = globalIndices(value, uint32(1), uint32(1)); columns1 = globalIndices(value, uint32(2), uint32(1)); rows2 = globalIndices(value, uint32(1), uint32(2)); columns2 = globalIndices(value, uint32(2), uint32(2));",
    )
    .expect("inspect exact block-cyclic global indices");
    let variables = session.get_variables().unwrap();
    for (name, expected) in [
        ("rows1", vec![1, 3]),
        ("columns1", vec![1, 3]),
        ("rows2", vec![1, 3]),
        ("columns2", vec![2, 4]),
    ] {
        assert_eq!(
            variables.get(name),
            Some(&runmat_value::Value::Tensor(
                runmat_value::Tensor::new_integer(
                    runmat_value::IntegerStorage::U64(expected),
                    vec![1, 2],
                )
                .unwrap()
            ))
        );
    }
}

#[test]
fn global_indices_preserve_empty_partition_endpoints() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.install_execution_services(std::rc::Rc::new(InProcessMultiLabExecutionService::new(3)));
    let outcome = execute_text_request(
        &mut session,
        "pool = parpool(3); value = distributed(uint64(7)); indices = globalIndices(value, uint32(1), uint32(3)); [first, last] = globalIndices(value, uint32(1), uint32(3));",
    )
    .expect("inspect an empty distributed partition");
    assert!(outcome.diagnostics.is_empty(), "{:?}", outcome.diagnostics);
    let variables = session.get_variables().unwrap();
    assert_eq!(
        variables.get("indices"),
        Some(&runmat_value::Value::Tensor(
            runmat_value::Tensor::new_integer(
                runmat_value::IntegerStorage::U64(Vec::new()),
                vec![1, 0],
            )
            .unwrap()
        ))
    );
    assert_eq!(
        variables.get("first"),
        Some(&runmat_value::Value::Int(runmat_value::IntValue::U64(1)))
    );
    assert_eq!(
        variables.get("last"),
        Some(&runmat_value::Value::Int(runmat_value::IntValue::U64(0)))
    );
}

#[test]
fn distributed_builtin_policy_maps_admitted_operations_and_materializes_gather() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        r#"
        source = int16([-32768, 2]);
        distributedSource = distributed(source);
        mapped = abs(distributedSource);
        mappedAgain = abs(distributedSource);
        materialized = gather(mapped);
        plusCall = uplus(distributedSource);
        plusOperator = +distributedSource;
        minusCall = uminus(distributedSource);
        minusOperator = -distributedSource;
        assert(isequal(gather(plusCall), source));
        assert(isequal(gather(plusOperator), source));
        assert(isequal(gather(minusCall), int16([32767, -2])));
        assert(isequal(gather(minusOperator), int16([32767, -2])));
        root = groot();
        setappdata(root, 'payload', distributedSource);
        stored = getappdata(root, "payload");
        fields = getappdata(root);
        storedField = fields.payload;
        "#,
    )
    .expect("execute catalog-admitted distributed builtin operations");
    assert!(outcome.diagnostics.is_empty(), "{:?}", outcome.diagnostics);
    let variables = session.get_variables().unwrap();
    let Some(runmat_value::Value::Distributed(source)) = variables.get("distributedSource") else {
        panic!("distributedSource must retain a distributed handle");
    };
    let Some(runmat_value::Value::Distributed(mapped)) = variables.get("mapped") else {
        panic!("mapped must retain a distributed handle");
    };
    let Some(runmat_value::Value::Distributed(mapped_again)) = variables.get("mappedAgain") else {
        panic!("mappedAgain must retain a distributed handle");
    };
    for name in ["stored", "storedField"] {
        let Some(runmat_value::Value::Distributed(retrieved)) = variables.get(name) else {
            panic!("{name} must retain a distributed handle");
        };
        assert_eq!(retrieved, source, "AppData gathered or replaced the handle");
    }
    assert_eq!(mapped.scheme, source.scheme);
    assert_eq!(mapped.partition_count, source.partition_count);
    assert_eq!(mapped.pool, source.pool);
    assert!(mapped.generation > source.generation);
    assert_eq!(mapped_again, mapped);
    for name in ["plusCall", "plusOperator", "minusCall", "minusOperator"] {
        let Some(runmat_value::Value::Distributed(result)) = variables.get(name) else {
            panic!("{name} must retain a distributed handle");
        };
        assert_eq!(result.scheme, source.scheme);
        assert_eq!(result.partition_count, source.partition_count);
        assert_eq!(result.pool, source.pool);
        assert_eq!(result.value.kind, source.value.kind);
    }
    assert_eq!(
        mapped.value.kind,
        runmat_types::ValueKindFact::Numeric(runmat_types::NumericFact {
            class: runmat_types::NumericClass::Int16,
            domain: runmat_types::NumericDomain::Real,
        })
    );
    assert_eq!(
        variables.get("materialized"),
        Some(&runmat_value::Value::Tensor(
            runmat_value::Tensor::new_integer(
                runmat_value::IntegerStorage::I16(vec![i16::MAX, 2]),
                vec![1, 2],
            )
            .unwrap()
        ))
    );
}

#[test]
fn distributed_builtin_mapping_preserves_each_requested_log2_output() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "source = single([1, -3]); distributedSource = distributed(source); [fraction, exponent] = log2(distributedSource); gatheredFraction = gather(fraction); gatheredExponent = gather(exponent);",
    )
    .expect("execute two-output distributed log2");
    let variables = session.get_variables().unwrap();
    let Some(runmat_value::Value::Distributed(fraction)) = variables.get("fraction") else {
        panic!("fraction must retain a distributed handle");
    };
    let Some(runmat_value::Value::Distributed(exponent)) = variables.get("exponent") else {
        panic!("exponent must retain a distributed handle");
    };
    assert_ne!(fraction.id, exponent.id);
    assert_eq!(fraction.scheme, exponent.scheme);
    assert_eq!(
        variables
            .get("gatheredFraction")
            .and_then(|value| match value {
                runmat_value::Value::Tensor(tensor) => tensor.as_f32_slice(),
                _ => None,
            }),
        Some(&[0.5, -0.75][..])
    );
    assert_eq!(
        variables
            .get("gatheredExponent")
            .and_then(|value| match value {
                runmat_value::Value::Tensor(tensor) => tensor.as_f32_slice(),
                _ => None,
            }),
        Some(&[1.0, 2.0][..])
    );
}

#[test]
fn distributed_numeric_limit_like_preserves_class_without_materializing_the_prototype() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "floatingSource = distributed(single([1, 2])); floatingLimit = realmax(like=floatingSource); gatheredFloating = gather(floatingLimit); integerSource = distributed(uint64([1, 2])); integerLimit = intmax(like=integerSource); gatheredInteger = gather(integerLimit);",
    )
    .expect("execute distributed numeric limit like forms");
    let variables = session.get_variables().unwrap();
    let Some(runmat_value::Value::Distributed(floating)) = variables.get("floatingLimit") else {
        panic!("floating limit must retain a distributed handle");
    };
    let Some(runmat_value::Value::Distributed(integer)) = variables.get("integerLimit") else {
        panic!("integer limit must retain a distributed handle");
    };
    assert_eq!(floating.global_shape, vec![1, 1]);
    assert_eq!(integer.global_shape, vec![1, 1]);
    assert_eq!(
        floating.value.kind,
        runmat_types::ValueKindFact::Numeric(runmat_types::NumericFact {
            class: runmat_types::NumericClass::Single,
            domain: runmat_types::NumericDomain::Real,
        })
    );
    assert_eq!(
        integer.value.kind,
        runmat_types::ValueKindFact::Numeric(runmat_types::NumericFact {
            class: runmat_types::NumericClass::UInt64,
            domain: runmat_types::NumericDomain::Real,
        })
    );
    assert_eq!(
        variables
            .get("gatheredFloating")
            .and_then(|value| match value {
                runmat_value::Value::Tensor(tensor) => tensor.as_f32_slice(),
                _ => None,
            }),
        Some(&[f32::MAX][..])
    );
    assert_eq!(
        variables.get("gatheredInteger"),
        Some(&runmat_value::Value::Tensor(
            runmat_value::Tensor::new_integer(
                runmat_value::IntegerStorage::U64(vec![u64::MAX]),
                vec![1, 1],
            )
            .unwrap()
        ))
    );
}

#[test]
fn distributed_eps_maps_values_and_retains_scalar_like_owner() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "source = distributed(single([0, 1, 2])); mapped = eps(source); scalar = eps(like=source); mappedValues = gather(mapped); scalarValue = gather(scalar);",
    )
    .expect("execute both distributed eps forms");
    let variables = session.get_variables().unwrap();
    let Some(runmat_value::Value::Distributed(mapped)) = variables.get("mapped") else {
        panic!("eps(source) must retain a distributed handle");
    };
    let Some(runmat_value::Value::Distributed(scalar)) = variables.get("scalar") else {
        panic!("eps(like=source) must retain a distributed handle");
    };
    assert_eq!(mapped.global_shape, vec![1, 3]);
    assert_eq!(scalar.global_shape, vec![1, 1]);
    assert_eq!(mapped.owner, scalar.owner);
    assert_eq!(
        variables.get("mappedValues").and_then(|value| match value {
            runmat_value::Value::Tensor(tensor) => tensor.as_f32_slice(),
            _ => None,
        }),
        Some(&[f32::from_bits(1), f32::EPSILON, 2.0 * f32::EPSILON][..])
    );
    assert_eq!(
        variables.get("scalarValue").and_then(|value| match value {
            runmat_value::Value::Tensor(tensor) => tensor.as_f32_slice(),
            _ => None,
        }),
        Some(&[f32::EPSILON][..])
    );
}

#[test]
fn distributed_builtin_policy_rejects_unclassified_operations() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let outcome = execute_text_request(
        &mut session,
        "distributedSource = distributed([1, 2]); unsupported = full(distributedSource);",
    )
    .expect("executable code retains the runtime placement guard");
    assert!(outcome
        .diagnostics
        .iter()
        .any(|diagnostic| { diagnostic.code == "RunMat:parallel:DistributedBuiltinUnsupported" }));

    // Direct session-owned calls still require the runtime placement guard
    // when there is no statically analyzed input fact.
    execute_text_request(&mut session, "distributedSource = distributed([1, 2]);")
        .expect("construct the distributed input");
    let variables = session.get_variables().expect("session variables");
    let argument = variables
        .get("distributedSource")
        .expect("distributed input");
    let error = block_on(runmat_runtime::dispatcher::call_builtin_async_in_context(
        session.runtime_context(),
        "full",
        std::slice::from_ref(argument),
    ))
    .expect_err("dynamic distributed inputs retain the runtime placement guard");
    assert_eq!(
        error.identifier(),
        Some("RunMat:parallel:DistributedBuiltinUnsupported")
    );
}

#[test]
fn closing_a_pool_retires_distributed_and_composite_leases() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.install_execution_services(std::rc::Rc::new(InProcessMultiLabExecutionService::new(2)));
    execute_text_request(
        &mut session,
        "pool = parpool(2); distributedValue = distributed(uint16([1, 2])); spmd(2); rankValue = uint32(spmdIndex()); end; delete(pool);",
    )
    .expect("create and retire parallel values");

    let distributed = execute_text_request(&mut session, "local = getLocalPart(distributedValue);")
        .expect("stale distributed use returns a diagnostic");
    assert!(distributed.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RunMat:parallel:StaleDistributedLease"
            && diagnostic.message.contains("pool is closed")
    }));

    let composite = execute_text_request(&mut session, "rank = rankValue{1};")
        .expect("stale Composite use returns a diagnostic");
    assert!(composite.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RunMat:parallel:StaleDistributedLease"
            && diagnostic.message.contains("pool is closed")
    }));
}

#[test]
fn typed_codistributors_redistribute_exact_arrays_through_mir_and_bytecode() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.install_execution_services(std::rc::Rc::new(InProcessMultiLabExecutionService::new(4)));
    let outcome = execute_text_request(
        &mut session,
        r#"
pool = parpool(4);
input = uint64([1, 2, 3, 0x0020000000000001u64; 5, 6, 7, 8; 9, 10, 11, 0x0040000000000001u64; 13, 14, 15, 16]);
original = distributed(input);
columnDistributor = codistributor1d(uint32(2), uint64([1, 1, 1, 1]), uint64([4, 4]));
byColumn = redistribute(original, columnDistributor);
resolved = getCodistributor(byColumn);
assert(resolved.Dimension == uint64(2));
assert(all(resolved.Partition == uint64([1, 1, 1, 1])));
assert(all(gather(byColumn) == input, "all"));
gridDistributor = codistributor2dbc(uint32([2, 2]), uint64(1), "col", uint64([4, 4]));
onGrid = redistribute(byColumn, gridDistributor);
grid = getCodistributor(onGrid);
assert(grid.BlockSize == uint64(1));
assert(grid.Orientation == "col");
assert(all(gather(onGrid) == input, "all"));
assert(isequal(gather(tail(onGrid, 3)), input(2:4, :)));
rowGrid = codistributor2dbc(uint32([2, 2]), uint64(2), "row", uint64([4, 4]));
onWideGrid = redistribute(byColumn, rowGrid);
gridSuffix = tail(onWideGrid, 3);
suffixGrid = getCodistributor(gridSuffix);
assert(suffixGrid.BlockSize == uint64(2));
assert(suffixGrid.Orientation == "row");
assert(isequal(gather(gridSuffix), input(2:4, :)));
assert(isequal(gather(tail(onWideGrid, 1)), input(4, :)));
actualPreview = evalc("tail(onWideGrid, 3);");
expectedPreview = evalc("disp(input(2:4, :));");
assert(strcmp(actualPreview, expectedPreview));

rows = reshape(uint64(1:30), [5, 3, 2]);
rows(4, 3, 2) = 0x0020000000000001u64;
byBlock = distributed(rows);
assert(isequal(gather(tail(byBlock, 4)), rows(2:5, :, :)));
rowDistributor = codistributor1d(uint32(1), uint64([2, 1, 1, 1]), uint64([5, 3, 2]));
byRow = redistribute(byBlock, rowDistributor);
suffix = tail(byRow, uint64(4));
suffixDistributor = getCodistributor(suffix);
assert(suffixDistributor.Dimension == uint64(1));
assert(all(suffixDistributor.Partition == uint64([1, 1, 1, 1])));
assert(isequal(gather(suffix), rows(2:5, :, :)));
last = tail(byRow, 1);
lastDistributor = getCodistributor(last);
assert(all(lastDistributor.Partition == uint64([0, 0, 0, 1])));
assert(isequal(gather(last), rows(5, :, :)));
assert(isequal(gather(tail(byRow)), rows));
assert(isequal(gather(tail(byColumn, 2)), input(3:4, :)));
expectedCyclicSuffix = rows(4:5, :, :);
"#,
    )
    .expect("typed redistribution executes");
    assert!(outcome.diagnostics.is_empty(), "{:?}", outcome.diagnostics);

    let variables = session.get_variables().expect("session variables");
    let Some(runmat_value::Value::Distributed(by_block)) = variables.get("byBlock") else {
        panic!("expected a distributed row block");
    };
    assert_eq!(
        by_block.scheme,
        runmat_types::DistributionScheme::Block { dimension: 1 }
    );
    let original = runmat_execution::CancellationSource::new();
    let runtime = session
        .runtime_context()
        .clone()
        .with_cancellation_token(original.token());
    let owner = runtime
        .service_ports()
        .require_distributed("test row selection")
        .expect("selected distributed owner");
    {
        use runmat_execution::PartitionSelection;
        use runmat_types::{DistributionScheme, LabRank};
        use runmat_value::Value;
        let _scope = runtime.enter();
        let scheme = DistributionScheme::Cyclic { dimension: 1 };
        let cyclic = block_on(owner.redistribute(by_block.clone(), scheme.clone()))
            .expect("create a typed cyclic source")
            .into();
        let result = block_on(
            runmat_runtime::dispatcher::call_builtin_async_with_outputs_in_context(
                &runtime,
                "tail",
                &[Value::Distributed(cyclic), Value::Num(2.0)],
                1,
            ),
        )
        .expect("select the global row-cyclic suffix");
        let Value::Distributed(result) = &*result else {
            panic!("assigned tail must retain distributed placement");
        };
        let snapshot = block_on(owner.inspect(result.clone())).expect("inspect the result ranks");
        assert_eq!(snapshot.handle.scheme, scheme);
        assert_eq!(snapshot.handle.global_shape, vec![2, 3, 2]);
        for (rank, part) in snapshot.partitions.iter().enumerate() {
            let rank = rank as u32;
            let count = u64::from(rank < 2);
            assert_eq!(part.rank, LabRank(rank + 1));
            assert_eq!(part.local_shape, vec![count, 3, 2]);
            assert_eq!(
                part.selections[0],
                PartitionSelection::Strided {
                    dimension: 1,
                    start: u64::from(rank),
                    step: 4,
                    count,
                },
            );
        }
        let gathered =
            block_on(owner.materialize(result.clone())).expect("explicitly gather result");
        assert_eq!(&*gathered, variables.get("expectedCyclicSuffix").unwrap());
    }
    for rows in [1, usize::MAX] {
        let pending = owner.select_row_suffix(runtime.clone(), by_block.clone(), rows);
        let successor = runmat_execution::CancellationSource::new();
        let _scope = runtime.scoped_cancellation_token(successor.token());
        assert!(!original.token().is_cancelled());
        assert!(!successor.token().is_cancelled());
        let error = block_on(pending).expect_err("previous invocation cannot return a result");
        assert_eq!(
            error.identifier(),
            Some("RunMat:parallel:StaleDistributedLease")
        );
    }

    let before = block_on(owner.select_row_suffix(runtime.clone(), by_block.clone(), 2))
        .expect("slice before preview");
    let preview = execute_text_request(
        &mut session,
        "ans = uint64(123456);\ntail(byRow, 2)\nassert(ans == uint64(123456));",
    )
    .expect("distributed console preview");
    assert!(preview.diagnostics.is_empty(), "{:?}", preview.diagnostics);
    let reference = execute_text_request(&mut session, "disp(expectedCyclicSuffix)")
        .expect("canonical local display");
    assert!(
        reference.diagnostics.is_empty(),
        "{:?}",
        reference.diagnostics
    );
    let stdout = |outcome: &abi::ExecutionOutcome| {
        outcome
            .streams
            .iter()
            .filter(|entry| entry.stream == runmat_runtime::console::ConsoleStream::Stdout)
            .map(|entry| entry.text.as_str())
            .collect::<String>()
    };
    let preview = stdout(&preview);
    assert!(preview.contains("9007199254740993"));
    assert_eq!(preview, stdout(&reference));
    let host = std::rc::Rc::new(
        runmat_runtime::context::PortableConsoleHost::new(
            runmat_execution::console::ConsoleLimits {
                max_records: 1,
                max_text_bytes: 8,
            },
        )
        .unwrap(),
    );
    let limited = runtime
        .clone()
        .with_service_ports(runtime.service_ports().clone().with_host(host.clone()));
    let denied = block_on(
        runmat_runtime::dispatcher::call_builtin_async_with_outputs_in_context(
            &limited,
            "tail",
            &[
                runmat_value::Value::Distributed(by_block.clone()),
                runmat_value::Value::Num(2.0),
            ],
            0,
        ),
    )
    .expect_err("preview must obey the host console text limit");
    assert_eq!(
        denied.identifier(),
        Some("RunMat:tail:DistributedDisplayUnavailable")
    );
    assert!(host.finish(true).unwrap().records().is_empty());
    let after = block_on(owner.select_row_suffix(runtime.clone(), by_block.clone(), 2))
        .expect("slice after preview");
    assert_eq!(
        after.generation,
        before.generation + 1,
        "preview must not reserve a distributed record"
    );
    distributed_preview::assert_pending_preview_fence(&runtime, by_block);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn generic_native_deoptimizes_at_the_exact_parfor_boundary() {
    run_deep_semantic_test(|| {
        let mut session = RunMatSession::with_options(false, false).expect("session init");
        let unit = block_on(session.compile_executable_unit(
            ExecutableSource::new(
                "core-native-parfor-test@1",
                "nativeParfor.m",
                "function [values, total] = nativeParfor(n)\nvalues = zeros(1, n);\ntotal = 0;\nparfor index = 1:n\nvalues(index) = index * 2;\ntotal = total + index;\nend\nend\n",
            ),
            None,
        ))
        .expect("compile native parfor unit");
        let invocation = ProcedureInvocation {
            target: ProcedureTarget::Function("nativeParfor".into()),
            arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(4.0)]),
            requested_outputs: 2,
        };
        let established = block_on(session.invoke_executable(
            &unit,
            invocation.clone(),
            &InvocationControl::default(),
        ))
        .expect("established parfor execution");
        let native = block_on(session.invoke_executable(
            &unit,
            invocation,
            &InvocationControl::default().force_generic_native(),
        ))
        .expect("generic-native parfor execution");
        assert_eq!(native, established);
        let outputs = native.as_slice();
        assert_eq!(outputs.len(), 2, "expected two parfor outputs");
        assert!(matches!(
            &outputs[0],
            runmat_value::Value::Tensor(value)
                if value.materialize_f64() == vec![2.0, 4.0, 6.0, 8.0]
        ));
        assert_eq!(outputs[1], runmat_value::Value::Num(10.0));
    });
}

#[test]
fn parallel_pool_and_future_surface_uses_the_session_execution_service() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "pool = parpool([1 4]); current = gcp('nocreate'); workerCount = pool.NumWorkers; callable = @(x) x + 1; requestedOutputs = 1; future = parfeval(pool, callable, requestedOutputs, 4); answer = fetchOutputs(future); futureState = future.State; outputCount = future.NumOutputArguments; cancelledFuture = parfeval(pool, callable, requestedOutputs, 8); cancelStatus = cancel(cancelledFuture); cancelledState = cancelledFuture.State; delete(pool); afterClose = gcp('nocreate');",
    )
    .expect("execute pool-backed future");

    let variables = session.get_variables().unwrap();
    assert!(matches!(
        variables.get("pool"),
        Some(runmat_value::Value::Pool(_))
    ));
    assert_eq!(variables.get("current"), variables.get("pool"));
    assert_eq!(
        variables.get("workerCount"),
        Some(&runmat_value::Value::Num(1.0))
    );
    assert!(matches!(
        variables.get("future"),
        Some(runmat_value::Value::Object(object))
            if object.class_name().is(runmat_runtime::parallel::future::FEVAL_FUTURE_CLASS)
    ));
    assert_eq!(
        variables.get("answer"),
        Some(&runmat_value::Value::Num(5.0))
    );
    assert_eq!(
        variables.get("futureState"),
        Some(&runmat_value::Value::String("finished".into()))
    );
    assert_eq!(
        variables.get("outputCount"),
        Some(&runmat_value::Value::Num(1.0))
    );
    assert_eq!(
        variables.get("cancelStatus"),
        Some(&runmat_value::Value::Num(0.0))
    );
    assert_eq!(
        variables.get("cancelledState"),
        Some(&runmat_value::Value::String("cancelled".into()))
    );
    assert!(matches!(
        variables.get("afterClose"),
        Some(runmat_value::Value::Tensor(value)) if value.is_empty()
    ));
}

#[test]
fn pctconfig_settings_reach_the_session_listener_owner() {
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let initial = session.listener_settings();
    assert_eq!(
        initial.ports,
        runmat_execution::host::ListenerPorts::EPHEMERAL
    );
    execute_text_request(
        &mut session,
        "pctconfig('hostname','fdm4.example.com','portrange',[21000 22000]); caught=false; try; pctconfig('hostname','ok','portrange',[5 4]); catch err; caught=strcmp(err.identifier,'RunMat:pctconfig:InvalidPortRange'); end; assert(caught);",
    )
    .unwrap();
    let settings = session.listener_settings();
    assert_eq!(settings.ports.inclusive_bounds(), Some((21000, 22000)));
    assert_eq!(
        settings.hostname.as_ref().map(|name| name.as_str()),
        Some("fdm4.example.com")
    );
    // A new session starts from its own defaults.
    let other = RunMatSession::with_options(false, false).unwrap();
    assert_eq!(other.listener_settings(), initial);
}

#[test]
fn computational_threads_follow_the_canonical_session_context() {
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let initial = session.runtime_context().computational_thread_maximum();
    if session
        .runtime_context()
        .computational_thread_maximum()
        .is_none()
    {
        execute_text_request(&mut session,"caught=false; try; maxNumCompThreads(2); catch err; caught=strcmp(err.identifier,'RunMat:maxNumCompThreads:UnsupportedBackend'); end; assert(caught);").unwrap();
        assert!(session.runtime_context().dense_evd_thread_limit().is_none());
        return;
    }
    let initial = initial.unwrap();
    execute_text_request(&mut session,"initial=maxNumCompThreads(); previous=maxNumCompThreads(2); current=maxNumCompThreads(); probe=@() maxNumCompThreads(); nested=probe(); A=[1 2;0 3]; B=eye(2); [V,D]=eig(A,B); assert(norm(A*V-B*V*D)<1e-8);").unwrap();
    let variables = session.get_variables().unwrap();
    for name in ["initial", "previous"] {
        assert_eq!(
            variables.get(name),
            Some(&runmat_value::Value::Num(f64::from(initial)))
        );
    }
    for name in ["current", "nested"] {
        assert_eq!(variables.get(name), Some(&runmat_value::Value::Num(2.)));
    }
    assert_eq!(
        session
            .runtime_context()
            .dense_evd_thread_limit()
            .unwrap()
            .maximum(),
        2,
        "language setter must reach the production numerical owner"
    );
    let mut other = RunMatSession::with_options(false, false).unwrap();
    execute_text_request(&mut other, "initial=maxNumCompThreads();").unwrap();
    assert_eq!(
        other.get_variables().unwrap().get("initial"),
        Some(&runmat_value::Value::Num(f64::from(initial)))
    );
    execute_text_request(&mut session,"later=maxNumCompThreads(); previous=maxNumCompThreads(3); current=maxNumCompThreads(); restored=maxNumCompThreads('automatic'); automatic=maxNumCompThreads();").unwrap();
    let variables = session.get_variables().unwrap();
    for name in ["later", "previous"] {
        assert_eq!(variables.get(name), Some(&runmat_value::Value::Num(2.)));
    }
    for name in ["current", "restored"] {
        assert_eq!(variables.get(name), Some(&runmat_value::Value::Num(3.)));
    }
    assert_eq!(
        variables.get("automatic"),
        Some(&runmat_value::Value::Num(f64::from(initial)))
    );
    assert!(session.runtime_context().dense_evd_thread_limit().is_none());
}

#[test]
fn loose_source_parallel_submissions_keep_the_core_program_environment() {
    run_deep_semantic_test(|| {
        let mut session = RunMatSession::with_options(false, false).expect("session init");
        assert!(session.runtime_context().program_revision().is_none());
        let service = std::rc::Rc::new(InProcessMultiLabExecutionService::new(2));
        session.install_execution_services(service.clone());

        execute_text_request(
        &mut session,
        "pool = parpool(2); future = parfeval(pool, @(x) x + 1, 1, 4); answer = fetchOutputs(future);",
    )
    .expect("submit a loose-source asynchronous call");
        assert_eq!(
            session.get_variables().unwrap().get("answer"),
            Some(&runmat_value::Value::Num(5.0))
        );
        let asynchronous = service.submitted_revisions();
        assert_eq!(
            asynchronous.len(),
            1,
            "parfeval must submit one deferred call"
        );

        execute_text_request(
            &mut session,
            "values = zeros(1, 2); parfor (index = 1:2, 2); values(index) = index; end;",
        )
        .expect("submit loose-source parallel iterations");
        let submissions = service.submitted_revisions();
        assert!(
            submissions.len() > asynchronous.len(),
            "parfor must submit deferred calls"
        );
        let expected_environment = program_environment(session.compat_mode());
        for revision in submissions {
            let revision =
                revision.expect("Core must attach a program revision to each deferred call");
            assert_eq!(revision.environment(), expected_environment);
        }
    });
}

#[test]
fn testing_diagnostic_log_resolves_function_and_instance_method_calls() {
    for invocation in ["log(testCase, diagnostic)", "testCase.log(diagnostic)"] {
        let mut session = RunMatSession::with_options(false, false).expect("session init");
        let source = format!(
            "testCase = matlab.unittest.TestCase(); diagnostic = matlab.unittest.diagnostics.StringDiagnostic('ready'); {invocation};"
        );
        let outcome = execute_text_request(&mut session, &source)
            .expect("language errors are published in the execution outcome");
        assert!(
            outcome.diagnostics.iter().any(|diagnostic| {
                diagnostic.code == "RunMat:Testing:InvalidDiagnostic"
                    && diagnostic.message.contains("active test lifecycle")
            }),
            "{invocation} must dispatch to the testing log method"
        );
    }
}

#[test]
fn overlapping_companion_fetch_next_compile_error_keeps_its_source() {
    let _cwd_lock = cwd_lock();
    let temp = tempfile::TempDir::new().expect("companion directory");
    let primary = "function y = entry_a(); y = fetchNext(1); end";
    let companion = "function y = entry_b(); y = fetchNext(); end";
    assert_eq!(primary.find("fetchNext"), companion.find("fetchNext"));
    let _cwd = push_cwd(temp.path());

    let malformed = temp.path().join("bad.m");
    std::fs::write(&malformed, "function bad()\nx=;\nend").unwrap();
    std::fs::write(temp.path().join("via.m"), "function via()\nbad();\nend").unwrap();
    std::fs::write(
        temp.path().join("start.m"),
        "fid=fopen('marker','a'); fprintf(fid,'x'); fclose(fid); via();",
    )
    .unwrap();
    let mut execution = RunMatSession::with_options(false, false).unwrap();
    let Err(failure) = execute_path_request(&mut execution, "start.m") else {
        panic!("malformed transitive source ran");
    };
    let diagnostic = failure.to_string();
    assert!(
        diagnostic.contains("start.m -> ")
            && diagnostic.contains("via.m -> ")
            && diagnostic.contains("bad.m:2:"),
        "{diagnostic}"
    );
    assert!(!temp.path().join("marker").exists());

    {
        let temp = tempfile::TempDir::new().expect("isolated metadata directory");
        let _metadata_cwd = push_cwd(temp.path());
        let mut execution = RunMatSession::with_options(false, false).unwrap();
        std::fs::write(
            temp.path().join("Broken.m"),
            "classdef Broken\nmethods\nfunction y=bad(obj)\ny=;\nend\nend\nend",
        )
        .unwrap();
        for query in [
            "disp(methods('Broken'));",
            "m=?Broken;",
            "m=meta.class.fromName('Broken');",
        ] {
            std::fs::write(temp.path().join("inspect.m"), query).unwrap();
            let Err(failure) = execute_path_request(&mut execution, "inspect.m") else {
                panic!("malformed class metadata query ran");
            };
            let diagnostic = failure.to_string();
            assert!(
                diagnostic.contains("inspect.m -> ") && diagnostic.contains("Broken.m:4:"),
                "{diagnostic}"
            );
        }
    }
    let mut migration = RunMatSession::with_options(false, false).unwrap();
    let mut config = runmat_config::runtime::RunMatRuntimeConfig::default();
    config.language.defer_dependency_errors = true;
    migration.apply_runtime_config(&config).unwrap();
    std::fs::write(
        temp.path().join("deferred.m"),
        "fid=fopen('deferred-marker','a'); fprintf(fid,'x'); fclose(fid); via();",
    )
    .unwrap();
    let delayed = execute_path_request(&mut migration, "deferred.m");
    assert_eq!(
        std::fs::read(temp.path().join("deferred-marker")).unwrap(),
        b"x"
    );
    match delayed {
        Err(error) => assert!(error.to_string().contains("bad.m"), "{error}"),
        Ok(outcome) => assert!(outcome
            .diagnostics
            .iter()
            .any(|d| d.message.contains("bad.m"))),
    }
    std::fs::write(&malformed, "function bad()\nend").unwrap();
    execute_path_request(&mut execution, "start.m").expect("repaired dependency");
    assert_eq!(std::fs::read(temp.path().join("marker")).unwrap(), b"x");

    // Isolate the deliberately invalid companion from project-wide discovery
    // in the dependency and class metadata checks above.
    let temp = tempfile::TempDir::new().expect("isolated companion directory");
    let _companion_cwd = push_cwd(temp.path());
    std::fs::write(temp.path().join("entry_a.m"), primary).expect("write primary source");
    std::fs::write(temp.path().join("entry_b.m"), companion).expect("write companion source");
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let error = block_on(session.compile_executable_unit(
        ExecutableSource::frozen(
            "core-companion-compile@1",
            "entry_a.m",
            temp.path().join("entry_a.m").to_string_lossy(),
            primary,
        ),
        None,
    ))
    .expect_err("invalid companion fetchNext call must fail compilation");
    let RunError::SourceCompile(bound) = error else {
        panic!("companion VM error must retain its distinct source: {error}");
    };
    assert_eq!(
        bound.error.identifier.as_deref(),
        Some("RunMat:fetchNext:InvalidInput")
    );
    assert_eq!(bound.source.relative_path, "entry_b.m");
    assert_eq!(bound.source.text, companion);
    let span = bound.error.span.expect("companion call source span");
    assert!(companion[span.start..span.end].contains("fetchNext"));
}

#[test]
fn fetch_outputs_preserves_multiple_requested_outputs() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "pool = parpool(); callable = @pair; requestedOutputs = 2; future = parfeval(pool, callable, requestedOutputs, 3, 4); [sumValue, productValue] = fetchOutputs(future); function [sumValue, productValue] = pair(left, right); sumValue = left + right; productValue = left * right; end;",
    )
    .expect("fetch multiple future outputs");

    let variables = session.get_variables().unwrap();
    assert_eq!(
        variables.get("sumValue"),
        Some(&runmat_value::Value::Num(7.0))
    );
    assert_eq!(
        variables.get("productValue"),
        Some(&runmat_value::Value::Num(12.0))
    );
}

#[test]
fn parfeval_without_explicit_pool_and_fetch_next_use_typed_future_state() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "pool = parpool(); first = parfeval(@(x) x + 1, 1, 4); second = parfeval(@(x) x + 2, 1, 8); futures = first; futures(2) = second; futureCount = numel(futures); beforeRead = first.Read; [firstIndex, firstValue] = fetchNext(futures); afterRead = first.Read; [secondIndex, secondValue] = fetchNext(futures);",
    )
    .expect("fetch future results in completion order");

    let variables = session.get_variables().unwrap();
    assert_eq!(
        variables.get("beforeRead"),
        Some(&runmat_value::Value::Bool(false))
    );
    assert_eq!(
        variables.get("firstIndex"),
        Some(&runmat_value::Value::Num(1.0))
    );
    assert_eq!(
        variables.get("firstValue"),
        Some(&runmat_value::Value::Num(5.0))
    );
    assert_eq!(
        variables.get("afterRead"),
        Some(&runmat_value::Value::Bool(true))
    );
    assert_eq!(
        variables.get("secondIndex"),
        Some(&runmat_value::Value::Num(2.0))
    );
    assert_eq!(
        variables.get("secondValue"),
        Some(&runmat_value::Value::Num(10.0))
    );
}

#[test]
fn parfeval_on_all_returns_one_aggregate_future() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.install_execution_services(std::rc::Rc::new(InProcessMultiLabExecutionService::new(2)));
    execute_text_request(
        &mut session,
        "pool = parpool(2); future = parfevalOnAll(pool, @(x) x + 2, 1, 5); workerCount = pool.NumWorkers; futureCount = numel(future); answer = fetchOutputs(future); answerCount = numel(answer); answersMatch = all(answer(:) == 7);",
    )
    .expect("execute one invocation per pool worker");

    let variables = session.get_variables().unwrap();
    assert_eq!(
        variables.get("workerCount"),
        Some(&runmat_value::Value::Num(2.0))
    );
    assert_eq!(
        variables.get("futureCount"),
        Some(&runmat_value::Value::Num(1.0))
    );
    assert!(matches!(
        variables.get("future"),
        Some(runmat_value::Value::Object(object))
            if object.class_name().is(runmat_runtime::parallel::future::FEVAL_ON_ALL_FUTURE_CLASS)
    ));
    assert_eq!(
        variables.get("answerCount"),
        Some(&runmat_value::Value::Num(2.0))
    );
    assert_eq!(
        variables.get("answersMatch"),
        Some(&runmat_value::Value::Bool(true))
    );
}

#[test]
fn fetch_outputs_can_return_nonuniform_future_arrays_as_cells() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    execute_text_request(
        &mut session,
        "first = parfeval(@(x) x + 1, 1, 4); second = parfeval(@(x) x + 2, 1, 8); futures = first; futures(2) = second; answers = fetchOutputs(futures, \"UniformOutput\", false); onAll = parfevalOnAll(@(x) x + 3, 1, 9); onAllAnswer = fetchOutputs(onAll);",
    )
    .expect("fetch nonuniform outputs and schedule on the automatic pool");

    let variables = session.get_variables().unwrap();
    let answers = match variables.get("answers") {
        Some(runmat_value::Value::Cell(answers)) => answers,
        other => panic!("expected a cell array, got {other:?}"),
    };
    assert_eq!(answers.shape, vec![2, 1]);
    assert_eq!(
        answers.data(),
        vec![
            runmat_value::Value::Num(5.0),
            runmat_value::Value::Num(10.0)
        ]
    );
    assert_eq!(
        variables.get("onAllAnswer"),
        Some(&runmat_value::Value::Num(12.0))
    );
}

#[test]
fn portable_product_derives_qualified_runtime_and_browser_rejection_contracts() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "core-python-interop-test@1",
            "python_interop.m",
            "answer = py.math.sqrt(9);\n",
        ),
        None,
    ))
    .expect("compile Python-bearing unit");
    assert!(unit.requires_python_runtime());
    let java = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "core-java-interop-test@1",
            "java_interop.m",
            "map = java.util.HashMap;\n",
        ),
        None,
    ))
    .expect("compile qualified Java constructor without parentheses");
    let manifest = java.inferred_interop_manifest();
    assert_eq!(manifest.adapters.len(), 1);
    assert_eq!(manifest.adapters[0].adapter.as_str(), "java");
    for source in [
        "import java.util.*; map = HashMap();\n",
        "import java.util.*; value = Date();\n",
        "import java.lang.*; n = Integer.bitCount(3);\n",
        "import java.lang.Integer; n = Integer.bitCount(3);\n",
    ] {
        let imported = block_on(session.compile_executable_unit(
            ExecutableSource::new("core-java-import-test@1", "java_import.m", source),
            None,
        ))
        .expect("compile imported Java call");
        assert_eq!(imported.inferred_interop_manifest(), manifest);
    }
    let envelope = unit.portable_envelope().expect("portable Python product");
    let python_type = envelope
        .manifest
        .interop
        .foreign_types
        .iter()
        .find(|requirement| requirement.type_identity.family == "python")
        .expect("Python foreign-type requirement");
    assert_eq!(python_type.wasm, runmat_types::WasmInteropPolicy::Reject);
    assert!(envelope
        .manifest
        .interop
        .adapters
        .iter()
        .any(|requirement| requirement.adapter.as_str() == "python"));

    let error = runmat_runtime::foreign::admit_interop_manifest(
        &envelope.manifest.interop,
        &std::collections::BTreeMap::new(),
        runmat_runtime::foreign::ForeignPlatform::Wasm {
            host_bridge_available: false,
        },
    )
    .expect_err("native CPython must reject before browser execution");
    assert_eq!(error.identifier(), Some("RunMat:Foreign:UnsupportedOnWasm"));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn deterministic_native_tiering_has_bounded_warmup_and_stable_steady_state() {
    let mut session = RunMatSession::with_options(true, false).expect("session init");
    session.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
        generic_hot_threshold: 2,
        specialized_hot_threshold: 100,
        deterministic: true,
        ..runmat_jit::tiering::TieringConfig::default()
    });
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "core-native-tier-test@1",
            "nativeTier.m",
            "function y = nativeTier(x)\ny = x + 1;\nend\n",
        ),
        None,
    ))
    .expect("compile tiering fixture");
    let invoke = |session: &mut RunMatSession| {
        block_on(session.invoke_executable(
            &unit,
            ProcedureInvocation {
                target: ProcedureTarget::Function("nativeTier".into()),
                arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(4.0)]),
                requested_outputs: 1,
            },
            &InvocationControl::default(),
        ))
        .expect("invoke tiered procedure")
    };

    assert_single_output(&invoke(&mut session), runmat_value::Value::Num(5.0));
    assert_single_output(&invoke(&mut session), runmat_value::Value::Num(5.0));
    assert_eq!(session.generic_native_cache_counts(), (0, 0));
    assert_single_output(&invoke(&mut session), runmat_value::Value::Num(5.0));
    assert_eq!(session.generic_native_cache_counts(), (1, 1));
    assert_single_output(&invoke(&mut session), runmat_value::Value::Num(5.0));
    assert_eq!(session.generic_native_cache_counts(), (1, 1));

    for _ in 0..32 {
        assert_single_output(&invoke(&mut session), runmat_value::Value::Num(5.0));
        assert_eq!(session.generic_native_cache_counts(), (1, 1));
    }

    let snapshot = session.native_tiering_snapshot_for_testing();
    assert_eq!(snapshot.sites.len(), 1);
    assert_eq!(snapshot.sites[0].invocations, 36);
    assert_eq!(snapshot.sites[0].profiles.len(), 1);
    assert_eq!(snapshot.sites[0].profiles[0].samples, 36);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn deterministic_interactive_tiering_commits_workspace_transactionally() {
    let mut session = RunMatSession::with_options(true, false).expect("session init");
    session.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
        generic_hot_threshold: 1,
        specialized_hot_threshold: 100,
        deterministic: true,
        ..runmat_jit::tiering::TieringConfig::default()
    });
    execute_text_request(&mut session, "counter = 40;").expect("seed workspace");

    let first = execute_text_request(&mut session, "counter = counter + 1;")
        .expect("cold interactive execution");
    assert!(!first.used_jit);
    assert_eq!(
        session.get_variables().unwrap().get("counter"),
        Some(&runmat_value::Value::Num(41.0))
    );

    let second = execute_text_request(&mut session, "counter = counter + 1;")
        .expect("threshold interactive execution");
    let third = execute_text_request(&mut session, "counter = counter + 1;")
        .expect("native interactive execution");
    assert!(second.used_jit || third.used_jit);
    assert_eq!(
        session.get_variables().unwrap().get("counter"),
        Some(&runmat_value::Value::Num(43.0))
    );
    assert_eq!(session.generic_native_cache_counts(), (1, 1));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn deterministic_interactive_tiering_preserves_clear_removals() {
    let mut session = RunMatSession::with_options(true, false).expect("session init");
    session.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
        generic_hot_threshold: 1,
        specialized_hot_threshold: 100,
        deterministic: true,
        ..runmat_jit::tiering::TieringConfig::default()
    });
    execute_text_request(&mut session, "survivor = 0; doomed = 99;").expect("seed workspace");
    let mut used_native = false;
    for _ in 0..3 {
        execute_text_request(&mut session, "doomed = 99;").expect("restore removable binding");
        let outcome = execute_text_request(&mut session, "survivor = survivor + 1; clear doomed;")
            .expect("clear execution");
        used_native |= outcome.used_jit;
        assert!(
            !session.get_variables().unwrap().contains_key("doomed"),
            "clear outcome: {outcome:#?}; workspace: {:?}; cache: {:?}",
            session.get_variables().unwrap(),
            session.generic_native_cache_counts()
        );
    }
    assert!(used_native);
    assert_eq!(
        session.get_variables().unwrap().get("survivor"),
        Some(&runmat_value::Value::Num(3.0))
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn deterministic_interactive_tiering_preserves_expression_display_and_ans() {
    let mut session = RunMatSession::with_options(true, false).expect("session init");
    session.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
        generic_hot_threshold: 1,
        specialized_hot_threshold: 100,
        deterministic: true,
        ..runmat_jit::tiering::TieringConfig::default()
    });
    execute_text_request(&mut session, "counter = 40;").expect("seed workspace");
    let mut used_native = false;
    for _ in 0..3 {
        let outcome = execute_text_request(&mut session, "counter + 2")
            .expect("interactive expression execution");
        used_native |= outcome.used_jit;
        assert_eq!(
            outcome.flow.durable_workspace_value(),
            Some(&runmat_value::Value::Num(42.0))
        );
    }
    assert!(used_native);
    assert_eq!(
        session.get_variables().unwrap().get("ans"),
        Some(&runmat_value::Value::Num(42.0))
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn deterministic_interactive_tiering_exposes_the_complete_workspace_to_dynamic_builtins() {
    let mut session = RunMatSession::with_options(true, false).expect("session init");
    session.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
        generic_hot_threshold: 1,
        specialized_hot_threshold: 100,
        deterministic: true,
        ..runmat_jit::tiering::TieringConfig::default()
    });
    execute_text_request(&mut session, "visible_to_runtime = 7;").expect("seed workspace");

    let mut used_native = false;
    for _ in 0..3 {
        let outcome = execute_text_request(
            &mut session,
            "workspace_visibility = exist('visible_to_runtime', 'var');",
        )
        .expect("query workspace visibility");
        used_native |= outcome.used_jit;
        if outcome.used_jit {
            assert_eq!(
                session.get_variables().unwrap().get("workspace_visibility"),
                Some(&runmat_value::Value::Num(1.0))
            );
        }
    }
    assert!(used_native);
    assert_eq!(session.generic_native_cache_counts(), (1, 1));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn deterministic_interactive_tiering_preserves_completed_prefix_without_replay_after_error() {
    let mut session = RunMatSession::with_options(true, false).expect("session init");
    session.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
        generic_hot_threshold: 1,
        specialized_hot_threshold: 100,
        deterministic: true,
        ..runmat_jit::tiering::TieringConfig::default()
    });
    execute_text_request(&mut session, "counter = 0;").expect("seed workspace");
    for attempt in 0..3 {
        let outcome = execute_text_request(&mut session, "counter = counter + 1; assert(false);")
            .expect("runtime failures are reported in the execution outcome");
        assert!(outcome
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.message.to_ascii_lowercase().contains("assert")));
        assert_eq!(
            session.get_variables().unwrap().get("counter"),
            Some(&runmat_value::Value::Num(f64::from(attempt + 1))),
            "completed assignments survive a later error exactly once"
        );
    }
    // Failed native attempts intentionally report `used_jit = false`, but a published
    // compilation proves the hot attempts entered native execution without VM replay.
    assert_eq!(session.generic_native_cache_counts(), (1, 1));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn deterministic_interactive_tiering_invalidates_redefined_session_functions() {
    let mut session = RunMatSession::with_options(true, false).expect("session init");
    session.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
        generic_hot_threshold: 1,
        specialized_hot_threshold: 100,
        deterministic: true,
        ..runmat_jit::tiering::TieringConfig::default()
    });
    execute_text_request(
        &mut session,
        "definition_epoch = 1;\nfunction y = hotHelper(x)\ny = x + 1;\nend",
    )
    .expect("define first helper");
    let mut used_native = false;
    for _ in 0..3 {
        let outcome = execute_text_request(&mut session, "answer = hotHelper(1);")
            .expect("invoke first helper");
        used_native |= outcome.used_jit;
        assert_eq!(
            session.get_variables().unwrap().get("answer"),
            Some(&runmat_value::Value::Num(2.0)),
            "{outcome:#?}"
        );
    }
    assert!(used_native);
    let compilations_before_redefinition = session.generic_native_cache_counts().0;

    let redefinition = execute_text_request(
        &mut session,
        "definition_epoch = 2;\nfunction y = hotHelper(x)\ny = x + 10;\nend",
    )
    .expect("redefine helper");
    assert!(!redefinition.has_errors(), "{redefinition:#?}");
    let invocation = execute_text_request(&mut session, "answer = hotHelper(1);")
        .expect("invoke redefined helper");
    assert!(!invocation.has_errors(), "{invocation:#?}");
    assert_eq!(
        session.get_variables().unwrap().get("answer"),
        Some(&runmat_value::Value::Num(11.0))
    );
    assert_eq!(
        session.generic_native_cache_counts().0,
        compilations_before_redefinition + 1,
        "the redefined function body must invalidate and replace the native product"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn background_native_tiering_publishes_once_without_blocking_the_hot_invocation() {
    let mut session = RunMatSession::with_options(true, false).expect("session init");
    session.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
        generic_hot_threshold: 1,
        specialized_hot_threshold: 100,
        max_pending_compilations: 1,
        deterministic: false,
        ..runmat_jit::tiering::TieringConfig::default()
    });
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "core-background-tier-test@1",
            "backgroundTier.m",
            "function y = backgroundTier(x)\ny = x * 2;\nend\n",
        ),
        None,
    ))
    .expect("compile background tiering fixture");
    let invocation = ProcedureInvocation {
        target: ProcedureTarget::Function("backgroundTier".into()),
        arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(6.0)]),
        requested_outputs: 1,
    };

    let first = block_on(session.invoke_executable(
        &unit,
        invocation.clone(),
        &InvocationControl::default(),
    ))
    .unwrap();
    assert_single_output(&first, runmat_value::Value::Num(12.0));
    assert_eq!(session.generic_native_cache_counts(), (0, 0));

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while std::time::Instant::now() < deadline {
        let value = block_on(session.invoke_executable(
            &unit,
            invocation.clone(),
            &InvocationControl::default(),
        ))
        .unwrap();
        assert_single_output(&value, runmat_value::Value::Num(12.0));
        if session.generic_native_cache_counts() == (1, 1) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(session.generic_native_cache_counts(), (1, 1));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn specialized_native_tiering_publishes_and_executes_only_its_exact_profile() {
    let mut session = RunMatSession::with_options(true, false).expect("session init");
    session.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
        generic_hot_threshold: 1,
        specialized_hot_threshold: 3,
        deterministic: true,
        ..runmat_jit::tiering::TieringConfig::default()
    });
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "core-specialized-tier-test@1",
            "specializedTier.m",
            "function y = specializedTier(x)\ny = x + 1;\nend\n",
        ),
        None,
    ))
    .expect("compile specialization fixture");
    let invoke = |session: &mut RunMatSession, value| {
        block_on(session.invoke_executable(
            &unit,
            ProcedureInvocation {
                target: ProcedureTarget::Function("specializedTier".into()),
                arguments: crate::ProcedureArguments::Source(vec![value]),
                requested_outputs: 1,
            },
            &InvocationControl::default(),
        ))
    };

    for _ in 0..4 {
        let output = invoke(&mut session, runmat_value::Value::Num(4.0)).unwrap();
        assert_single_output(&output, runmat_value::Value::Num(5.0));
    }
    assert_eq!(session.generic_native_cache_counts(), (2, 1));
    assert_eq!(session.specialized_native_version_count_for_testing(), 1);

    // A different current representation must use the generic continuation;
    // it cannot enter the dominant scalar-double specialization.
    let result = invoke(&mut session, runmat_value::Value::Bool(true));
    assert!(result.is_ok(), "generic continuation failed: {result:?}");
    assert_eq!(session.generic_native_cache_counts(), (2, 1));
    assert_eq!(session.specialized_native_version_count_for_testing(), 1);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn specialized_native_tiering_executes_eligible_numeric_regions_through_shared_placement() {
    let mut session = RunMatSession::with_options(true, false).expect("session init");
    // Hotness publishes a version; complete-call placement independently
    // chooses whether to enter it. Control that outer choice while retaining
    // the real numerical-region comparison and feedback below.
    let ready_placement = session.use_specialized_ready_route_for_testing();
    session.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
        generic_hot_threshold: 1,
        specialized_hot_threshold: 3,
        deterministic: true,
        ..runmat_jit::tiering::TieringConfig::default()
    });
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "core-vector-region-test@1",
            "vectorRegion.m",
            "function y = vectorRegion(x)\nfor k = 1:3\n    a = x + k;\n    y = a .* 2;\nend\nend\n",
        ),
        None,
    ))
    .expect("compile vectorized region fixture");
    let input =
        runmat_value::Tensor::new((0..4096).map(f64::from).collect(), vec![1, 4096]).unwrap();
    assert!(!unit.analysis().regions.is_empty());
    assert!(
        session.optimized_region_plan_count_for_testing(
            &unit,
            Some("vectorRegion"),
            &[runmat_value::Value::Tensor(input.clone())],
        ) >= 1
    );
    // Publication on call four follows the ready-at-start snapshot. Call five
    // must select and execute the already-ready specialization.
    for _ in 0..5 {
        let value = block_on(session.invoke_executable(
            &unit,
            ProcedureInvocation {
                target: ProcedureTarget::Function("vectorRegion".into()),
                arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Tensor(
                    input.clone(),
                )]),
                requested_outputs: 1,
            },
            &InvocationControl::default(),
        ))
        .expect("invoke vectorized region fixture");
        let [runmat_value::Value::Tensor(output)] = value.as_slice() else {
            panic!("vectorized region must return a dense tensor")
        };
        assert_eq!(output.shape(), &[1, 4096]);
        assert_eq!(output.as_f64_slice().unwrap()[0], 6.0);
        assert_eq!(output.as_f64_slice().unwrap()[4095], 8196.0);
    }
    assert!(ready_placement
        .chosen_kinds()
        .contains(&runmat_execution::ExecutionCandidateKind::SpecializedNativeCpu));
    assert_eq!(session.specialized_native_version_count_for_testing(), 1);
    assert!(
        session.vectorized_native_region_count_for_testing() >= 2,
        "placement profile: {:?}",
        session.placement_profile_snapshot()
    );
    assert!(!session.placement_profile_snapshot().feedback.is_empty());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn specialized_numeric_regions_fall_back_without_changing_unsupported_storage() {
    let mut session = RunMatSession::with_options(true, false).expect("session init");
    let ready_placement = session.use_specialized_ready_route_for_testing();
    session.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
        generic_hot_threshold: 1,
        specialized_hot_threshold: 3,
        deterministic: true,
        ..runmat_jit::tiering::TieringConfig::default()
    });
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "core-vector-region-fallback-test@1",
            "vectorRegionFallback.m",
            "function y = vectorRegionFallback(x)\na = x + x;\ny = a .* x;\nend\n",
        ),
        None,
    ))
    .expect("compile numeric-region fallback fixture");
    let input = runmat_value::Tensor::from_f32(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap();
    assert!(
        session.optimized_region_plan_count_for_testing(
            &unit,
            Some("vectorRegionFallback"),
            &[runmat_value::Value::Tensor(input.clone())],
        ) >= 1
    );
    // Publication on call four follows the ready-at-start snapshot. Call five
    // must select and execute the already-ready specialization.
    for _ in 0..5 {
        let value = block_on(session.invoke_executable(
            &unit,
            ProcedureInvocation {
                target: ProcedureTarget::Function("vectorRegionFallback".into()),
                arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Tensor(
                    input.clone(),
                )]),
                requested_outputs: 1,
            },
            &InvocationControl::default(),
        ))
        .expect("invoke numeric-region fallback fixture");
        let [runmat_value::Value::Tensor(output)] = value.as_slice() else {
            panic!("ordinary specialized execution must return a dense tensor")
        };
        assert_eq!(output.numeric_dtype(), runmat_value::NumericDType::F32);
        assert_eq!(output.materialize_f64(), vec![2.0, 8.0, 18.0]);
    }
    assert!(ready_placement
        .chosen_kinds()
        .contains(&runmat_execution::ExecutionCandidateKind::SpecializedNativeCpu));
    assert_eq!(session.specialized_native_version_count_for_testing(), 1);
    assert_eq!(session.vectorized_native_region_count_for_testing(), 0);
    assert!(session
        .placement_profile_snapshot()
        .feedback
        .iter()
        .all(|series| series.signature.region.is_none()));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn native_tiering_records_exact_loop_header_backedges() {
    let mut session = RunMatSession::with_options(true, false).expect("session init");
    session.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
        generic_hot_threshold: 1,
        specialized_hot_threshold: 100,
        loop_hot_threshold: 2,
        deterministic: true,
        ..runmat_jit::tiering::TieringConfig::default()
    });
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "core-loop-tier-test@1",
            "loopTier.m",
            "function y = loopTier()\ny = 0;\nfor x = 1:3\ny = y + x;\nend\nend\n",
        ),
        None,
    ))
    .expect("compile loop feedback fixture");
    let invocation = ProcedureInvocation {
        target: ProcedureTarget::Function("loopTier".into()),
        arguments: crate::ProcedureArguments::Source(Vec::new()),
        requested_outputs: 1,
    };
    for _ in 0..2 {
        let output = block_on(session.invoke_executable(
            &unit,
            invocation.clone(),
            &InvocationControl::default(),
        ))
        .unwrap();
        assert_single_output(&output, runmat_value::Value::Num(6.0));
    }

    let snapshot = session.native_tiering_snapshot_for_testing();
    let loop_site = snapshot
        .sites
        .iter()
        .find(|site| site.site.loop_header.is_some())
        .expect("exact loop site feedback");
    assert_eq!(loop_site.backedges, 3);
    let function_site = snapshot
        .sites
        .iter()
        .find(|site| site.site.loop_header.is_none())
        .expect("function aggregate feedback");
    assert_eq!(function_site.backedges, 3);

    let output =
        block_on(session.invoke_executable(&unit, invocation, &InvocationControl::default()))
            .unwrap();
    assert_single_output(&output, runmat_value::Value::Num(6.0));
    assert_eq!(session.generic_native_cache_counts(), (2, 1));
    assert_eq!(session.specialized_native_version_count_for_testing(), 1);
    assert_eq!(session.native_osr_transfer_count_for_testing(), 1);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn forced_generic_native_executable_lane_matches_values_outputs_and_nested_calls() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = ExecutableSource::new(
        "core-native-test@1",
        "nativeCore.m",
        "function [a, b] = nativeCore(x)\nvalues = [10, 20, 30, 40];\na = values(end - 1) + x;\nb = helper(x);\nend\nfunction y = helper(x)\ny = x + 1;\nend\n",
    );
    let unit = block_on(session.compile_executable_unit(source, None)).expect("compile unit");
    let invocation = ProcedureInvocation {
        target: ProcedureTarget::Function("nativeCore".into()),
        arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(5.0)]),
        requested_outputs: 2,
    };
    let established = block_on(session.invoke_executable(
        &unit,
        invocation.clone(),
        &InvocationControl::default(),
    ))
    .expect("established execution");
    let native = block_on(session.invoke_executable(
        &unit,
        invocation,
        &InvocationControl::default().force_generic_native(),
    ))
    .expect("forced generic-native execution");
    assert_eq!(native, established);
    assert_output_values(
        &native,
        &[
            runmat_value::Value::Num(35.0),
            runmat_value::Value::Num(6.0),
        ],
    );

    for requested_outputs in [0, 1] {
        let invocation = ProcedureInvocation {
            target: ProcedureTarget::Function("nativeCore".into()),
            arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(5.0)]),
            requested_outputs,
        };
        let established = block_on(session.invoke_executable(
            &unit,
            invocation.clone(),
            &InvocationControl::default(),
        ))
        .expect("established reduced-output execution");
        let native = block_on(session.invoke_executable(
            &unit,
            invocation,
            &InvocationControl::default().force_generic_native(),
        ))
        .expect("native reduced-output execution");
        assert_eq!(native, established);
        // At nargout 0 a function still returns the first output it
        // assigned (MATLAB R2026a,
        // https://www.mathworks.com/help/matlab/ref/nargout.html Tips).
        assert_single_output(&native, runmat_value::Value::Num(35.0));
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn forced_generic_native_executable_lane_matches_session_state_across_calls() {
    let source = ExecutableSource::new(
        "core-native-state-test@1",
        "nativeState.m",
        "function [g, p] = nativeState(delta)\nglobal native_shared\npersistent native_count\nif isempty(native_shared)\nnative_shared = 0;\nend\nif isempty(native_count)\nnative_count = 0;\nend\nnative_shared = native_shared + delta;\nnative_count = native_count + 1;\ng = native_shared;\np = native_count;\nend\n",
    );
    let mut established_session =
        RunMatSession::with_options(false, false).expect("established session init");
    let unit = block_on(established_session.compile_executable_unit(source, None))
        .expect("compile state unit");
    let mut native_session =
        RunMatSession::with_options(false, false).expect("native session init");

    for (delta, expected) in [
        (
            2.0,
            vec![runmat_value::Value::Num(2.0), runmat_value::Value::Num(1.0)],
        ),
        (
            3.0,
            vec![runmat_value::Value::Num(5.0), runmat_value::Value::Num(2.0)],
        ),
    ] {
        let invocation = ProcedureInvocation {
            target: ProcedureTarget::Function("nativeState".into()),
            arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(delta)]),
            requested_outputs: 2,
        };
        let established = block_on(established_session.invoke_executable(
            &unit,
            invocation.clone(),
            &InvocationControl::default(),
        ))
        .expect("established state execution");
        let native = block_on(native_session.invoke_executable(
            &unit,
            invocation,
            &InvocationControl::default().force_generic_native(),
        ))
        .expect("native state execution");
        assert_eq!(native, established);
        assert_output_values(&native, &expected);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn forced_generic_native_executable_lane_matches_cell_argument_expansion() {
    let source = ExecutableSource::new(
        "core-native-expansion-test@1",
        "nativeExpansion.m",
        "function y = nativeExpansion()\nvalues = {10, 20, 0};\nidx = zeros(3,1); idx(2)=2; idx(3)=3;\nvalues{idx(3)} = values{idx(2)} + 10;\ny = addThree(values{:});\nend\nfunction y = addThree(a, b, c)\ny = a + b + c;\nend\n",
    );
    let mut established_session =
        RunMatSession::with_options(false, false).expect("established session init");
    let unit = block_on(established_session.compile_executable_unit(source, None))
        .expect("compile expansion unit");
    let mut native_session =
        RunMatSession::with_options(false, false).expect("native session init");
    let invocation = ProcedureInvocation {
        target: ProcedureTarget::Function("nativeExpansion".into()),
        arguments: crate::ProcedureArguments::Source(Vec::new()),
        requested_outputs: 1,
    };
    let established = block_on(established_session.invoke_executable(
        &unit,
        invocation.clone(),
        &InvocationControl::default(),
    ))
    .expect("established expansion execution");
    let native = block_on(native_session.invoke_executable(
        &unit,
        invocation,
        &InvocationControl::default().force_generic_native(),
    ))
    .expect("native expansion execution");
    assert_eq!(native, established);
    assert_single_output(&native, runmat_value::Value::Num(60.0));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn forced_native_caller_preserves_inputname_variable_and_expression_facts() {
    let source = ExecutableSource::new(
        "core-native-inputname@1",
        "nativeInputname.m",
        "function [first, second, third, fourth, fifth, sixth] = nativeInputname(alpha)\nfirst = probe(alpha);\nsecond = probe(alpha + 1);\nh = @probe;\nthird = h(alpha);\nfourth = h(alpha + 1);\nfifth = feval(@probe, alpha);\nsixth = feval(@probe, alpha + 1);\nend\nfunction out = probe(value)\nout = inputname(1);\nend\n",
    );
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let unit = block_on(session.compile_executable_unit(source, None))
        .expect("compile native caller inputname unit");
    let result = block_on(session.invoke_executable(
        &unit,
        ProcedureInvocation {
            target: ProcedureTarget::Function("nativeInputname".into()),
            arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(7.0)]),
            requested_outputs: 6,
        },
        &InvocationControl::default().force_generic_native(),
    ))
    .expect("native caller inputname execution");
    assert_output_values(
        &result,
        &[
            runmat_value::Value::CharArray(runmat_value::CharArray::new_row("alpha")),
            runmat_value::Value::CharArray(
                runmat_value::CharArray::from_code_units(Vec::new(), 0, 0).expect("empty char"),
            ),
            runmat_value::Value::CharArray(runmat_value::CharArray::new_row("alpha")),
            runmat_value::Value::CharArray(
                runmat_value::CharArray::from_code_units(Vec::new(), 0, 0).expect("empty char"),
            ),
            runmat_value::Value::CharArray(runmat_value::CharArray::new_row("alpha")),
            runmat_value::Value::CharArray(
                runmat_value::CharArray::from_code_units(Vec::new(), 0, 0).expect("empty char"),
            ),
        ],
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn forced_native_caller_preserves_inputname_through_cold_and_warm_file_load() {
    let _guard = cwd_lock();
    let temp = tempfile::TempDir::new().expect("tempdir");
    let _cwd = push_cwd(temp.path());
    std::fs::write(
        temp.path().join("externalProbe.m"),
        "function out = externalProbe(value)\nout = inputname(1);\nend\n",
    )
    .expect("write external function");
    let source = ExecutableSource::new(
        "core-native-cold-inputname@1",
        temp.path().join("nativeColdInputname.m").to_string_lossy(),
        "function [first, second] = nativeColdInputname(alpha)\nfirst = externalProbe(alpha);\nsecond = externalProbe(alpha + 1);\nend\n",
    );
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let unit = block_on(session.compile_executable_unit(source, None))
        .expect("compile cold-load native caller");
    let invocation = ProcedureInvocation {
        target: ProcedureTarget::Function("nativeColdInputname".into()),
        arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(7.0)]),
        requested_outputs: 2,
    };
    let expected = [
        runmat_value::Value::CharArray(runmat_value::CharArray::new_row("alpha")),
        runmat_value::Value::CharArray(
            runmat_value::CharArray::from_code_units(Vec::new(), 0, 0).expect("empty char"),
        ),
    ];
    for _ in 0..2 {
        let actual = block_on(session.invoke_executable(
            &unit,
            invocation.clone(),
            &InvocationControl::default().force_generic_native(),
        ))
        .expect("native cold/warm file invocation");
        assert_output_values(&actual, &expected);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn forced_generic_native_executable_lane_matches_defaults_validation_and_entry_counts() {
    let source = ExecutableSource::new(
        "core-native-function-abi-test@1",
        "nativeFunctionAbi.m",
        "function [value, inputs, outputs] = nativeFunctionAbi(x)\narguments\nx (1,1) double {mustBePositive} = 3\nend\nvalue = x * 2;\ninputs = nargin;\noutputs = nargout;\nend\n",
    );
    let mut established_session =
        RunMatSession::with_options(false, false).expect("established session init");
    let unit = block_on(established_session.compile_executable_unit(source, None))
        .expect("compile function ABI unit");
    let mut native_session =
        RunMatSession::with_options(false, false).expect("native session init");

    for (arguments, expected) in [
        (
            Vec::new(),
            vec![
                runmat_value::Value::Num(6.0),
                runmat_value::Value::Num(0.0),
                runmat_value::Value::Num(3.0),
            ],
        ),
        (
            vec![runmat_value::Value::Num(4.0)],
            vec![
                runmat_value::Value::Num(8.0),
                runmat_value::Value::Num(1.0),
                runmat_value::Value::Num(3.0),
            ],
        ),
    ] {
        let invocation = ProcedureInvocation {
            target: ProcedureTarget::Function("nativeFunctionAbi".into()),
            arguments: crate::ProcedureArguments::Source(arguments),
            requested_outputs: 3,
        };
        let established = block_on(established_session.invoke_executable(
            &unit,
            invocation.clone(),
            &InvocationControl::default(),
        ))
        .expect("established function ABI execution");
        let native = block_on(native_session.invoke_executable(
            &unit,
            invocation,
            &InvocationControl::default().force_generic_native(),
        ))
        .expect("native function ABI execution");
        assert_eq!(native, established);
        assert_output_values(&native, &expected);
    }

    let invalid = ProcedureInvocation {
        target: ProcedureTarget::Function("nativeFunctionAbi".into()),
        arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(-1.0)]),
        requested_outputs: 1,
    };
    let established = block_on(established_session.invoke_executable(
        &unit,
        invalid.clone(),
        &InvocationControl::default(),
    ))
    .expect_err("established validation must fail");
    let native = block_on(native_session.invoke_executable(
        &unit,
        invalid,
        &InvocationControl::default().force_generic_native(),
    ))
    .expect_err("native validation must fail");
    let (RunError::Runtime(established), RunError::Runtime(native)) = (established, native) else {
        panic!("validation failures must remain runtime semantic errors");
    };
    assert_eq!(native.identifier(), established.identifier());
    assert_eq!(native.message(), established.message());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn forced_generic_native_executable_lane_matches_varargin_and_varargout() {
    let source = ExecutableSource::new(
        "core-native-variadic-abi-test@1",
        "nativeVariadicAbi.m",
        "function [fixed, varargout] = nativeVariadicAbi(x, varargin)\nfixed = nargin;\nvarargout{1} = x;\nvarargout{2} = varargin{1};\nend\n",
    );
    let mut established_session =
        RunMatSession::with_options(false, false).expect("established session init");
    let unit = block_on(established_session.compile_executable_unit(source, None))
        .expect("compile variadic ABI unit");
    let mut native_session =
        RunMatSession::with_options(false, false).expect("native session init");
    let invocation = ProcedureInvocation {
        target: ProcedureTarget::Function("nativeVariadicAbi".into()),
        arguments: crate::ProcedureArguments::Source(vec![
            runmat_value::Value::Num(4.0),
            runmat_value::Value::Num(9.0),
        ]),
        requested_outputs: 3,
    };
    let established = block_on(established_session.invoke_executable(
        &unit,
        invocation.clone(),
        &InvocationControl::default(),
    ))
    .expect("established variadic execution");
    let native = block_on(native_session.invoke_executable(
        &unit,
        invocation,
        &InvocationControl::default().force_generic_native(),
    ))
    .expect("native variadic execution");
    assert_eq!(native, established);
    assert_output_values(
        &native,
        &[
            runmat_value::Value::Num(2.0),
            runmat_value::Value::Num(4.0),
            runmat_value::Value::Num(9.0),
        ],
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn forced_generic_native_matches_prepared_cell_sequence_assignment() {
    let source = ExecutableSource::new(
        "core-native-sequence-assignment-test@1",
        "nativeSequenceAssign.m",
        "function [dst, members] = nativeSequenceAssign(src)\n\
         dst = {8, 9};\n\
         members = struct('value', {8, 9});\n\
         try\n\
           [dst{:}] = src{:};\n\
         catch\n\
         end\n\
         try\n\
           [members.value] = src{:};\n\
         catch\n\
         end\n\
         end\n",
    );
    let mut established_session =
        RunMatSession::with_options(false, false).expect("established session init");
    let unit = block_on(established_session.compile_executable_unit(source, None))
        .expect("compile prepared sequence assignment unit");
    let mut native_session =
        RunMatSession::with_options(false, false).expect("native session init");

    for (input, expected) in [
        (
            runmat_value::Value::Cell(
                runmat_value::CellArray::new(
                    vec![runmat_value::Value::Num(1.0), runmat_value::Value::Num(2.0)],
                    1,
                    2,
                )
                .expect("two-element cell input"),
            ),
            vec![runmat_value::Value::Num(1.0), runmat_value::Value::Num(2.0)],
        ),
        (
            runmat_value::Value::Cell(
                runmat_value::CellArray::new(vec![runmat_value::Value::Num(1.0)], 1, 1)
                    .expect("one-element cell input"),
            ),
            vec![runmat_value::Value::Num(8.0), runmat_value::Value::Num(9.0)],
        ),
    ] {
        let invocation = ProcedureInvocation {
            target: ProcedureTarget::Function("nativeSequenceAssign".into()),
            arguments: crate::ProcedureArguments::Source(vec![input]),
            requested_outputs: 2,
        };
        let established = block_on(established_session.invoke_executable(
            &unit,
            invocation.clone(),
            &InvocationControl::default(),
        ))
        .expect("established prepared sequence assignment");
        let native = block_on(native_session.invoke_executable(
            &unit,
            invocation,
            &InvocationControl::default().force_generic_native(),
        ))
        .expect("native prepared sequence assignment");
        assert_eq!(native, established);
        let [runmat_value::Value::Cell(cell), members] = native.as_slice() else {
            panic!("expected cell and structure outputs, got {native:?}");
        };
        assert_eq!(cell.data(), expected);
        let member_values = match members {
            runmat_value::Value::Struct(value) => value
                .fields
                .get("value")
                .into_iter()
                .cloned()
                .collect::<Vec<_>>(),
            runmat_value::Value::StructArray(values) => values
                .elements()
                .map(|value| value.fields.get("value").cloned().expect("value field"))
                .collect::<Vec<_>>(),
            other => panic!("expected structure output, got {other:?}"),
        };
        assert_eq!(member_values, expected);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn forced_generic_native_executable_lane_matches_console_effects_exactly_once() {
    let source = ExecutableSource::new(
        "core-native-console-test@1",
        "nativeConsole.m",
        "function y = nativeConsole(x)\ndisp(x);\ny = x + 1;\nend\n",
    );
    let mut established_session =
        RunMatSession::with_options(false, false).expect("established session init");
    let unit = block_on(established_session.compile_executable_unit(source, None))
        .expect("compile console unit");
    let mut native_session =
        RunMatSession::with_options(false, false).expect("native session init");
    let invocation = ProcedureInvocation {
        target: ProcedureTarget::Function("nativeConsole".into()),
        arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(7.0)]),
        requested_outputs: 1,
    };

    let established = invoke_executable_with_console(
        &mut established_session,
        &unit,
        invocation.clone(),
        &InvocationControl::default(),
    );
    let native = invoke_executable_with_console(
        &mut native_session,
        &unit,
        invocation,
        &InvocationControl::default().force_generic_native(),
    );
    assert_eq!(native, established);
    assert_single_output(&native.0, runmat_value::Value::Num(8.0));
    assert_eq!(native.1.len(), 1, "disp must execute exactly once");
}

#[cfg(not(target_arch = "wasm32"))]
fn invoke_executable_with_console(
    session: &mut RunMatSession,
    unit: &ExecutableUnit,
    invocation: ProcedureInvocation,
    control: &InvocationControl,
) -> (
    runmat_runtime::execution::RootedValueSequence,
    Vec<(
        runmat_runtime::console::ConsoleStream,
        runmat_runtime::console::ConsoleText,
    )>,
) {
    {
        let _runtime = session.runtime_context().enter();
        runmat_runtime::console::reset_thread_buffer();
    }
    let value =
        block_on(session.invoke_executable(unit, invocation, control)).expect("console execution");
    let entries = {
        let _runtime = session.runtime_context().enter();
        runmat_runtime::console::take_thread_buffer()
    };
    (
        value,
        entries
            .into_iter()
            .map(|entry| (entry.stream, entry.text))
            .collect(),
    )
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn forced_generic_native_executable_lane_matches_runtime_cancellation() {
    let source = ExecutableSource::new(
        "core-native-cancel-test@1",
        "nativeCancel.m",
        "function y = nativeCancel(x)\ny = x + 1;\nend\n",
    );
    let mut established_session =
        RunMatSession::with_options(false, false).expect("established session init");
    let unit = block_on(established_session.compile_executable_unit(source, None))
        .expect("compile cancellation unit");
    let mut native_session =
        RunMatSession::with_options(false, false).expect("native session init");
    established_session
        .interrupt_handle()
        .cancel(runmat_execution::CancellationReason::User);
    native_session
        .interrupt_handle()
        .cancel(runmat_execution::CancellationReason::User);
    let invocation = ProcedureInvocation {
        target: ProcedureTarget::Function("nativeCancel".into()),
        arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(2.0)]),
        requested_outputs: 1,
    };
    let established = block_on(established_session.invoke_executable(
        &unit,
        invocation.clone(),
        &InvocationControl::default(),
    ))
    .expect_err("established execution must observe cancellation");
    let native = block_on(native_session.invoke_executable(
        &unit,
        invocation,
        &InvocationControl::default().force_generic_native(),
    ))
    .expect_err("native execution must observe cancellation");
    let RunError::Runtime(established) = established else {
        panic!("established cancellation must be a runtime error");
    };
    let RunError::Runtime(native) = native else {
        panic!("native cancellation must be a runtime error");
    };
    assert_eq!(native.identifier(), established.identifier());
    assert_eq!(native.identifier(), Some("RunMat:ExecutionCancelled"));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn forced_generic_native_executable_lane_preserves_error_identity_and_source_span() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = ExecutableSource::new(
        "core-native-test@1",
        "nativeBounds.m",
        "function y = nativeBounds()\nvalues = [1, 2];\ny = values(3);\nend\n",
    );
    let unit = block_on(session.compile_executable_unit(source, None)).expect("compile unit");
    let invocation = ProcedureInvocation {
        target: ProcedureTarget::Function("nativeBounds".into()),
        arguments: crate::ProcedureArguments::Source(Vec::new()),
        requested_outputs: 1,
    };
    let established = block_on(session.invoke_executable(
        &unit,
        invocation.clone(),
        &InvocationControl::default(),
    ))
    .expect_err("established bounds error");
    let native = block_on(session.invoke_executable(
        &unit,
        invocation,
        &InvocationControl::default().force_generic_native(),
    ))
    .expect_err("native bounds error");
    let RunError::Runtime(established) = established else {
        panic!("established failure must be runtime semantic error");
    };
    let RunError::Runtime(native) = native else {
        panic!("native failure must be runtime semantic error");
    };
    assert_eq!(native.identifier(), established.identifier());
    assert_eq!(established.identifier(), Some("RunMat:IndexOutOfBounds"));
    // Both executable lanes retain the source statement that performed the
    // failed selection, not the enclosing call or a stale interpreter PC.
    assert_eq!(
        established.span.as_ref().map(|span| span.offset()),
        Some(45)
    );
    assert_eq!(native.span.as_ref().map(|span| span.offset()), Some(45));
    assert!(!native.context.call_frames.is_empty());
}

#[cfg(not(target_arch = "wasm32"))]
fn native_exception_fixture_local_target(unit: &ExecutableUnit, name: &str) -> ProcedureTarget {
    let registry = unit.functions();
    assert_eq!(
        registry.resolve_name(name),
        None,
        "file-local procedure {name}"
    );
    let source = unit.primary_source_id().expect("compiled fixture source");
    let mut matching = registry
        .functions_for_source_ref(runmat_vm::BytecodeSourceRef::Program(source))
        .iter()
        .filter_map(|id| registry.get(*id))
        .filter(|body| {
            body.source_role == runmat_types::FunctionSourceRole::Local && body.display_name == name
        });
    let body = matching
        .next()
        .expect("compiled file-local fixture procedure");
    assert!(
        matching.next().is_none(),
        "ambiguous fixture procedure {name}"
    );
    ProcedureTarget::SemanticFunction(body.portable_function)
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn forced_generic_native_executable_lane_matches_structured_try_catch_transfer() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = ExecutableSource::new(
        "core-native-test@1",
        "nativeTry.m",
        concat!(
            "function [y, id] = nativeTry(x)\ntry\nvalues = [1, 2];\nz = values(3);\ny = 99;\nid = 0;\ncatch e\ny = x;\nid = e.identifier;\nend\nend\n",
            "function y = nativeTryOk(x)\ntry\ny = x + 1;\ncatch\ny = 0;\nend\nend\n",
            "function [y, id, stack] = nativeNestedTry()\ntry\ntry\nz = nativeThrowAtIndex();\n",
            "catch inner\nrethrow(inner);\nend\ncatch outer\ny = 7;\nid = outer.identifier;\nstack = outer.stack;\nend\nend\n",
            "function z = nativeThrowAtIndex()\nvalues = [1, 2];\nz = values(3);\nend\n",
            "function [y, id] = nativeNestedControl(x)\nid = 0;\ntry\nif x < 0\nvalues = [1, 2];\nz = values(3);\nend\ny = x + 1;\ncatch e\ny = 0;\nid = e.identifier;\nend\nend\n",
            "function [id, kept] = nativeBareThrow()\n",
            "id = 'unexpected'; ans = 62;\n",
            "e = MException('Fixture:NativeThrow', 'message');\n",
            "try\nthrow(e)\ncatch caught\nid = caught.identifier;\nend\n",
            "kept = ans;\nend\n",
        ),
    );
    let unit = block_on(session.compile_executable_unit(source, None)).expect("compile unit");
    let bare_throw = ProcedureInvocation {
        target: native_exception_fixture_local_target(&unit, "nativeBareThrow"),
        arguments: crate::ProcedureArguments::Source(Vec::new()),
        requested_outputs: 2,
    };
    let interpreted_bare_throw = block_on(session.invoke_executable(
        &unit,
        bare_throw.clone(),
        &InvocationControl::default(),
    ))
    .expect("interpreted caught bare throw");
    let native_bare_throw = block_on(session.invoke_executable(
        &unit,
        bare_throw,
        &InvocationControl::default().force_generic_native(),
    ))
    .expect("native caught bare throw");
    assert_eq!(native_bare_throw, interpreted_bare_throw);
    assert_output_values(
        &native_bare_throw,
        &[
            runmat_value::Value::CharArray(runmat_value::CharArray::new_row("Fixture:NativeThrow")),
            runmat_value::Value::Num(62.0),
        ],
    );
    let no_error = ProcedureInvocation {
        target: native_exception_fixture_local_target(&unit, "nativeTryOk"),
        arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(4.0)]),
        requested_outputs: 1,
    };
    let established_no_error =
        block_on(session.invoke_executable(&unit, no_error.clone(), &InvocationControl::default()))
            .expect("established no-error try path");
    let native_no_error = block_on(session.invoke_executable(
        &unit,
        no_error,
        &InvocationControl::default().force_generic_native(),
    ))
    .expect("native no-error try path");
    assert_eq!(native_no_error, established_no_error);
    assert_single_output(&native_no_error, runmat_value::Value::Num(5.0));

    let invocation = ProcedureInvocation {
        target: ProcedureTarget::Function("nativeTry".into()),
        arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(-1.0)]),
        requested_outputs: 2,
    };
    let established = block_on(session.invoke_executable(
        &unit,
        invocation.clone(),
        &InvocationControl::default(),
    ))
    .expect("established caught-error path");
    let native = block_on(session.invoke_executable(
        &unit,
        invocation,
        &InvocationControl::default().force_generic_native(),
    ))
    .expect("native caught-error path");
    assert_eq!(native, established);
    assert_output_values(
        &native,
        &[
            runmat_value::Value::Num(-1.0),
            runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
                "RunMat:IndexOutOfBounds",
            )),
        ],
    );

    let nested = ProcedureInvocation {
        target: native_exception_fixture_local_target(&unit, "nativeNestedTry"),
        arguments: crate::ProcedureArguments::Source(Vec::new()),
        requested_outputs: 3,
    };
    let established_nested =
        block_on(session.invoke_executable(&unit, nested.clone(), &InvocationControl::default()))
            .expect("established nested catch/rethrow path");
    let native_nested = block_on(session.invoke_executable(
        &unit,
        nested,
        &InvocationControl::default().force_generic_native(),
    ))
    .expect("native nested catch/rethrow path");
    assert_eq!(native_nested, established_nested);
    let values = native_nested.as_slice();
    assert_eq!(
        &values[..2],
        &[
            runmat_value::Value::Num(7.0),
            runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
                "RunMat:IndexOutOfBounds",
            )),
        ],
    );
    let runmat_value::Value::StructArray(stack) = &values[2] else {
        panic!(
            "expected the retained native caller chain, got {:?}",
            values[2]
        );
    };
    assert_eq!(stack.shape(), &[2, 1]);
    assert_eq!(
        stack.field_values("line").unwrap(),
        [
            runmat_value::Value::Num(34.0),
            runmat_value::Value::Num(22.0)
        ]
    );
    let char_row = |text| runmat_value::Value::CharArray(runmat_value::CharArray::new_row(text));
    assert_eq!(
        stack.field_values("name").unwrap(),
        [char_row("nativeThrowAtIndex"), char_row("nativeNestedTry")]
    );

    for (argument, expected) in [
        (
            -1.0,
            vec![
                runmat_value::Value::Num(0.0),
                runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
                    "RunMat:IndexOutOfBounds",
                )),
            ],
        ),
        (
            4.0,
            vec![runmat_value::Value::Num(5.0), runmat_value::Value::Num(0.0)],
        ),
    ] {
        let nested_control = ProcedureInvocation {
            target: native_exception_fixture_local_target(&unit, "nativeNestedControl"),
            arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(argument)]),
            requested_outputs: 2,
        };
        let established = block_on(session.invoke_executable(
            &unit,
            nested_control.clone(),
            &InvocationControl::default(),
        ))
        .expect("established nested-control try path");
        let native = block_on(session.invoke_executable(
            &unit,
            nested_control,
            &InvocationControl::default().force_generic_native(),
        ))
        .expect("native nested-control try path");
        assert_eq!(native, established);
        assert_output_values(&native, &expected);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn forced_generic_native_rethrow_shorthand_preserves_lexical_catch() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.set_compat_mode(runmat_parser::CompatMode::RunMat);
    let source = ExecutableSource::new(
        "core-native-rethrow@1",
        "nativeRethrow.m",
        "function id = nativeRethrow()\ntry\ntry\nvalues = [1, 2];\nvalue = values(3);\ncatch\ncallbackRethrow();\nend\ncatch outer\nid = outer.identifier;\nend\nend\nfunction id = callbackRethrow()\nrethrow();\nend\n",
    );
    let unit = block_on(session.compile_executable_unit(source, None)).expect("compile unit");
    let invocation = ProcedureInvocation {
        target: ProcedureTarget::Function("nativeRethrow".into()),
        arguments: crate::ProcedureArguments::Source(Vec::new()),
        requested_outputs: 1,
    };
    let established = block_on(session.invoke_executable(
        &unit,
        invocation.clone(),
        &InvocationControl::default(),
    ))
    .expect("VM rethrow shorthand");
    let native = block_on(session.invoke_executable(
        &unit,
        invocation,
        &InvocationControl::default().force_generic_native(),
    ))
    .expect("native rethrow shorthand");
    assert_eq!(native, established);
    assert_single_output(
        &native,
        runmat_value::Value::CharArray(runmat_value::CharArray::new_row("RunMat:IndexOutOfBounds")),
    );
    for control in [
        InvocationControl::default(),
        InvocationControl::default().force_generic_native(),
    ] {
        let error = block_on(session.invoke_executable(
            &unit,
            ProcedureInvocation {
                target: native_exception_fixture_local_target(&unit, "callbackRethrow"),
                arguments: crate::ProcedureArguments::Source(Vec::new()),
                requested_outputs: 1,
            },
            &control,
        ))
        .expect_err("the prior invocation's catch must not escape into a later callback");
        let RunError::Runtime(error) = error else {
            panic!("missing active catch must remain a runtime error");
        };
        assert_eq!(error.identifier(), Some("RunMat:rethrow:NoActiveCatch"));
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn forced_generic_native_executable_lane_matches_async_suspension_resume() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.set_compat_mode(runmat_parser::CompatMode::RunMat);
    let source = ExecutableSource::new(
        "core-native-async-test@1",
        "nativeAwait.m",
        "async function y = asyncPass(x)\ny = x + 1;\nend\nasync function y = asyncFail()\nvalues = [1, 2];\ny = values(3);\nend\nfunction resetAsyncCount()\nglobal asyncResumeCount\nasyncResumeCount = 0;\nend\nasync function y = nativeAwait(x)\ny = await(asyncPass(x));\nend\nasync function y = nativeSpawnAwait(x)\ntask = spawn(asyncPass(x));\ny = await(task);\nend\nasync function [y, count] = nativeNoReplay(x)\nglobal asyncResumeCount\nasyncResumeCount = asyncResumeCount + 1;\ny = await(asyncPass(x));\ncount = asyncResumeCount;\nend\nasync function [y, id] = nativeAwaitCatch()\ntry\ny = await(asyncFail());\nid = 0;\ncatch e\ny = 7;\nid = e.identifier;\nend\nend\n",
    );
    let unit = block_on(session.compile_executable_unit(source, None)).expect("compile async unit");

    for function in ["nativeAwait", "nativeSpawnAwait"] {
        let invocation = ProcedureInvocation {
            target: ProcedureTarget::Function(function.into()),
            arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(4.0)]),
            requested_outputs: 1,
        };
        let established = block_on(session.invoke_executable(
            &unit,
            invocation.clone(),
            &InvocationControl::default(),
        ))
        .expect("established async path");
        let native = block_on(session.invoke_executable(
            &unit,
            invocation,
            &InvocationControl::default().force_generic_native(),
        ))
        .expect("native async path");
        assert_eq!(native, established);
        assert_single_output(&native, runmat_value::Value::Num(5.0));
    }

    let reset = ProcedureInvocation {
        target: ProcedureTarget::Function("resetAsyncCount".into()),
        arguments: crate::ProcedureArguments::Source(Vec::new()),
        requested_outputs: 0,
    };
    let no_replay = ProcedureInvocation {
        target: ProcedureTarget::Function("nativeNoReplay".into()),
        arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(4.0)]),
        requested_outputs: 2,
    };
    block_on(session.invoke_executable(&unit, reset.clone(), &InvocationControl::default()))
        .expect("reset established async counter");
    let established = block_on(session.invoke_executable(
        &unit,
        no_replay.clone(),
        &InvocationControl::default(),
    ))
    .expect("established no-replay async path");
    block_on(session.invoke_executable(&unit, reset, &InvocationControl::default()))
        .expect("reset native async counter");
    let native = block_on(session.invoke_executable(
        &unit,
        no_replay,
        &InvocationControl::default().force_generic_native(),
    ))
    .expect("native no-replay async path");
    assert_eq!(native, established);
    assert_output_values(
        &native,
        &[runmat_value::Value::Num(5.0), runmat_value::Value::Num(1.0)],
    );

    let caught = ProcedureInvocation {
        target: ProcedureTarget::Function("nativeAwaitCatch".into()),
        arguments: crate::ProcedureArguments::Source(Vec::new()),
        requested_outputs: 2,
    };
    let established =
        block_on(session.invoke_executable(&unit, caught.clone(), &InvocationControl::default()))
            .expect("established caught async failure");
    let native = block_on(session.invoke_executable(
        &unit,
        caught,
        &InvocationControl::default().force_generic_native(),
    ))
    .expect("native caught async failure");
    assert_eq!(native, established);
    assert_output_values(
        &native,
        &[
            runmat_value::Value::Num(7.0),
            runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
                "RunMat:IndexOutOfBounds",
            )),
        ],
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn forced_generic_native_executable_lane_matches_lexical_capture_calls_and_handles() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.set_compat_mode(runmat_parser::CompatMode::RunMat);
    let source = ExecutableSource::new(
        "core-native-captures-test@1",
        "nativeCaptures.m",
        r#"function [direct, sharedAfter, handled, anonymous, recursive, escaped, transit] = nativeCaptures(x)
handle = @bump;
early = @() bump(0);
shared = x;
early();
function y = bump(delta)
shared = shared + delta;
y = shared;
end
direct = bump(2);
sharedAfter = shared;
handled = feval(handle, 3);
offset = 10;
closure = @(value) value + offset;
anonymous = feval(closure, 1);
recursive = nestedRecursive(3);
returned = makeAdder(7);
escaped = feval(returned, 2);
reader = @() nestedRead() + shared;
bump(1);
transit = reader();
function y = nestedRead()
y = shared;
end
function y = nestedRecursive(n)
if n <= 1
y = shared;
else
y = shared + nestedRecursive(n - 1);
end
end
function result = makeAdder(base)
function y = add(value)
y = base + value;
end
result = @add;
end
end
"#,
    );
    let unit =
        block_on(session.compile_executable_unit(source, None)).expect("compile capture unit");
    let invocation = ProcedureInvocation {
        target: ProcedureTarget::Function("nativeCaptures".into()),
        arguments: crate::ProcedureArguments::Source(vec![runmat_value::Value::Num(4.0)]),
        requested_outputs: 7,
    };
    let established = block_on(session.invoke_executable(
        &unit,
        invocation.clone(),
        &InvocationControl::default(),
    ))
    .expect("established capture path");
    let native = block_on(session.invoke_executable(
        &unit,
        invocation,
        &InvocationControl::default().force_generic_native(),
    ))
    .expect("native capture path");
    assert_eq!(native, established);
    assert_output_values(
        &native,
        &[
            runmat_value::Value::Num(6.0),
            runmat_value::Value::Num(6.0),
            runmat_value::Value::Num(9.0),
            runmat_value::Value::Num(11.0),
            // feval published shared = 9; three recursive reads sum to 27.
            runmat_value::Value::Num(27.0),
            runmat_value::Value::Num(9.0),
            runmat_value::Value::Num(19.0),
        ],
    );
}
