//! Exercise the admitted issuing-service boundary shared by Job observers.
use super::*;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
};
use crate::execution::{
    AwaitAction, DeferredCall, ExecutionServiceError, FutureCompletionRef, RootedValueSequence,
    RuntimeExecutionService, RuntimeExecutionServices,
};
use runmat_execution::{
    CancellationReason, ExecutionHandleSnapshot, ExecutionScopeId, FutureHandle, JobHandle, JobId,
    OutputContract, PoolHandle, PoolRequest, PoolSnapshot, RunId, TaskHandle, TaskResultClaim,
};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    time::Duration,
};

struct ManagedParallel(ManagedHostEffectLedger);
impl RuntimeParallelService for ManagedParallel {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }
    fn placement_resources(&self) -> RuntimeParallelResources {
        let snapshot = self.0.snapshot();
        RuntimeParallelResources {
            memory_available_bytes: Some(snapshot.free_bytes()),
            epoch: snapshot.epoch,
            ..RuntimeParallelResources::default()
        }
    }
    fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

// All ordinary execution stays with the serial owner. Only the issuing job's
// inspection and pending-observation boundary are controlled by this fixture.
struct Jobs {
    serial: RuntimeExecutionService,
    job: runmat_value::SharedJobHandle,
    state: Cell<ExecutionHandleState>,
    inspected: Cell<usize>,
    retired: Cell<usize>,
    inspection_requests: Cell<usize>,
    pending_inspection: Cell<bool>,
    cancelled: Cell<usize>,
    cancel_on_inspection: Cell<bool>,
    cancellation: runmat_execution::cancellation::CancellationSource,
    ledger: ManagedHostEffectLedger,
    owner: Cell<Option<crate::context::RuntimeContextLocalId>>,
    progress_failure: RefCell<Option<ExecutionServiceError>>,
    history: Cell<Option<crate::execution::HistoricalJobState>>,
}
impl Jobs {
    fn new(ledger: ManagedHostEffectLedger) -> Self {
        Self {
            serial: RuntimeExecutionService::new(),
            job: runmat_value::SharedJobHandle::new(JobHandle {
                id: JobId::derive(&[b"finite-wait-job"]),
                run_id: RunId::derive(&[b"finite-wait-run"]),
                generation: 1,
                outputs: OutputContract {
                    requested_outputs: 0,
                    owned_work: None,
                },
            }),
            state: Cell::new(ExecutionHandleState::Running),
            inspected: Cell::new(0),
            retired: Cell::new(0),
            inspection_requests: Cell::new(0),
            pending_inspection: Cell::new(false),
            cancelled: Cell::new(0),
            cancel_on_inspection: Cell::new(false),
            cancellation: runmat_execution::cancellation::CancellationSource::new(),
            ledger,
            owner: Cell::new(None),
            progress_failure: RefCell::new(None),
            history: Cell::new(None),
        }
    }
}
impl RuntimeExecutionServices for Jobs {
    fn scope_id(&self) -> ExecutionScopeId {
        self.serial.scope_id()
    }
    fn current_pool(&self) -> Result<Option<PoolSnapshot>, ExecutionServiceError> {
        self.serial.current_pool()
    }
    fn ensure_pool(&self, request: PoolRequest) -> Result<PoolSnapshot, ExecutionServiceError> {
        self.serial.ensure_pool(request)
    }
    fn close_pool(&self, pool: &PoolHandle) -> Result<(), ExecutionServiceError> {
        self.serial.close_pool(pool)
    }
    fn create_future(&self, call: DeferredCall) -> Result<FutureHandle, ExecutionServiceError> {
        self.serial.create_future(call)
    }
    fn spawn(&self, future: &FutureHandle) -> Result<TaskHandle, ExecutionServiceError> {
        self.serial.spawn(future)
    }
    fn inspect_future(
        &self,
        future: &FutureHandle,
    ) -> Result<ExecutionHandleSnapshot, ExecutionServiceError> {
        self.serial.inspect_future(future)
    }
    fn inspect_task(
        &self,
        task: &TaskHandle,
    ) -> Result<ExecutionHandleSnapshot, ExecutionServiceError> {
        self.serial.inspect_task(task)
    }
    fn claim_next_task_result(
        &self,
        tasks: &[runmat_value::SharedTaskHandle],
    ) -> Result<TaskResultClaim, ExecutionServiceError> {
        self.serial.claim_next_task_result(tasks)
    }
    fn mark_task_result_read(&self, task: &TaskHandle) -> Result<(), ExecutionServiceError> {
        self.serial.mark_task_result_read(task)
    }
    fn begin_await(&self, value: Value) -> Result<AwaitAction, ExecutionServiceError> {
        assert!(
            !matches!(value, Value::Job(_)),
            "wait must not consume job results"
        );
        self.serial.begin_await(value)
    }
    fn complete_future(
        &self,
        future: FutureCompletionRef<'_>,
        result: Result<RootedValueSequence, ExecutionServiceError>,
    ) -> Result<(), ExecutionServiceError> {
        self.serial.complete_future(future, result)
    }
    fn drain_scope(&self, reason: CancellationReason) {
        self.serial.drain_scope(reason)
    }
    fn cancel(
        &self,
        value: &Value,
        reason: CancellationReason,
    ) -> Result<(), ExecutionServiceError> {
        self.cancelled.set(self.cancelled.get() + 1);
        self.serial.cancel(value, reason)
    }
    fn inspect_job(
        &self,
        job: &runmat_value::SharedJobHandle,
    ) -> Result<ExecutionHandleSnapshot, ExecutionServiceError> {
        if job != &self.job {
            return Err(ExecutionServiceError::UnknownHandle);
        }
        self.inspected.set(self.inspected.get() + 1);
        assert!(
            self.ledger.snapshot().live_reserved_bytes > 0,
            "inspection remains admitted"
        );
        if self.cancel_on_inspection.get() {
            self.cancellation.cancel(CancellationReason::User);
        }
        Ok(ExecutionHandleSnapshot {
            state: self.state.get(),
            outputs: self.job.outputs.clone(),
            read: false,
        })
    }
    fn wait_for_job_state_in_context<'a>(
        &'a self,
        job: &'a runmat_value::SharedJobHandle,
        state: crate::execution::HistoricalJobState,
        _observe_once: bool,
        runtime: &'a RuntimeContext,
    ) -> Result<
        crate::execution::AdmittedExecutionSupervisor<'a, bool, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        if self.owner.get() != Some(runtime.local_identity()) || job != &self.job {
            return Err(ExecutionServiceError::ForeignScope);
        }
        let reached = self.history.get().ok_or_else(|| {
            ExecutionServiceError::from(crate::runtime_error::semantic_error(
                "RunMat:wait:UnsupportedState",
                "fixture has no selected historical observer",
            ))
        })?;
        crate::execution::admit_execution_supervisor_with(runtime, move || async move {
            self.inspection_requests
                .set(self.inspection_requests.get() + 1);
            if self.pending_inspection.get() {
                std::future::pending::<()>().await;
            }
            assert!(self.ledger.snapshot().live_reserved_bytes > 0);
            if self.cancel_on_inspection.get() {
                self.cancellation.cancel(CancellationReason::User);
            }
            Ok(state == reached || state == crate::execution::HistoricalJobState::Queued)
        })
    }

    fn inspect_job_in_context<'a>(
        &'a self,
        job: &'a runmat_value::SharedJobHandle,
        runtime: &'a RuntimeContext,
    ) -> Result<
        crate::execution::AdmittedExecutionSupervisor<
            'a,
            ExecutionHandleSnapshot,
            ExecutionServiceError,
        >,
        ExecutionServiceError,
    > {
        if self.owner.get() != Some(runtime.local_identity()) {
            return Err(ExecutionServiceError::ForeignScope);
        }
        struct Retired<'a>(&'a Jobs);
        impl Drop for Retired<'_> {
            fn drop(&mut self) {
                assert!(
                    self.0.ledger.snapshot().live_reserved_bytes > 0,
                    "child storage retires before its funding"
                );
                self.0.retired.set(self.0.retired.get() + 1);
            }
        }
        crate::execution::admit_execution_supervisor_with(runtime, || async move {
            let _retired = Retired(self);
            self.inspection_requests
                .set(self.inspection_requests.get() + 1);
            if self.pending_inspection.get() {
                std::future::pending::<()>().await;
            }
            self.inspect_job(job)
        })
    }
    fn wait_pending<'a>(
        &'a self,
        value: &Value,
        runtime: &'a RuntimeContext,
    ) -> Result<
        Option<crate::execution::AdmittedExecutionSupervisor<'a, (), ExecutionServiceError>>,
        ExecutionServiceError,
    > {
        if self.owner.get() != Some(runtime.local_identity()) {
            return Err(ExecutionServiceError::ForeignScope);
        }
        assert!(matches!(value, Value::Job(job) if job == &self.job));
        let failure = self
            .progress_failure
            .borrow_mut()
            .take()
            .expect("zero-timeout observation must never start a progress waiter");
        crate::execution::admit_execution_supervisor_with(runtime, || async move {
            self.state.set(ExecutionHandleState::Failed);
            Err(failure)
        })
        .map(Some)
    }
}

fn fixture(capacity: u64) -> (RuntimeContext, Rc<Jobs>, ManagedHostEffectLedger) {
    let ledger = ManagedHostEffectLedger::new(capacity);
    let jobs = Rc::new(Jobs::new(ledger.clone()));
    let context = RuntimeContext::with_cancellation(jobs.clone(), jobs.cancellation.token())
        .with_service_ports(
            RuntimeServicePorts::default()
                .without_timing()
                .with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
        );
    jobs.owner.set(Some(context.local_identity()));
    (context, jobs, ledger)
}

#[test]
fn selected_job_details_reports_one_current_state_without_partial_publication() {
    use crate::builtins::io::disp::DETAILS_STAGED_BINDING;
    use crate::dispatcher::call_selected_builtin_async_with_outputs;

    let (runtime, jobs, ledger) = fixture(1 << 20);
    let arguments = [Value::Job(jobs.job.clone())];
    let details = |runtime: &RuntimeContext| {
        futures::executor::block_on(call_selected_builtin_async_with_outputs(
            DETAILS_STAGED_BINDING,
            &arguments,
            0,
            Some(runtime.clone()),
        ))
    };

    let foreign = RuntimeContext::new(jobs.clone());
    {
        let _scope = foreign.enter();
        let capture = crate::console::begin_capture().unwrap();
        assert_eq!(
            details(&foreign).unwrap_err().identifier(),
            Some("RunMat:parallel:ExecutionService")
        );
        assert!(capture.finish_entries().is_empty());
        assert_eq!(jobs.inspection_requests.get(), 0);
    }

    let _scope = runtime.enter();
    for (state, expected) in [
        (ExecutionHandleState::Running, "running"),
        (ExecutionHandleState::Cancelled, "finished"),
    ] {
        jobs.state.set(state);
        let ordinary =
            futures::executor::block_on(crate::parallel::introspection::load_member_in_context(
                &runtime,
                &arguments[0],
                "State",
            ));
        assert_eq!(ordinary.unwrap().unwrap(), Value::string(expected));
        let previous = jobs.inspection_requests.get();
        let capture = crate::console::begin_capture().unwrap();
        assert!(details(&runtime).unwrap().is_empty());
        let entries = capture.finish_entries();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].stream, crate::console::ConsoleStream::Stdout);
        assert_eq!(
            entries[0].text.as_str(),
            format!("parallel.Job with supported properties:\n  State: \"{expected}\"\n")
        );
        assert!(entries[0].text.has_managed_backing());
        assert_eq!(jobs.inspection_requests.get(), previous + 1);
        assert_eq!(jobs.inspected.get(), jobs.inspection_requests.get());
        assert_eq!(jobs.retired.get(), jobs.inspection_requests.get());
    }
    let baseline = ledger.snapshot().live_reserved_bytes;
    let previous = jobs.inspection_requests.get();
    let capture = crate::console::begin_capture().unwrap();
    jobs.cancel_on_inspection.set(true);
    assert!(details(&runtime).is_err());
    assert_eq!(jobs.inspection_requests.get(), previous + 1);
    assert_eq!(jobs.retired.get(), previous + 1);
    assert!(capture.finish_entries().is_empty());
    assert_eq!(ledger.snapshot().live_reserved_bytes, baseline);
    assert_eq!(jobs.cancelled.get(), 0, "reporting never cancels the Job");
}

#[test]
fn finished_wait_preserves_issuing_progress_detail_and_refuses_a_foreign_context() {
    #[derive(Debug)]
    struct OriginalDiagnostic;
    impl std::fmt::Display for OriginalDiagnostic {
        fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("original selected scheduler diagnostic source")
        }
    }
    impl std::error::Error for OriginalDiagnostic {}
    let (runtime, jobs, ledger) = fixture(1 << 20);
    let job = Value::Job(jobs.job.clone());
    *jobs.progress_failure.borrow_mut() = Some(
        crate::build_runtime_error("original selected scheduler diagnostic")
            .with_identifier("Cluster:OriginalSchedulerFailure")
            .with_source(OriginalDiagnostic)
            .build()
            .into(),
    );
    let foreign = RuntimeContext::new(jobs.clone());
    let failure = futures::executor::block_on(wait_finished(&foreign, &job, None)).unwrap_err();
    assert_eq!(failure.identifier(), Some("RunMat:parallel:ForeignScope"));
    assert!(!failure
        .to_string()
        .contains("original selected scheduler diagnostic"));
    assert_eq!(jobs.inspected.get(), 0);
    let failure = futures::executor::block_on(wait_finished(&runtime, &job, None)).unwrap_err();
    assert_eq!(
        failure.identifier(),
        Some("Cluster:OriginalSchedulerFailure")
    );
    assert_eq!(failure.message, "original selected scheduler diagnostic");
    let mut source = std::error::Error::source(&failure);
    let mut found_original = false;
    while let Some(cause) = source {
        found_original |= cause.is::<OriginalDiagnostic>();
        source = cause.source();
    }
    assert!(
        found_original,
        "the original typed diagnostic source must remain owned"
    );
    assert_eq!(jobs.inspected.get(), 2);
    assert_eq!(jobs.cancelled.get(), 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    // A snapshot-only failure still uses the ordinary generic contract, and
    // plain wait still returns for terminal scheduler failure without fetch.
    assert_eq!(
        futures::executor::block_on(wait_finished(&runtime, &job, None))
            .unwrap_err()
            .identifier(),
        Some("RunMat:wait:JobFailed")
    );
    drop(futures::executor::block_on(wait(&runtime, job)).unwrap());
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn finite_job_wait_uses_admitted_service_and_retires_without_clock_or_result_consumption() {
    let (runtime, jobs, ledger) = fixture(1 << 20);
    let job = Value::Job(jobs.job.clone());
    assert!(
        !futures::executor::block_on(wait_finished(&runtime, &job, Some(Duration::ZERO))).unwrap()
    );
    assert_eq!(jobs.inspected.get(), 1);
    assert_eq!(jobs.inspection_requests.get(), 1);
    assert_eq!(jobs.retired.get(), 1);
    assert_eq!(jobs.cancelled.get(), 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert!(ledger.snapshot().peak_reserved_bytes > 0);
    jobs.pending_inspection.set(true);
    assert!(
        !futures::executor::block_on(wait_finished(&runtime, &job, Some(Duration::ZERO))).unwrap()
    );
    assert_eq!(
        jobs.inspected.get(),
        1,
        "pending inspection did not publish a snapshot"
    );
    assert_eq!(
        jobs.inspection_requests.get(),
        2,
        "one admitted inspection per zero-timeout call"
    );
    assert_eq!(jobs.retired.get(), 2);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    jobs.pending_inspection.set(false);
    jobs.state.set(ExecutionHandleState::Finished);
    for state in [
        Value::from("finished"),
        Value::CharArray(runmat_value::CharArray::new_row("finished")),
    ] {
        let args = [job.clone(), state, Value::Num(0.0)];
        let output = futures::executor::block_on(
            crate::call_builtin_sequence_async_with_outputs_in_context(&runtime, "wait", &args, 1),
        )
        .unwrap();
        assert_eq!(output.as_slice(), &[Value::Bool(true)]);
        drop(output);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
    let args = [job.clone(), Value::from("finished")];
    drop(
        futures::executor::block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
            &runtime, "wait", &args, 0,
        ))
        .unwrap(),
    );
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(jobs.cancelled.get(), 0);
    assert!(!jobs.cancellation.token().is_cancelled());
    let unsupported = futures::executor::block_on(wait_historical(
        &runtime,
        &job,
        crate::execution::HistoricalJobState::Queued,
        Some(Duration::ZERO),
    ))
    .unwrap_err();
    assert_eq!(
        unsupported.identifier(),
        Some("RunMat:wait:UnsupportedState")
    );
    jobs.history
        .set(Some(crate::execution::HistoricalJobState::Queued));
    let requests = jobs.inspection_requests.get();
    assert!(!futures::executor::block_on(wait_historical(
        &runtime,
        &job,
        crate::execution::HistoricalJobState::Running,
        Some(Duration::ZERO)
    ))
    .unwrap());
    assert_eq!(jobs.inspection_requests.get(), requests + 1);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    jobs.pending_inspection.set(true);
    assert!(!futures::executor::block_on(wait_historical(
        &runtime,
        &job,
        crate::execution::HistoricalJobState::Running,
        Some(Duration::ZERO)
    ))
    .unwrap());
    assert_eq!(jobs.inspection_requests.get(), requests + 2);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    jobs.pending_inspection.set(false);
    jobs.history
        .set(Some(crate::execution::HistoricalJobState::Running));
    let args = [job.clone(), Value::from("running"), Value::Num(0.)];
    let output = futures::executor::block_on(
        crate::call_builtin_sequence_async_with_outputs_in_context(&runtime, "wait", &args, 1),
    )
    .unwrap();
    assert_eq!(output.as_slice(), &[Value::Bool(true)]);
    drop(output);
    assert!(futures::executor::block_on(wait_historical(
        &runtime,
        &job,
        crate::execution::HistoricalJobState::Running,
        None
    ))
    .unwrap());
    let foreign = RuntimeContext::new(jobs.clone());
    assert_eq!(
        futures::executor::block_on(wait_historical(
            &foreign,
            &job,
            crate::execution::HistoricalJobState::Running,
            Some(Duration::ZERO)
        ))
        .unwrap_err()
        .identifier(),
        Some("RunMat:parallel:ForeignScope")
    );
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(jobs.cancelled.get(), 0);
}

#[test]
fn finite_wait_denial_revocation_and_cancellation_do_not_publish_timeout() {
    let (runtime, jobs, ledger) = fixture(0);
    let job = Value::Job(jobs.job.clone());
    jobs.history
        .set(Some(crate::execution::HistoricalJobState::Running));
    assert!(futures::executor::block_on(wait_historical(
        &runtime,
        &job,
        crate::execution::HistoricalJobState::Running,
        Some(Duration::ZERO)
    ))
    .is_err());
    assert!(
        futures::executor::block_on(wait_finished(&runtime, &job, Some(Duration::ZERO))).is_err()
    );
    assert_eq!(jobs.inspected.get(), 0);
    assert_eq!(jobs.inspection_requests.get(), 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let (runtime, jobs, ledger) = fixture(1 << 20);
    let job = Value::Job(jobs.job.clone());
    ledger.revoke();
    assert!(
        futures::executor::block_on(wait_finished(&runtime, &job, Some(Duration::ZERO))).is_err()
    );
    assert_eq!(jobs.inspected.get(), 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let (runtime, jobs, ledger) = fixture(1 << 20);
    let job = Value::Job(jobs.job.clone());
    jobs.state.set(ExecutionHandleState::Finished);
    jobs.cancel_on_inspection.set(true);
    let error = futures::executor::block_on(wait_finished(&runtime, &job, Some(Duration::ZERO)))
        .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:parallel:Cancelled"));
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(jobs.cancelled.get(), 0);
    let (runtime, jobs, _) = fixture(1 << 20);
    let job = Value::Job(jobs.job.clone());
    assert!(
        futures::executor::block_on(wait_finished(&runtime, &job, Some(Duration::from_secs(1))))
            .is_err(),
        "positive finite wait still requires an admitted physical timer"
    );
    assert_eq!(jobs.inspected.get(), 0);
    let (runtime, jobs, ledger) = fixture(1 << 20);
    let job = Value::Job(jobs.job.clone());
    jobs.history
        .set(Some(crate::execution::HistoricalJobState::Running));
    jobs.cancel_on_inspection.set(true);
    let cancelled = futures::executor::block_on(wait_historical(
        &runtime,
        &job,
        crate::execution::HistoricalJobState::Running,
        Some(Duration::ZERO),
    ))
    .unwrap_err();
    assert_eq!(cancelled.identifier(), Some("RunMat:parallel:Cancelled"));
    assert_eq!(jobs.inspection_requests.get(), 1);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(jobs.cancelled.get(), 0);
}
