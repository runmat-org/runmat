//! Browser job owner: `batch(fcn, N, {args})` and `createJob`/`submit` jobs
//! run as tasks on the session's browser worker (serial or isolated). The
//! service records each job's task, so `wait`, `fetchOutputs`, `State`,
//! `cancel` and `parcluster().Jobs` read the task through the same driver
//! that runs `parfeval` work. Jobs live as long as the browser session.
use runmat_execution::{ExecutionHandleSnapshot, ExecutionHandleState, JobHandle, JobId, RunId};
use runmat_runtime::execution::{
    DeferredCall, DurableJobOptions, ExecutionServiceError, HistoricalJobState,
    RuntimeExecutionServices,
};
use runmat_value::{SharedJobHandle, Value};

use super::super::resources::browser_request;
use super::BrowserExecutionService;

/// One submitted browser job and the worker task that runs it.
#[derive(Clone, Debug)]
pub(super) struct BrowserJob {
    pub(super) handle: JobHandle,
    pub(super) task: runmat_execution::TaskHandle,
}

impl BrowserExecutionService {
    pub(super) fn browser_job_options(&self) -> DurableJobOptions {
        DurableJobOptions {
            idempotency_key: None,
            retention_millis: 24 * 60 * 60 * 1000,
            resources: browser_request(self.capabilities, Vec::new()),
            current_folder: None,
            pool: None,
            num_threads: None,
            scheduler: None,
            job_storage_location: None,
            task_hooks: Vec::new(),
        }
    }

    /// Queue `call` on the browser worker and record it as a job.
    pub(super) fn submit_browser_job(
        &self,
        call: DeferredCall,
        options: DurableJobOptions,
    ) -> Result<JobHandle, ExecutionServiceError> {
        if let runmat_types::SpawnSafetyFact::NotSpawnSafe { reason } = call.spawn_safety {
            return Err(ExecutionServiceError::SpawnUnsafe(reason));
        }
        if options.scheduler.is_some() {
            return Err(ExecutionServiceError::Failed(
                "scheduler jobs require the native supervisor".into(),
            ));
        }
        if options.current_folder.is_some() || options.pool.is_some() {
            return Err(runmat_runtime::runtime_error::semantic_error(
                "RunMat:batch:UnsupportedSignature",
                "browser jobs run in the session folder on one browser worker; CurrentFolder and Pool need a native local worker",
            )
            .into());
        }
        let future = self.create_future(call)?;
        let task = self.spawn(&future)?;
        let mut jobs = self.jobs.borrow_mut();
        let sequence = jobs.len() as u64;
        let id = JobId::derive(&[self.scope_id.bytes(), b"job", &sequence.to_be_bytes()]);
        let handle = JobHandle {
            id,
            run_id: RunId::derive(&[id.bytes(), b"run"]),
            generation: 1,
            outputs: future.outputs.clone(),
        };
        jobs.push(BrowserJob {
            handle: handle.clone(),
            task,
        });
        Ok(handle)
    }

    /// The worker task of a job this service issued.
    pub(super) fn job_task(
        &self,
        job: &SharedJobHandle,
    ) -> Result<runmat_execution::TaskHandle, ExecutionServiceError> {
        self.jobs
            .borrow()
            .iter()
            .find(|record| record.handle == *job.as_ref())
            .map(|record| record.task.clone())
            .ok_or(ExecutionServiceError::UnknownHandle)
    }

    pub(super) fn inspect_browser_job(
        &self,
        job: &SharedJobHandle,
    ) -> Result<ExecutionHandleSnapshot, ExecutionServiceError> {
        let task = self.job_task(job)?;
        let snapshot = self.inspect_task(&task)?;
        Ok(ExecutionHandleSnapshot {
            state: snapshot.state,
            outputs: job.outputs.clone(),
            read: false,
        })
    }

    /// Jobs this session submitted, in submission order.
    pub(super) fn browser_jobs(&self) -> Vec<JobHandle> {
        self.jobs
            .borrow()
            .iter()
            .map(|record| record.handle.clone())
            .collect()
    }

    /// `wait(job, state)`: a browser job is queued when submitted and runs
    /// before it finishes, so a later state is evidence of an earlier one. A
    /// job cancelled before it ran never reached Running.
    pub(super) async fn wait_for_browser_job_state(
        &self,
        job: &SharedJobHandle,
        state: HistoricalJobState,
        observe_once: bool,
        runtime: &runmat_runtime::context::RuntimeContext,
    ) -> Result<bool, ExecutionServiceError> {
        loop {
            if runtime.is_cancelled() {
                return Err(ExecutionServiceError::Cancelled);
            }
            let current = self.inspect_browser_job(job)?.state;
            let reached = match (state, current) {
                (_, ExecutionHandleState::Deferred) => false,
                (HistoricalJobState::Queued, _) => true,
                (HistoricalJobState::Running, ExecutionHandleState::Queued) => false,
                (HistoricalJobState::Running, ExecutionHandleState::Cancelled) => false,
                (HistoricalJobState::Running, _) => true,
            };
            if reached || observe_once {
                return Ok(reached);
            }
            if matches!(
                current,
                ExecutionHandleState::Finished
                    | ExecutionHandleState::Failed
                    | ExecutionHandleState::Cancelled
            ) {
                return Err(runmat_runtime::runtime_error::semantic_error(
                    "RunMat:wait:StateNotReached",
                    "the browser job is terminal without reaching the requested state",
                )
                .into());
            }
            let task = Value::Task(self.job_task(job)?.into());
            if let Some(waiting) = self.pending_wake(&task)? {
                waiting.await?;
            }
        }
    }
}
