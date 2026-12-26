//! Runtime job handles over the host's existing authenticated remote transport.
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use runmat_execution::{
    ExecutionHandleSnapshot, ExecutionHandleState, JobHandle, JobId, OutputContract,
    ProgramRevision, RunId,
};
use runmat_execution_artifact::{
    GraphExecutionRequest, ProgramExecutionOutputs, ProgramExecutionResponse,
};
use runmat_runtime::context::RuntimeContext;
use runmat_runtime::execution::{
    admit_execution_supervisor_with, AdmittedExecutionSupervisor, DeferredCall,
    ExecutionServiceError, GraphResultReceipt, RemoteJobCluster, RootedValueSequence,
};
use runmat_value::{SharedJobHandle, Value};
mod input_size;
#[cfg(test)]
mod tests;

pub struct RemoteJobSubmission {
    pub run_id: String,
    pub state: ExecutionHandleState,
}

/// A selected session owns this port. Implementations reuse host authentication,
/// signed endpoint admission, encrypted artifacts and request-bound validation.
pub trait RemoteJobTransport {
    fn install_project_policy(
        &self,
        revision: ProgramRevision,
        canonical_policy: Arc<[u8]>,
    ) -> Result<(), ExecutionServiceError>;
    fn resolve_cluster<'a>(
        &'a self,
        profile: &'a str,
        runtime: &'a RuntimeContext,
    ) -> Result<
        AdmittedExecutionSupervisor<'a, RemoteJobCluster, ExecutionServiceError>,
        ExecutionServiceError,
    >;
    fn submit<'a>(
        &'a self,
        cluster: &'a str,
        request: GraphExecutionRequest,
        runtime: &'a RuntimeContext,
    ) -> Result<
        AdmittedExecutionSupervisor<'a, RemoteJobSubmission, ExecutionServiceError>,
        ExecutionServiceError,
    >;
    fn inspect<'a>(
        &'a self,
        run: &'a str,
        runtime: &'a RuntimeContext,
    ) -> Result<
        AdmittedExecutionSupervisor<'a, ExecutionHandleState, ExecutionServiceError>,
        ExecutionServiceError,
    >;
    fn outputs<'a>(
        &'a self,
        run: &'a str,
        runtime: &'a RuntimeContext,
    ) -> Result<
        AdmittedExecutionSupervisor<'a, ProgramExecutionOutputs, ExecutionServiceError>,
        ExecutionServiceError,
    >;
    fn cancel<'a>(
        &'a self,
        run: &'a str,
        runtime: &'a RuntimeContext,
    ) -> Result<AdmittedExecutionSupervisor<'a, (), ExecutionServiceError>, ExecutionServiceError>;
}

pub(crate) struct RemoteJobs {
    pub transport: Rc<dyn RemoteJobTransport>,
    jobs: RefCell<HashMap<JobId, Rc<RemoteJobReceipt>>>,
}

pub(crate) struct RemoteJobReceipt {
    pub handle: JobHandle,
    pub run: String,
    authority: Rc<dyn GraphResultReceipt>,
    state: Cell<ExecutionHandleState>,
    terminal: RefCell<Option<Result<RootedValueSequence, ExecutionServiceError>>>,
    publishing: Cell<bool>,
}

impl RemoteJobs {
    pub fn new(transport: Rc<dyn RemoteJobTransport>) -> Self {
        Self {
            transport,
            jobs: RefCell::new(HashMap::new()),
        }
    }

    pub fn receipt(
        &self,
        job: &SharedJobHandle,
    ) -> Result<Option<Rc<RemoteJobReceipt>>, ExecutionServiceError> {
        let jobs = self.jobs.try_borrow().map_err(|_| {
            ExecutionServiceError::Infrastructure("remote job registry is being mutated".into())
        })?;
        let Some(record) = jobs.get(&job.id) else {
            return Ok(None);
        };
        if &record.handle != job.as_ref() {
            return Err(ExecutionServiceError::UnknownHandle);
        }
        Ok(Some(record.clone()))
    }

    pub fn visit_retained_values(
        &self,
        visitor: &mut dyn FnMut(&Value) -> Option<()>,
    ) -> Option<()> {
        for job in self.jobs.try_borrow().ok()?.values() {
            if let Some(Ok(sequence)) = job.terminal.try_borrow().ok()?.as_ref() {
                for value in sequence.as_slice() {
                    visitor(value)?;
                }
            }
        }
        Some(())
    }

    pub fn submit<'a>(
        &'a self,
        scope: runmat_execution::ExecutionScopeId,
        cluster: &'a str,
        call: DeferredCall,
        runtime: &'a RuntimeContext,
    ) -> Result<
        AdmittedExecutionSupervisor<'a, JobHandle, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        let roots =
            runmat_runtime::execution::RootedValueLease::for_deferred_invocation_in_context(
                &call.invocation,
                runtime,
            )?;
        let outputs = OutputContract {
            requested_outputs: u16::try_from(call.invocation.requested_outputs())
                .map_err(|_| ExecutionServiceError::InvalidOutputContract)?,
            owned_work: None,
        };
        call.require_spawn_admission(&outputs)?;
        let (_, request, authority) = runmat_vm::materialize_deferred_graph_call(
            &call,
            outputs.clone(),
            runmat_execution_artifact::ProgramTarget::portable("portable-executable-unit-v3"),
            Default::default(),
        )
        .map_err(|error| input_size::explain(&call, error))?;
        authority.check_issuing_context(runtime)?;
        drop(roots);
        admit_execution_supervisor_with(runtime, move || async move {
            let submitted = self.transport.submit(cluster, request, runtime)?.await?;
            let handle = JobHandle {
                id: JobId::derive(&[
                    b"remote-runtime-job",
                    scope.bytes(),
                    submitted.run_id.as_bytes(),
                ]),
                run_id: RunId::derive(&[b"remote-server-run", submitted.run_id.as_bytes()]),
                generation: 1,
                outputs,
            };
            let record = Rc::new(RemoteJobReceipt {
                handle: handle.clone(),
                run: submitted.run_id,
                authority,
                state: Cell::new(submitted.state),
                terminal: RefCell::new(None),
                publishing: Cell::new(false),
            });
            let mut jobs = self.jobs.try_borrow_mut().map_err(|_| {
                ExecutionServiceError::Infrastructure(
                    "remote job registry is already borrowed".into(),
                )
            })?;
            if jobs.contains_key(&handle.id) {
                return Err(ExecutionServiceError::Infrastructure(
                    "remote transport reused an issued run identity".into(),
                ));
            }
            jobs.insert(handle.id, record);
            Ok(handle)
        })
    }

    pub fn inspect<'a>(
        &'a self,
        record: Rc<RemoteJobReceipt>,
        runtime: &'a RuntimeContext,
    ) -> Result<
        AdmittedExecutionSupervisor<'a, ExecutionHandleSnapshot, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        record.authority.check_issuing_context(runtime)?;
        admit_execution_supervisor_with(runtime, move || async move {
            if record.terminal.borrow().is_none() {
                record
                    .state
                    .set(self.transport.inspect(&record.run, runtime)?.await?);
            }
            Ok(record.snapshot())
        })
    }

    pub fn wait<'a>(
        &'a self,
        record: Rc<RemoteJobReceipt>,
        runtime: &'a RuntimeContext,
    ) -> Result<AdmittedExecutionSupervisor<'a, (), ExecutionServiceError>, ExecutionServiceError>
    {
        record.authority.check_issuing_context(runtime)?;
        admit_execution_supervisor_with(runtime, move || async move {
            if record.terminal.borrow().is_some() {
                return Ok(());
            }
            if record.publishing.replace(true) {
                return Err(ExecutionServiceError::Infrastructure(
                    "remote job result publication is already in progress".into(),
                ));
            }
            struct Publishing<'a>(&'a Cell<bool>);
            impl Drop for Publishing<'_> {
                fn drop(&mut self) {
                    self.0.set(false);
                }
            }
            let _publishing = Publishing(&record.publishing);
            // Transport interruption is not a terminal disposition of the run.
            // Keep its source receipt and allow a later fetch to retry.
            let outputs = self.transport.outputs(&record.run, runtime)?.await?;
            let terminal_state = match &outputs.response {
                ProgramExecutionResponse::GraphSuccess { .. }
                | ProgramExecutionResponse::RuntimeFailure { .. } => ExecutionHandleState::Finished,
                _ => ExecutionHandleState::Failed,
            };
            let result = (|| {
                outputs.validate().map_err(protocol)?;
                if !outputs.objects.is_empty() {
                    return Err(ExecutionServiceError::Failed(
                        "remote batch externalized results are not yet supported".into(),
                    ));
                }
                record.authority.check_issuing_context(runtime)?;
                // Envelope integrity does not establish selected value/source
                // authority. Decode before publishing any caller-visible text.
                // An accepted worker failure still owns its original console.
                let ProgramExecutionOutputs {
                    response,
                    console,
                    console_scopes,
                    ..
                } = outputs;
                let result = match response {
                    ProgramExecutionResponse::GraphSuccess { graph } => {
                        let values = record.authority.decode_in_context(runtime, &graph)?;
                        if values.len() != usize::from(record.handle.outputs.requested_outputs) {
                            return Err(ExecutionServiceError::InvalidOutputContract);
                        }
                        Ok(values)
                    }
                    ProgramExecutionResponse::RuntimeFailure { failure } => Err(record
                        .authority
                        .decode_failure_in_context(runtime, &failure)?
                        .into()),
                    ProgramExecutionResponse::Failure { message } => {
                        Err(ExecutionServiceError::Failed(message))
                    }
                    _ => {
                        return Err(ExecutionServiceError::Infrastructure(
                            "remote graph job returned an incompatible result representation"
                                .into(),
                        ))
                    }
                };
                publish_console(console.as_deref(), &console_scopes, runtime)?;
                result
            })();
            record.state.set(terminal_state);
            let outcome = result.as_ref().map(|_| ()).map_err(Clone::clone);
            *record.terminal.borrow_mut() = Some(result);
            outcome
        })
    }
}

impl RemoteJobReceipt {
    pub fn snapshot(&self) -> ExecutionHandleSnapshot {
        ExecutionHandleSnapshot {
            state: self.state.get(),
            outputs: self.handle.outputs.clone(),
            read: false,
        }
    }
    pub fn begin_await(
        &self,
        runtime: &RuntimeContext,
        value: Value,
    ) -> Result<runmat_runtime::execution::AwaitAction, ExecutionServiceError> {
        self.authority.check_issuing_context(runtime)?;
        match self.terminal.borrow().as_ref() {
            Some(result) => result
                .clone()
                .map(runmat_runtime::execution::AwaitAction::Completed),
            None => Ok(runmat_runtime::execution::AwaitAction::Pending(value)),
        }
    }
    pub fn check_context(&self, runtime: &RuntimeContext) -> Result<(), ExecutionServiceError> {
        self.authority.check_issuing_context(runtime)
    }
}

fn protocol(error: impl std::fmt::Display) -> ExecutionServiceError {
    ExecutionServiceError::Infrastructure(error.to_string())
}

fn publish_console(
    console: Option<&runmat_execution::console::ConsoleTranscript>,
    scopes: &[runmat_execution_artifact::ProgramExecutionConsoleScope],
    runtime: &RuntimeContext,
) -> Result<(), ExecutionServiceError> {
    for transcript in console
        .into_iter()
        .chain(scopes.iter().map(|scope| scope.transcript.as_ref()))
    {
        transcript.validate().map_err(protocol)?;
        for record in transcript.records() {
            if record.stream != runmat_execution::console::ConsoleStream::ClearScreen {
                runtime.record_process_console(record.stream, &record.text)?;
            }
        }
        if transcript.completion() != runmat_execution::console::ConsoleCompletion::Complete {
            return Err(ExecutionServiceError::Infrastructure(
                "remote batch console capture did not complete; output is a retained prefix".into(),
            ));
        }
    }
    Ok(())
}
