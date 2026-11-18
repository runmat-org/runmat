//! Private named consumption shares the durable receipt and adopted response.
use super::*;
use runmat_value::SharedJobHandle;

impl super::super::NativeExecutionService {
    /// A selected producer keeps its original local receipt with the accepted
    /// job. Persistent bytes cannot reconstruct this source/session authority.
    /// This does not submit a job or enable a language calling form.
    pub(crate) fn retain_script_result_receipt(
        &self,
        runtime: &RuntimeContext,
        submitted: crate::durable::SubmittedJob,
        receipt: Rc<dyn GraphResultReceipt>,
    ) -> Result<JobHandle, ExecutionServiceError> {
        receipt.check_issuing_context(runtime)?;
        super::super::job_output::require_local_bridge_workspace(runtime)?;
        if submitted.handle.outputs.requested_outputs != 0
            || submitted.handle.outputs.owned_work.is_some()
        {
            return Err(ExecutionServiceError::InvalidOutputContract);
        }
        self.retain_durable_receipt(submitted, JobResultAuthority::SelectedScript(receipt))
            .map(|record| record.handle.clone())
    }

    fn script_result_receipt(
        &self,
        handle: &SharedJobHandle,
        runtime: &RuntimeContext,
    ) -> Result<Rc<DurableJobReceipt>, ExecutionServiceError> {
        let record = self
            .state
            .lock()
            .expect("native service poisoned")
            .durable_jobs
            .get(&handle.id)
            .cloned()
            .ok_or(ExecutionServiceError::UnknownHandle)?;
        if record.handle != **handle {
            return Err(ExecutionServiceError::UnknownHandle);
        }
        record.check_workspace_context(runtime)?;
        Ok(record)
    }

    /// One admitted poll, using the existing bridge and output cursor. The
    /// caller decides how to wait and supplies a fresh load target separately.
    pub(crate) fn poll_script_workspace_in_context(
        &self,
        handle: &SharedJobHandle,
        runtime: &RuntimeContext,
    ) -> Result<Option<Rc<RootedNamedWorkspace>>, ExecutionServiceError> {
        self.script_result_receipt(handle, runtime)?;
        super::super::job_output::require_local_bridge_workspace(runtime)?;
        self.prune_expired_job_receipt(handle.id)?;
        let record = self.script_result_receipt(handle, runtime)?;
        if let Some(terminal) = record.workspace_terminal.borrow().as_ref() {
            return terminal.clone().map(Some);
        }
        let progress = record
            .output
            .try_borrow_mut()
            .map_err(|_| {
                ExecutionServiceError::Infrastructure(
                    "application output delivery is already in progress".into(),
                )
            })?
            .pump(&self.durable, handle, runtime);
        if progress.is_err() {
            return Err(record.output.borrow_mut().settle_failure(
                &self.durable,
                handle,
                runtime,
                &record.authority,
            ));
        }
        if !record
            .output
            .try_borrow()
            .is_ok_and(|output| output.complete())
        {
            return Ok(None);
        }
        let Some(response) = self.durable.try_response(handle)? else {
            return Ok(None);
        };
        record
            .accept_workspace_response(runtime, response)
            .map(Some)
    }
}

impl DurableJobReceipt {
    fn check_workspace_context(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<(), ExecutionServiceError> {
        self.authority.check_context(runtime)?;
        if !matches!(&self.authority, JobResultAuthority::SelectedScript(_)) {
            return Err(ExecutionServiceError::InvalidOutputContract);
        }
        Ok(())
    }

    pub(in crate::service) fn accept_workspace_response(
        &self,
        runtime: &RuntimeContext,
        response: ProgramExecutionResponse,
    ) -> Result<Rc<RootedNamedWorkspace>, ExecutionServiceError> {
        self.check_workspace_context(runtime)?;
        super::super::job_output::require_local_bridge_workspace(runtime)?;
        if let Some(terminal) = self.workspace_terminal.borrow().as_ref() {
            return terminal.clone();
        }
        let JobResultAuthority::SelectedScript(receipt) = &self.authority else {
            unreachable!()
        };
        // No cache or service-map borrow spans selected decoding, foreign
        // failure localization, rooting or release of a reentrant loser.
        let terminal = match response {
            ProgramExecutionResponse::GraphSuccess { graph } => Ok(Rc::new(
                receipt.decode_workspace_in_context(runtime, &graph)?,
            )),
            ProgramExecutionResponse::RuntimeFailure { failure } => {
                Err(self.authority.decode_failure(runtime, &failure)?.into())
            }
            ProgramExecutionResponse::Failure { message } => {
                Err(ExecutionServiceError::Failed(message))
            }
            _ => Err(ExecutionServiceError::InvalidOutputContract),
        };
        if matches!(
            &terminal,
            Err(ExecutionServiceError::ForeignScope | ExecutionServiceError::UnknownHandle)
        ) {
            return terminal;
        }
        // A decoder may reenter or retire its issuing generation.
        self.check_workspace_context(runtime)?;
        let mut pending = Some(terminal);
        let published = {
            let mut cache = self.workspace_terminal.borrow_mut();
            if cache.is_none() {
                *cache = pending.take();
            }
            cache.as_ref().expect("named terminal published").clone()
        };
        drop(pending);
        published
    }
}
