//! Private named consumption shares the durable receipt and adopted response.
use super::*;
use runmat_value::SharedJobHandle;

impl super::super::NativeExecutionService {
    /// Host-only route. The configured bridge retains the exact selected
    /// supervisor profile; neither incoming graph fields nor ambient defaults
    /// can enable it. The original receipt remains on this caller thread.
    pub(crate) fn submit_script_capture_in_context<'a>(
        &'a self,
        capture: Box<dyn runmat_runtime::execution::SelectedScriptSubmission>,
        options: runmat_runtime::execution::DurableJobOptions,
        paths: Vec<std::path::PathBuf>,
        runtime: &'a RuntimeContext,
    ) -> Result<
        runmat_runtime::execution::AdmittedExecutionSupervisor<
            'a,
            JobHandle,
            ExecutionServiceError,
        >,
        ExecutionServiceError,
    > {
        if !self.selected_script_jobs {
            return Err(ExecutionServiceError::Infrastructure(
                "no explicit selected Script supervisor profile".into(),
            ));
        }
        runmat_vm::check_dynamic_workspace_source_policy(runtime, "batch")?;
        super::super::job_output::require_local_bridge_workspace(runtime)?;
        capture
            .check_issuing_context(runtime)
            .map_err(ExecutionServiceError::from)?;
        let original = runtime.cancellation();
        runmat_runtime::execution::admit_execution_supervisor_with(runtime, move || async move {
            runmat_vm::check_dynamic_workspace_source_policy(runtime, "batch")?;
            let (mut request, receipt) = runmat_vm::materialize_selected_script_submission(
                capture,
                runtime,
                runmat_execution_artifact::ProgramTarget::portable(format!(
                    "{}-{}-interpreter-bytecode-v2",
                    std::env::consts::ARCH,
                    std::env::consts::OS
                )),
            )
            .map_err(ExecutionServiceError::from)?;
            receipt.check_issuing_context(runtime)?;
            request
                .validate_v15_script_target()
                .map_err(|error| ExecutionServiceError::Failed(error.to_string()))?;
            if request.requested_outputs != 0
                || request.recipe.outputs.requested_outputs != 0
                || request.recipe.outputs.owned_work.is_some()
            {
                return Err(ExecutionServiceError::InvalidOutputContract);
            }
            if let Some(project) = self.selected_script_project.as_ref() {
                request =
                    runmat_core::cluster_settings::prepare_graph_for_cluster(request, project)
                        .map_err(ExecutionServiceError::Failed)?;
            }
            let attachments = if paths.is_empty() {
                None
            } else {
                let files =
                    runmat_runtime::execution::CapturedExplicitGraphAttachments::capture_script_job(
                        runtime, original, paths,
                    )
                    .await?;
                Some(crate::durable::PendingGraphAttachments::from_capture(
                    files,
                )?)
            };
            receipt.check_issuing_context(runtime)?;
            super::super::job_output::require_local_bridge_workspace(runtime)?;
            runmat_vm::check_dynamic_workspace_source_policy(runtime, "batch")?;
            if let Some(threads) = options.num_threads {
                // A Script request always carries its captured controls.
                let controls = request.invocation_controls.as_mut().ok_or_else(|| {
                    ExecutionServiceError::Failed("Script job lacks captured controls".into())
                })?;
                controls.num_threads = Some(threads);
            }
            if !options.task_hooks.is_empty() {
                let controls = request.invocation_controls.as_mut().ok_or_else(|| {
                    ExecutionServiceError::Failed("Script job lacks captured controls".into())
                })?;
                controls.task_hooks = options.task_hooks.clone();
            }
            let outputs = request.recipe.outputs.clone();
            let store = options.job_storage_location.clone();
            let submitted = self.store_bridge(store.as_deref())?.submit_script_graph(
                request,
                options,
                attachments,
            )?;
            self.record_store_job(submitted.handle.id, store.as_deref());
            if submitted.handle.outputs != outputs {
                return Err(ExecutionServiceError::InvalidOutputContract);
            }
            self.retain_accepted_script_result(runtime, submitted, receipt)
        })
    }

    /// The operation must have admitted its unbounded local control store
    /// before the external exchange. Once accepted, preserve its original
    /// receipt even if the caller fence/cancellation changed during transport.
    pub(in crate::service) fn retain_accepted_script_result(
        &self,
        runtime: &RuntimeContext,
        submitted: crate::durable::SubmittedJob,
        receipt: Rc<dyn GraphResultReceipt>,
    ) -> Result<JobHandle, ExecutionServiceError> {
        if submitted.handle.outputs.requested_outputs != 0
            || submitted.handle.outputs.owned_work.is_some()
        {
            return Err(ExecutionServiceError::InvalidOutputContract);
        }
        let record =
            self.retain_durable_receipt(submitted, JobResultAuthority::SelectedScript(receipt))?;
        record.authority.check_context(runtime)?;
        super::super::job_output::require_local_bridge_workspace(runtime)?;
        Ok(record.handle.clone())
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
            .pump(&self.job_bridge(handle.id)?, handle, runtime);
        if progress.is_err() {
            return Err(record.output.borrow_mut().settle_failure(
                &self.job_bridge(handle.id)?,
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
        let Some(response) = self.job_bridge(handle.id)?.try_response(handle)? else {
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
