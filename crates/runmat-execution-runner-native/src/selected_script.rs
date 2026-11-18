//! Explicit native host composition. Ordinary CLI/GUI session installation and
//! generic callable/remote submission do not select this controller.
use crate::{supervisor::LocalSupervisorConfig, NativeExecutionService};
use runmat_core::RunMatSession;
use runmat_execution::JobHandle;
use runmat_runtime::context::RuntimeContext;
use runmat_runtime::execution::{ExecutionServiceError, RuntimeExecutionServices};
use runmat_value::{SharedJobHandle, Value};
use std::rc::Rc;

#[derive(Debug, thiserror::Error)]
pub enum SelectedScriptHostError {
    #[error(transparent)]
    Native(#[from] crate::NativeExecutionError),
    #[error(transparent)]
    Runtime(#[from] runmat_runtime::RuntimeError),
    #[error(transparent)]
    Execution(#[from] ExecutionServiceError),
}

/// An opted-in native session owns one original caller and selected supervisor
/// profile. This Rust host API is a prerequisite for language batch/load forms;
/// it does not expose those forms or advertise remote Script support.
pub struct SelectedNativeScriptController {
    session: RunMatSession,
    execution: Rc<NativeExecutionService>,
    project: Option<runmat_config::runtime::ClusterRuntimePolicy>,
}

impl SelectedNativeScriptController {
    /// Select a real process-isolated V15 profile. Project policy, when supplied,
    /// must be the selected project's frozen policy, never merged user settings.
    /// The existing authenticated supervisor bootstrap owns launch and teardown.
    pub fn new(
        mut session: RunMatSession,
        profile: LocalSupervisorConfig,
        project: Option<runmat_config::runtime::ClusterRuntimePolicy>,
    ) -> Result<Self, SelectedScriptHostError> {
        // Refuse managed/cancelled callers before constructing native owners.
        session.selected_script_host_context()?;
        let execution = Rc::new(NativeExecutionService::new_with_selected_script_profile(
            profile.execution.clone(),
            profile,
        )?);
        session.install_execution_services(execution.clone());
        Ok(Self {
            session,
            execution,
            project,
        })
    }

    pub fn session(&self) -> &RunMatSession {
        &self.session
    }

    /// Normal session execution remains available. Replacing its execution
    /// service revokes this controller's subsequent operations.
    pub fn session_mut(&mut self) -> &mut RunMatSession {
        &mut self.session
    }

    fn context(&self) -> Result<RuntimeContext, SelectedScriptHostError> {
        let runtime = self.session.selected_script_host_context()?;
        let expected: Rc<dyn RuntimeExecutionServices> = self.execution.clone();
        if !Rc::ptr_eq(runtime.execution(), &expected) {
            return Err(ExecutionServiceError::ForeignScope.into());
        }
        Ok(runtime)
    }

    /// Freeze a selected file and submit its immutable caller snapshot through
    /// the existing durable owner. No live workspace enters the worker process.
    pub async fn submit(&mut self, script: &Value) -> Result<JobHandle, SelectedScriptHostError> {
        self.context()?;
        let capture = self
            .session
            .capture_script_for_selected_host(script)
            .await?;
        let runtime = self.context()?;
        let options = self.execution.local_job_options()?;
        Ok(self
            .execution
            .submit_script_capture_in_context(capture, options, self.project.as_ref(), &runtime)?
            .await?)
    }

    /// Wait through the existing original output cursor, then apply named data
    /// to the original caller's current base workspace. Positional fetch stays
    /// refused by the job receipt. A failure never applies a partial result.
    pub async fn load(&mut self, job: &SharedJobHandle) -> Result<(), SelectedScriptHostError> {
        let runtime = self.context()?;
        loop {
            if let Some(values) = self
                .execution
                .poll_script_workspace_in_context(job, &runtime)?
            {
                self.context()?;
                self.session.load_selected_script_workspace(&values)?;
                return Ok(());
            }
            let value = Value::Job(job.clone());
            let pending = self
                .execution
                .wait_pending(&value, &runtime)?
                .ok_or(ExecutionServiceError::UnknownHandle)?;
            pending.await?;
        }
    }
}
