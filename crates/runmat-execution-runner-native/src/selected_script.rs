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
    Native(Box<crate::NativeExecutionError>),
    #[error(transparent)]
    Runtime(Box<runmat_runtime::RuntimeError>),
    #[error(transparent)]
    Execution(#[from] ExecutionServiceError),
}

impl From<crate::NativeExecutionError> for SelectedScriptHostError {
    fn from(error: crate::NativeExecutionError) -> Self {
        Self::Native(Box::new(error))
    }
}

impl From<runmat_runtime::RuntimeError> for SelectedScriptHostError {
    fn from(error: runmat_runtime::RuntimeError) -> Self {
        Self::Runtime(Box::new(error))
    }
}

/// An opted-in native session owns one original caller and selected supervisor
/// profile. Its installed service also admits the supported language batch/load
/// forms. Ordinary hosts and remote Script routes remain unselected.
pub struct SelectedNativeScriptController {
    session: RunMatSession,
    execution: Rc<NativeExecutionService>,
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
            project,
        )?);
        session.install_execution_services(execution.clone());
        Ok(Self { session, execution })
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
        let admitted =
            self.execution
                .submit_script_in_context(Box::new(capture), options, &runtime)?;
        Ok(admitted.await?)
    }

    /// Wait through the existing original output cursor, then apply named data
    /// to the original caller's current base workspace. Positional fetch stays
    /// refused by the job receipt. A failure never applies a partial result.
    pub async fn load(&mut self, job: &SharedJobHandle) -> Result<(), SelectedScriptHostError> {
        let runtime = self.context()?;
        loop {
            if let Some(values) = self.execution.poll_named_job_in_context(job, &runtime)? {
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
