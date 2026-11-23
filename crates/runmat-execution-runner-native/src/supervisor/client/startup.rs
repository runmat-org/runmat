//! Original bounded startup diagnostics, before the existing authority serves readiness.
use super::*;
use runmat_process_host::environment::EnvironmentPolicy;
use runmat_process_host::{
    ChildLifetime, HiddenMode, HostCommand, ProcessOutputCompletion, StdioPolicy,
};

impl LocalSupervisorClient {
    pub(super) async fn start_original_supervisor(&self) -> NativeExecutionResult<()> {
        let profile = crate::supervisor::bootstrap::publish_profile(&self.config)?;
        let mut command = HostCommand::new(&self.config.execution.executable);
        command.arguments = vec![HiddenMode::LocalSupervisor.marker().into()];
        command.environment_policy = EnvironmentPolicy::Inherit;
        command.environment.insert(
            crate::supervisor::bootstrap::PROFILE_ENV.into(),
            profile
                .to_str()
                .expect("validated bootstrap environment path")
                .into(),
        );
        command.lifetime = ChildLifetime::Detached;
        command.stdio = StdioPolicy::StartupDiagnostics;
        command.max_stderr_bytes = self.config.execution.max_stderr_bytes;
        let mut child = command.spawn().await?;
        let stderr = child.captured_stderr();
        let mut exit = None;
        // Readiness is event-driven. The supervisor binds its endpoint and only
        // then releases this startup stream (`release_startup_diagnostics`), and
        // an exiting child closes it too. Its end of stream is therefore the
        // readiness or failure event; a cold start that has to reconcile a large
        // job store simply takes longer, with no fixed time budget to exceed.
        stderr.wait_closed().await;
        let result = match self.ping().await {
            Ok(()) if stderr.completion() == ProcessOutputCompletion::EndOfStream => Ok(()),
            Ok(()) => Err(NativeExecutionError::Protocol(
                "original supervisor startup diagnostic stream did not close cleanly".into(),
            )),
            Err(error) if endpoint_absent(&error) => {
                exit = child.try_wait()?;
                Err(NativeExecutionError::Protocol(
                    "original supervisor exited before authenticated readiness".into(),
                ))
            }
            Err(error) => Err(error),
        };
        if result.is_err() && exit.is_none() {
            if let Ok(observed) = child.try_wait() {
                exit = observed;
            }
        }
        // Detached lifetime is unchanged. A failed start does not prove child/descendant
        // quiescence, and cannot authorize replacing an existing endpoint.
        result.map_err(|cause| NativeExecutionError::SupervisorStartup {
            cause: Box::new(cause),
            exit,
            stderr: Box::new(stderr.snapshot()),
        })
    }
}
