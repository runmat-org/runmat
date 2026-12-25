//! Original bounded startup diagnostics, before the existing authority serves readiness.
use super::*;
use runmat_process_host::{
    ChildLifetime, ChildProcess, HiddenMode, HostCommand, ProcessExit, ProcessOutputCompletion,
    StdioPolicy,
};

/// How long a failed start waits for the exit code after the startup output has closed.
/// A process closes its output a moment before the system reports its exit.
const EXIT_WAIT: Duration = Duration::from_secs(1);

impl LocalSupervisorClient {
    pub(super) async fn start_original_supervisor(&self) -> NativeExecutionResult<()> {
        let profile = crate::supervisor::bootstrap::publish_profile(&self.config)?;
        let mut command = HostCommand::new(&self.config.execution.executable);
        command.arguments = vec![HiddenMode::LocalSupervisor.marker().into()];
        command.environment_policy = crate::child_environment::policy(&[]);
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
            Err(error) if endpoint_absent(&error) => Err(NativeExecutionError::Protocol(
                "original supervisor closed its startup output before authenticated readiness"
                    .into(),
            )),
            Err(error) => Err(error),
        };
        let Err(cause) = result else { return Ok(()) };
        // Detached lifetime is unchanged. A failed start does not prove child/descendant
        // quiescence, and cannot authorize replacing an existing endpoint.
        Err(NativeExecutionError::SupervisorStartup {
            cause: Box::new(cause),
            exit: exit_within(&mut child, EXIT_WAIT).await,
            stderr: Box::new(stderr.snapshot()),
        })
    }
}

async fn exit_within(child: &mut ChildProcess, limit: Duration) -> Option<ProcessExit> {
    let deadline = tokio::time::Instant::now() + limit;
    loop {
        if let Ok(Some(exit)) = child.try_wait() {
            return Some(exit);
        }
        if tokio::time::Instant::now() >= deadline {
            return None;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}
