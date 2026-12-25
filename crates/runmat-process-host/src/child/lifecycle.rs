use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout};

use super::CapturedProcessOutput;
use crate::command::ProcessGroupPlacement;
use crate::{ProcessHostError, ProcessHostResult};

pub struct ChildStdio {
    pub stdin: ChildStdin,
    pub stdout: ChildStdout,
}

/// Complete application streams, without the private protocol transport.
pub struct ChildOutput {
    pub stdout: ChildStdout,
    pub stderr: ChildStderr,
    pub stderr_diagnostics: super::ProcessOutputCaptureWriter,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProcessExit {
    pub code: Option<i32>,
    /// Unix signal termination is distinct from an ordinary exit code.
    pub signal: Option<i32>,
    pub success: bool,
}

impl ProcessExit {
    /// Whether the system ended the process because its processor time was used up.
    pub fn reached_processor_time(&self) -> bool {
        #[cfg(unix)]
        let reached = self.signal == Some(libc::SIGXCPU);
        // ERROR_NOT_ENOUGH_QUOTA and STATUS_QUOTA_EXCEEDED.
        #[cfg(windows)]
        let reached = matches!(self.code.map(|code| code as u32), Some(1816 | 0xC000_0044));
        #[cfg(not(any(unix, windows)))]
        let reached = false;
        reached
    }
}

pub struct ChildProcess {
    child: ProcessHandle,
    process_id: Option<u32>,
    stderr: CapturedProcessOutput,
    stdio: Option<ChildStdio>,
    _containment: Option<super::process_tree::ProcessContainment>,
    process_group_placement: ProcessGroupPlacement,
    retirement: RetirementPhase,
}

/// The OS process behind a [`ChildProcess`]. On Windows a detached child is
/// created without std (see `detached_windows`), so it has no tokio `Child`.
enum ProcessHandle {
    Spawned(Box<Child>),
    #[cfg(windows)]
    Detached(super::detached_windows::DetachedProcess),
}

impl ProcessHandle {
    fn spawned(&mut self) -> Option<&mut Child> {
        match self {
            Self::Spawned(child) => Some(child),
            #[cfg(windows)]
            Self::Detached(_) => None,
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum RetirementPhase {
    Live,
    ExitObserved,
    Signaled,
    #[cfg(target_vendor = "apple")]
    GroupSignalDenied,
    Retired,
}

#[cfg(target_vendor = "apple")]
fn initial_retirement_error(phase: RetirementPhase) -> Option<std::io::Error> {
    (phase == RetirementPhase::GroupSignalDenied)
        .then(|| std::io::Error::from_raw_os_error(libc::EPERM))
}

#[cfg(not(target_vendor = "apple"))]
fn initial_retirement_error(_: RetirementPhase) -> Option<std::io::Error> {
    None
}

impl ChildProcess {
    pub(super) fn new(
        child: Child,
        process_id: Option<u32>,
        stderr: CapturedProcessOutput,
        containment: Option<super::process_tree::ProcessContainment>,
        process_group_placement: ProcessGroupPlacement,
    ) -> Self {
        Self {
            child: ProcessHandle::Spawned(Box::new(child)),
            process_id,
            stderr,
            stdio: None,
            _containment: containment,
            process_group_placement,
            retirement: RetirementPhase::Live,
        }
    }

    #[cfg(windows)]
    pub(super) fn detached(
        process: super::detached_windows::DetachedProcess,
        stderr: CapturedProcessOutput,
        process_group_placement: ProcessGroupPlacement,
    ) -> Self {
        Self {
            process_id: Some(process.id()),
            child: ProcessHandle::Detached(process),
            stderr,
            stdio: None,
            _containment: None,
            process_group_placement,
            retirement: RetirementPhase::Live,
        }
    }

    pub(super) fn install_stdio(&mut self, stdio: ChildStdio) {
        self.stdio = Some(stdio);
    }

    pub(super) fn child_stdin(&mut self) -> Option<ChildStdin> {
        self.child.spawned()?.stdin.take()
    }

    pub(super) fn child_stdout(&mut self) -> Option<ChildStdout> {
        self.child.spawned()?.stdout.take()
    }

    pub(super) fn child_stderr(&mut self) -> Option<ChildStderr> {
        self.child.spawned()?.stderr.take()
    }

    pub fn take_stdio(&mut self) -> ProcessHostResult<ChildStdio> {
        self.stdio
            .take()
            .ok_or_else(|| ProcessHostError::Protocol("child stdio has already been taken".into()))
    }

    pub(crate) fn take_complete_output(
        &mut self,
    ) -> ProcessHostResult<(Option<ChildStdin>, ChildStdout, ChildStderr)> {
        let unavailable =
            || ProcessHostError::Protocol("complete child output pipes are unavailable".into());
        if self.stdio.is_some() {
            return Err(unavailable());
        }
        let child = self.child.spawned().ok_or_else(unavailable)?;
        if child.stdout.is_none() || child.stderr.is_none() {
            return Err(unavailable());
        }
        Ok((
            child.stdin.take(),
            child.stdout.take().expect("checked stdout"),
            child.stderr.take().expect("checked stderr"),
        ))
    }

    pub fn take_application_output(&mut self) -> ProcessHostResult<ChildOutput> {
        let stderr_diagnostics = self.stderr.begin_capture()?;
        let (input, stdout, stderr) = self.take_complete_output()?;
        drop(input);
        Ok(ChildOutput {
            stdout,
            stderr,
            stderr_diagnostics,
        })
    }

    pub fn id(&self) -> Option<u32> {
        self.process_id
    }

    /// A joined Unix member is not an independent process-tree certificate.
    pub fn owns_process_tree(&self) -> bool {
        self.process_group_placement == ProcessGroupPlacement::OwnGroup
    }

    pub fn captured_stderr(&self) -> CapturedProcessOutput {
        self.stderr.clone()
    }

    pub async fn wait(&mut self) -> ProcessHostResult<ProcessExit> {
        match &mut self.child {
            ProcessHandle::Spawned(child) => Ok(process_exit(child.wait().await?)),
            #[cfg(windows)]
            ProcessHandle::Detached(process) => Ok(exit_code_exit(process.wait().await?)),
        }
    }

    /// Preserve the direct child's Unix PID until its owned group is signaled
    /// and retired. Call this instead of reaping and subsequently signaling a
    /// numeric group identifier that the OS could already have reused.
    pub async fn wait_and_retire_tree(&mut self) -> ProcessHostResult<ProcessExit> {
        #[cfg(unix)]
        if self.retirement == RetirementPhase::Live {
            super::exit_observation::wait_unreaped(self.process_id)
                .await
                .map_err(ProcessHostError::ExitObservation)?;
            self.retirement = RetirementPhase::ExitObserved;
        }
        #[cfg(not(unix))]
        let _ = self.wait().await?;
        self.terminate_tree().await?;
        self.wait().await
    }

    pub fn try_wait(&mut self) -> ProcessHostResult<Option<ProcessExit>> {
        match &mut self.child {
            ProcessHandle::Spawned(child) => Ok(child.try_wait()?.map(process_exit)),
            #[cfg(windows)]
            ProcessHandle::Detached(process) => Ok(process.try_wait()?.map(exit_code_exit)),
        }
    }

    /// Observe leader exit while retaining the OS process-group owner for
    /// subsequent authenticated tree retirement.
    pub fn try_wait_unreaped(&mut self) -> ProcessHostResult<Option<ProcessExit>> {
        #[cfg(unix)]
        if matches!(
            self.retirement,
            RetirementPhase::Live | RetirementPhase::ExitObserved
        ) {
            let exit = super::exit_observation::try_wait_unreaped(self.process_id)
                .map_err(ProcessHostError::ExitObservation)?;
            if exit.is_some() {
                self.retirement = RetirementPhase::ExitObserved;
            }
            return Ok(exit);
        }
        self.try_wait()
    }

    pub async fn terminate_tree(&mut self) -> ProcessHostResult<()> {
        if self.retirement == RetirementPhase::Retired {
            return Ok(());
        }
        #[cfg(windows)]
        if let ProcessHandle::Detached(process) = &self.child {
            // A detached child has no containment; end its tree by identity,
            // as the std path does for a child without a Job Object.
            super::process_tree::terminate_id(process.id()).await?;
            process.wait().await?;
            self.retirement = RetirementPhase::Retired;
            return Ok(());
        }
        self.begin_retirement()?;
        let initial_probe_error = initial_retirement_error(self.retirement);
        super::process_tree::await_retirement(
            self.child.spawned().expect("spawned child"),
            self.process_id,
            self._containment.as_ref(),
            self.process_group_placement,
            initial_probe_error,
        )
        .await?;
        self.retirement = RetirementPhase::Retired;
        Ok(())
    }

    /// Bounded exceptional-Drop retirement for an owned child whose async
    /// bootstrap future was cancelled. Joined children prove only member
    /// retirement; their ancestor remains responsible for its process group.
    pub(super) fn terminate_tree_blocking(&mut self) -> ProcessHostResult<()> {
        if self.retirement == RetirementPhase::Retired {
            return Ok(());
        }
        if self.child.spawned().is_none() {
            return Err(ProcessHostError::Configuration(
                "blocking retirement applies only to owned children".into(),
            ));
        }
        self.begin_retirement()?;
        let initial_probe_error = initial_retirement_error(self.retirement);
        super::process_tree::await_retirement_blocking(
            self.child.spawned().expect("spawned child"),
            self.process_id,
            self._containment.as_ref(),
            self.process_group_placement,
            initial_probe_error,
        )?;
        self.retirement = RetirementPhase::Retired;
        Ok(())
    }

    fn begin_retirement(&mut self) -> ProcessHostResult<()> {
        if matches!(
            self.retirement,
            RetirementPhase::Live | RetirementPhase::ExitObserved
        ) {
            let child = self.child.spawned().ok_or_else(|| {
                ProcessHostError::Configuration("a detached child has no owned process tree".into())
            })?;
            let start = super::process_tree::begin_termination(
                child,
                self.process_id,
                self._containment.as_ref(),
                self.process_group_placement,
                self.retirement == RetirementPhase::ExitObserved,
            )?;
            // Record the attempt before awaiting or reaping. A denied Apple
            // group signal is uncertainty, and cannot authorize another signal.
            self.retirement = match start {
                super::process_tree::TerminationStart::Signaled => RetirementPhase::Signaled,
                #[cfg(target_vendor = "apple")]
                super::process_tree::TerminationStart::GroupSignalDenied => {
                    RetirementPhase::GroupSignalDenied
                }
            };
        }
        Ok(())
    }
}

#[cfg(all(test, target_vendor = "apple"))]
mod tests {
    use super::{initial_retirement_error, RetirementPhase};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn denied_signal_retry_observes_exit_without_signaling_again() {
        let mut command = crate::HostCommand::new("/bin/sh");
        command.arguments = vec!["-c".into(), "printf ready; read finish; exit 7".into()];
        let mut child = command.spawn().await.unwrap();
        let mut stdio = child.take_stdio().unwrap();
        let mut ready = [0_u8; 5];
        stdio.stdout.read_exact(&mut ready).await.unwrap();
        assert_eq!(&ready, b"ready");
        // Inject the typed result of a denied signal while the leader is still
        // running. Until the pipe releases it, positive retirement is impossible.
        child.retirement = RetirementPhase::GroupSignalDenied;
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(20), child.terminate_tree(),)
                .await
                .is_err()
        );
        assert_eq!(
            initial_retirement_error(child.retirement)
                .unwrap()
                .raw_os_error(),
            Some(libc::EPERM)
        );
        stdio.stdin.write_all(b"finish\n").await.unwrap();
        child.terminate_tree().await.unwrap();
        let exit = child.wait().await.unwrap();
        assert_eq!(exit.code, Some(7), "a retry must not send SIGKILL");
        assert_eq!(exit.signal, None);
    }
}

fn process_exit(status: std::process::ExitStatus) -> ProcessExit {
    #[cfg(unix)]
    let signal = {
        use std::os::unix::process::ExitStatusExt as _;
        status.signal()
    };
    #[cfg(not(unix))]
    let signal = None;
    ProcessExit {
        code: status.code(),
        signal,
        success: status.success(),
    }
}

#[cfg(windows)]
fn exit_code_exit(code: u32) -> ProcessExit {
    ProcessExit {
        code: Some(code as i32),
        signal: None,
        success: code == 0,
    }
}
