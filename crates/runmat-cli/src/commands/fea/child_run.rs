//! Waits for a child `runmat run` and passes this program's cancellation on to it.
use std::io::{self, Read};
use std::process::{Child, Command, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const POLL: Duration = Duration::from_millis(50);
/// How long an interrupted run may take to end its workers before it is killed.
const GRACE: Duration = Duration::from_secs(15);

/// [`Command::output`] that stops the child when the calling run is cancelled.
pub(super) fn output(mut command: Command) -> io::Result<Output> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let stdout = collect(child.stdout.take());
    let stderr = collect(child.stderr.take());
    let mut interrupted: Option<Instant> = None;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        match interrupted {
            None if runmat_runtime::interrupt::is_cancelled() => {
                interrupt(&mut child)?;
                interrupted = Some(Instant::now());
            }
            Some(since) if since.elapsed() >= GRACE => child.kill()?,
            _ => {}
        }
        thread::sleep(POLL);
    };
    let read = |reader: thread::JoinHandle<io::Result<Vec<u8>>>| {
        reader
            .join()
            .unwrap_or_else(|_| Err(io::Error::other("the reader of the run's output failed")))
    };
    Ok(Output {
        status,
        stdout: read(stdout)?,
        stderr: read(stderr)?,
    })
}

fn collect(pipe: Option<impl Read + Send + 'static>) -> thread::JoinHandle<io::Result<Vec<u8>>> {
    thread::spawn(move || {
        let mut bytes = Vec::new();
        if let Some(mut pipe) = pipe {
            pipe.read_to_end(&mut bytes)?;
        }
        Ok(bytes)
    })
}

/// Asks the child to stop the way Ctrl-C does, so it ends its own workers.
#[cfg(unix)]
fn interrupt(child: &mut Child) -> io::Result<()> {
    let id = libc::pid_t::try_from(child.id()).map_err(io::Error::other)?;
    // SAFETY: `child` has not been waited for successfully, so `id` still names this child.
    if unsafe { libc::kill(id, libc::SIGINT) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(not(unix))]
fn interrupt(child: &mut Child) -> io::Result<()> {
    child.kill()
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn a_cancelled_caller_interrupts_the_child_and_keeps_its_output() {
        let source = runmat_execution::cancellation::CancellationSource::new();
        let _guard = runmat_runtime::interrupt::replace_interrupt(Some(source.token()));
        let stop = thread::spawn(move || {
            thread::sleep(Duration::from_millis(500));
            source.cancel(runmat_execution::CancellationReason::User);
        });
        let mut command = Command::new("sh");
        command.args([
            "-c",
            "trap 'echo stopped; exit 7' INT; echo started; for i in $(seq 600); do sleep 0.1; done",
        ]);
        let started = Instant::now();
        let output = output(command).unwrap();
        stop.join().unwrap();
        assert!(started.elapsed() < Duration::from_secs(10));
        assert_eq!(output.status.code(), Some(7));
        assert_eq!(output.stdout, b"started\nstopped\n");
    }
}
