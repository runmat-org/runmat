//! Ordinary CLI native graphics owner. No session-local value crosses lanes.

use anyhow::{Context, Result};
use runmat_config::runtime::RunMatRuntimeConfig;
use runmat_core::SessionGraphicsHost;
use runmat_plot::gui::host_loop::{NativeGraphicsHost, WindowOpenPort};
use std::num::NonZeroUsize;
use std::sync::mpsc;

use crate::cli::{Cli, Commands};

pub(super) fn applies(cli: &Cli) -> bool {
    let local = match &cli.command {
        None => cli.execution.cluster.is_none(),
        Some(Commands::Run { execution, .. }) => execution.cluster.is_none(),
        Some(Commands::Repl { .. }) => true,
        _ => false,
    };
    local && cli.emit_bytecode.is_none()
}

struct LaneExit(WindowOpenPort);
impl Drop for LaneExit {
    fn drop(&mut self) {
        self.0.shutdown();
    }
}

/// Per-launch sender carrying window configuration and reply ports only.
pub struct NativeGraphicsRequestPort(mpsc::SyncSender<HostRequest>);

/// Receive on the process's OS main thread before joining its command lane.
/// Launches without graphics wait only for sender retirement, creating no loop.
pub struct NativeGraphicsMainThread {
    receiver: mpsc::Receiver<HostRequest>,
    _thread_bound: std::marker::PhantomData<std::rc::Rc<()>>,
}

struct HostRequest {
    maximum_pending_opens: NonZeroUsize,
    maximum_windows: NonZeroUsize,
    ready: mpsc::SyncSender<Result<WindowOpenPort, String>>,
    stopped: tokio::sync::oneshot::Sender<()>,
    finished: mpsc::SyncSender<Result<(), String>>,
}

pub fn main_thread_channel() -> (NativeGraphicsRequestPort, NativeGraphicsMainThread) {
    let (sender, receiver) = mpsc::sync_channel(1);
    (
        NativeGraphicsRequestPort(sender),
        NativeGraphicsMainThread {
            receiver,
            _thread_bound: std::marker::PhantomData,
        },
    )
}

impl NativeGraphicsMainThread {
    pub fn serve(self) {
        let Ok(request) = self.receiver.recv() else {
            return;
        };
        runmat_plot::register_main_thread();
        let host =
            match NativeGraphicsHost::new(request.maximum_pending_opens, request.maximum_windows) {
                Ok(host) => host,
                Err(error) => {
                    let _ = request.ready.send(Err(error.to_string()));
                    return;
                }
            };
        if request.ready.send(Ok(host.open_port())).is_err() {
            return;
        }
        let result = host.run().map_err(|error| error.to_string());
        let _ = request.stopped.send(());
        let _ = request.finished.send(result);
    }
}

/// A native host that started on the OS main thread and now waits for its
/// session lane. Dropping it without [`run`] shuts the host down.
pub(super) struct StartedHost {
    exit: LaneExit,
    stopped: tokio::sync::oneshot::Receiver<()>,
    completion: mpsc::Receiver<Result<(), String>>,
}

/// Asks the OS-main owner to create the native host. The outer error means the
/// owner itself failed; the inner error is the host-creation reason (for
/// example, no window system connection), which the caller's plotting policy
/// either reports or answers with the headless route.
pub(super) fn start(
    config: &RunMatRuntimeConfig,
    owner: &NativeGraphicsRequestPort,
) -> Result<std::result::Result<StartedHost, String>> {
    let gui = config.plotting.gui.clone().unwrap_or_default();
    let (ready, receiver) = mpsc::sync_channel(1);
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let (finished, completion) = mpsc::sync_channel(1);
    owner
        .0
        .send(HostRequest {
            maximum_pending_opens: gui.maximum_pending_opens,
            maximum_windows: gui.maximum_windows,
            ready,
            stopped: stop,
            finished,
        })
        .map_err(|_| anyhow::anyhow!("OS-main graphics owner is unavailable"))?;
    let started = receiver
        .recv()
        .context("OS-main graphics owner stopped during startup")?;
    Ok(started.map(|opener| StartedHost {
        exit: LaneExit(opener),
        stopped,
        completion,
    }))
}

/// Error for a host that could not be created where policy requires one.
pub(super) fn host_creation_error(reason: String) -> anyhow::Error {
    anyhow::Error::msg(reason)
        .context("failed to create native graphics host on the OS main thread")
}

pub(super) fn run(cli: Cli, config: RunMatRuntimeConfig, host: StartedHost) -> Result<()> {
    let gui = config.plotting.gui.clone().unwrap_or_default();
    let StartedHost {
        exit,
        stopped,
        completion,
    } = host;
    let opener = exit.0.clone();
    // `exit` covers thread-spawn failure and unwinding, as well as normal completion.
    let graphics = SessionGraphicsHost::Native { opener, gui };
    let execute = move || {
        let _exit = exit;
        let reactor = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .thread_stack_size(super::EXECUTION_STACK_BYTES)
            .build()
            .context("failed to create native session reactor")?;
        // Construction, all polls, cancellation/drop, and GC stay on this lane.
        reactor.block_on(async move {
            super::bootstrap::initialize_execution_lane(&config, false, true)?;
            let _meshing_execution_provider =
                runmat_runtime::meshing::replace_meshing_execution_provider(Some(
                    crate::commands::mesh::meshing_execution_provider(),
                ))
                .map_err(|error| anyhow::anyhow!("failed to install native meshing execution: {error}"))?;
            tokio::select! {
                result = super::dispatch::dispatch_with_graphics(&cli, &config, &graphics) => result,
                _ = stopped => anyhow::bail!("native graphics host stopped before session completion"),
            }
        })
    };
    let execution = std::thread::Builder::new()
        .name("runmat-session".into())
        .stack_size(super::EXECUTION_STACK_BYTES)
        .spawn(execute)
        .context("failed to start native session lane")?;
    let execution_result = execution
        .join()
        .map_err(|_| anyhow::anyhow!("native session lane panicked"))?;
    completion
        .recv()
        .context("OS-main graphics owner stopped without completion")?
        .map_err(anyhow::Error::msg)
        .context("native graphics host failed")?;
    execution_result
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn retiring_an_unused_launch_never_constructs_an_event_loop() {
        let (port, owner) = main_thread_channel();
        drop(port);
        // Runs on the test worker, where constructing a Winit loop would panic.
        owner.serve();
    }

    #[test]
    fn missing_main_thread_owner_refuses_without_a_legacy_fallback() {
        let (port, owner) = main_thread_channel();
        drop(owner);
        let error = start(&RunMatRuntimeConfig::default(), &port)
            .err()
            .expect("a retired owner must refuse the launch");
        assert!(error
            .to_string()
            .contains("OS-main graphics owner is unavailable"));
    }

    #[test]
    fn only_local_interpreter_frontdoors_request_native_windows() {
        for args in [
            vec!["runmat"],
            vec!["runmat", "main.m"],
            vec!["runmat", "run", "main.m"],
            vec!["runmat", "repl"],
            vec!["runmat", "--batch", "plot(1:10)"],
        ] {
            assert!(applies(&Cli::try_parse_from(args).unwrap()));
        }
        for args in [
            vec!["runmat", "info"],
            vec!["runmat", "--emit-bytecode", "out.rmb", "main.m"],
            vec!["runmat", "run", "main.m", "--cluster", "selected"],
        ] {
            assert!(!applies(&Cli::try_parse_from(args).unwrap()));
        }
    }
}
