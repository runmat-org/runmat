use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};
use runmat_config::runtime::RunMatRuntimeConfig;
use runmat_core::build_tool::{BuildToolAction, BuildToolOutcome};
use runmat_core::InvocationControl;
use runmat_execution::{CancellationReason, CancellationSource};

use crate::cli::Cli;
use crate::commands::{package::install_project_for_source, session::create_session};

pub(crate) async fn execute(
    path: Option<&Path>,
    matlab_project_file: Option<&Path>,
    action: BuildToolAction,
    verbosity: runmat_types::verbosity::Verbosity,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
) -> Result<()> {
    let mut session = create_session(
        config.jit.enabled,
        config.runtime.verbose,
        config,
        "failed to create BuildFile session",
    )?;
    let cancel = CancellationSource::new();
    let control = InvocationControl::default().with_cancellation(cancel.token());
    let signal = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            cancel.cancel(CancellationReason::User);
        }
    });
    tokio::task::yield_now().await;

    // Build progress lines (`** Starting`, the summary) are console output
    // recorded outside any statement capture; print them as the run goes.
    let _console = BuildConsole::install();
    let driver = session.local_task_driver();
    let result = driver
        .drive_until(async {
            let selected = session.select_build_file_source(path, &control).await?;
            let inspection = match matlab_project_file {
                Some(marker) => Some(
                    session
                        .inspect_captured_build_tool_project(&selected, marker, &control)
                        .await?,
                ),
                None => None,
            };
            let _project = install_project_for_source(&mut session, selected.path(), cli).await?;
            if let BuildToolOutcome::Listed(tasks) = session
                .execute_captured_build_tool_with_verbosity(
                    selected, action, inspection, verbosity, &control,
                )
                .await?
            {
                // `buildtool -tasks` pads names to one width before " - ".
                let width = tasks
                    .iter()
                    .map(|task| task.name.chars().count())
                    .max()
                    .unwrap_or(0);
                let mut stdout = std::io::stdout().lock();
                for task in tasks {
                    if task.description.is_empty() {
                        writeln!(stdout, "{}", task.name)?;
                    } else {
                        writeln!(stdout, "{:<width$} - {}", task.name, task.description)?;
                    }
                }
                stdout.flush()?;
            }
            Ok::<(), anyhow::Error>(())
        })
        .await;
    signal.abort();
    let cleanup = session.shutdown_foreign_runtime().await;
    session.shutdown_local_tasks();
    result.context("local callback driver stopped during BuildFile execution")??;
    cleanup.context("failed to finish BuildFile runtime lifecycle")
}

/// Prints console output that no statement capture took while the command
/// runs, and removes the forwarder when dropped.
struct BuildConsole;

impl BuildConsole {
    fn install() -> Self {
        use runmat_runtime::console::{install_forwarder, ConsoleStream};
        install_forwarder(Some(std::sync::Arc::new(|entry| {
            let bytes = entry.text.as_bytes();
            let _ = match entry.stream {
                ConsoleStream::Stdout => {
                    let mut stdout = std::io::stdout().lock();
                    stdout.write_all(bytes).and_then(|_| stdout.flush())
                }
                ConsoleStream::Stderr => std::io::stderr().lock().write_all(bytes),
                ConsoleStream::ClearScreen => Ok(()),
            };
        })));
        BuildConsole
    }
}

impl Drop for BuildConsole {
    fn drop(&mut self) {
        runmat_runtime::console::install_forwarder(None);
    }
}
