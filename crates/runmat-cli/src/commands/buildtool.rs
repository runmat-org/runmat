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
    list: bool,
    task_names: Vec<String>,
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
            let action = if list {
                BuildToolAction::List
            } else {
                BuildToolAction::Run(task_names)
            };
            if let BuildToolOutcome::Listed(tasks) = session
                .execute_captured_build_tool_with_project_inspection(
                    selected, action, inspection, &control,
                )
                .await?
            {
                let mut stdout = std::io::stdout().lock();
                for task in tasks {
                    if task.description.is_empty() {
                        writeln!(stdout, "{}", task.name)?;
                    } else {
                        writeln!(stdout, "{} - {}", task.name, task.description)?;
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
