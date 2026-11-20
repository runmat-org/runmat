use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};
use runmat_config::runtime::RunMatRuntimeConfig;
use runmat_core::InvocationControl;
use runmat_execution::{CancellationReason, CancellationSource};

use crate::cli::Cli;
use crate::commands::{package::install_project_for_source, session::create_session};

pub(crate) async fn execute(
    path: Option<&Path>,
    list: bool,
    task_names: &[String],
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
            let _project = install_project_for_source(&mut session, selected.path(), cli).await?;
            let file = session
                .compile_selected_build_file_source(selected, &control)
                .await?;
            let plan = session.author_selected_build_file(&file, &control).await?;
            if list {
                let mut stdout = std::io::stdout().lock();
                for task in plan.tasks() {
                    if task.description().is_empty() {
                        writeln!(stdout, "{}", task.name())?;
                    } else {
                        writeln!(stdout, "{} - {}", task.name(), task.description())?;
                    }
                }
                stdout.flush()?;
            } else {
                let requested = task_names.iter().map(String::as_str).collect::<Vec<_>>();
                session
                    .run_selected_build_plan(&file, &plan, &requested, &control)
                    .await?;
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
