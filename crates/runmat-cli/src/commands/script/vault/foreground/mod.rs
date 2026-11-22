//! Native foreground approval for explicitly named user-script vault entries.

use anyhow::{bail, Context, Result};
use runmat_config::runtime::{LogLevel, RunMatRuntimeConfig};
use runmat_core::{
    abi::{ExecutionRequest, HostExecutionPolicy, SourceInput},
    RunMatSession,
};
use runmat_execution::CancellationToken;
use runmat_runtime::{
    console::CapturedConsoleEntries,
    context::{
        IsolatedMemoryPreferenceService, RuntimeScriptSecretVault, RuntimeServiceFuture,
        ScriptSecretName, ScriptVaultError, ScriptVaultQuery, ScriptVaultReply,
    },
};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::rc::Rc;

use super::super::{boxed_command, resolve_script_input, ScriptInvocation};
use crate::cli::{Cli, ExecutionTargetArgs};

mod macos;

struct AllowedVault {
    names: BTreeSet<String>,
    provider: Rc<dyn RuntimeScriptSecretVault>,
}

type VaultOpener = Box<
    dyn FnOnce(
        CancellationToken,
    )
        -> RuntimeServiceFuture<Result<Rc<dyn RuntimeScriptSecretVault>, ScriptVaultError>>,
>;

#[derive(Clone, Copy)]
struct HostRoute {
    direct_terminal: bool,
    diagnostic_environment: bool,
}

struct InterruptTask(tokio::task::JoinHandle<()>);

impl InterruptTask {
    fn for_current_generation(engine: &RunMatSession) -> Self {
        let interrupt = engine.interrupt_handle();
        Self(tokio::spawn(async move {
            if tokio::signal::ctrl_c().await.is_ok() {
                interrupt.cancel(runmat_execution::CancellationReason::User);
            }
        }))
    }
}

impl Drop for InterruptTask {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl RuntimeScriptSecretVault for AllowedVault {
    fn query(
        &self,
        name: ScriptSecretName,
        query: ScriptVaultQuery,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<ScriptVaultReply, ScriptVaultError>> {
        if cancellation.is_cancelled() || !self.names.contains(name.as_str()) {
            return Box::pin(async { Err(ScriptVaultError::Denied) });
        }
        self.provider.query(name, query, cancellation)
    }
}

pub(in crate::commands::script) async fn execute(
    invocation: ScriptInvocation,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
) -> Result<()> {
    let host = HostRoute {
        direct_terminal: [
            atty::Stream::Stdin,
            atty::Stream::Stdout,
            atty::Stream::Stderr,
        ]
        .into_iter()
        .all(atty::is),
        diagnostic_environment: diagnostic_environment_requested(),
    };
    let streams = execute_with_provider(invocation, cli, config, host, native_vault_opener).await?;
    super::super::emit_execution_streams(&streams);
    Ok(())
}

fn native_vault_opener(keychain: Option<PathBuf>) -> Result<VaultOpener> {
    let path = keychain.context("Select the dedicated script vault with --keychain PATH")?;
    let selection = macos::SelectedVaultFile::parse(path).map_err(|_| {
        anyhow::anyhow!(
            "Select the absolute path of a dedicated runmat-script-vault-UUID.keychain-db"
        )
    })?;
    // Parsing the selector does not open or inspect the keychain.
    Ok(Box::new(move |cancellation| -> RuntimeServiceFuture<_> {
        Box::pin(selection.open(cancellation))
    }))
}

pub(in crate::commands::script) async fn provision_macos_entry(
    path: std::path::PathBuf,
    name: String,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
) -> Result<()> {
    if !atty::is(atty::Stream::Stdout) || !atty::is(atty::Stream::Stderr) {
        bail!("Script vault import requires terminal stdout and stderr");
    }
    if cli.artifacts_dir.is_some()
        || cli.artifacts_manifest.is_some()
        || cli.emit_bytecode.is_some()
    {
        bail!("Script vault import cannot export artifacts or bytecode");
    }
    require_private_console(cli, config, diagnostic_environment_requested())?;
    let name = ScriptSecretName::parse(&name)
        .map_err(|_| anyhow::anyhow!("Provide a valid exact script vault name"))?;
    macos::provision_from_pipe(path, name).await?;
    println!("Added the script vault entry.");
    Ok(())
}

async fn execute_with_provider(
    invocation: ScriptInvocation,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
    host: HostRoute,
    select_provider: impl FnOnce(Option<PathBuf>) -> Result<VaultOpener>,
) -> Result<CapturedConsoleEntries> {
    validate_route(&invocation, cli, config, host)?;
    let names = allowed_names(&invocation.secret_names)?;
    let open_provider = select_provider(invocation.vault_keychain)?;
    let script = runmat_filesystem::canonicalize_async(&resolve_script_input(invocation.script)?)
        .await
        .context("Failed to identify the local script file")?;
    if runmat_config::project::discover_project_manifest_from(&script).is_some() {
        // Package selection can open private caches or install remote-job
        // policy. Neither belongs to this standalone vault host.
        bail!("The local script vault currently requires a standalone .m file outside a project");
    }

    // Use a fresh interpreter-only owner. The ordinary CLI startup attaches
    // native worker/remote transport, browser/graphics, and telemetry ports.
    // None of those ports, user settings, or an ambient environment snapshot
    // are installed for this request.
    let mut engine = RunMatSession::with_frozen_environment(false, false, Vec::new())
        .context("Failed to create the local script vault session")?;
    engine.install_application_settings(Rc::new(IsolatedMemoryPreferenceService::new()))?;
    engine.set_telemetry_consent(false);
    let request = ExecutionRequest::for_source(
        SourceInput::Path(script.to_string_lossy().into_owned()),
        crate::diagnostics::parser_compat(config.language.compat),
        HostExecutionPolicy {
            top_level_await: false,
            dynamic_eval: false,
        },
        engine.workspace_handle(),
    );
    let driver = engine.local_task_driver();
    let response = boxed_command(|| {
        driver.drive_until(async {
            let challenge = {
                let _interrupt = InterruptTask::for_current_generation(&engine);
                tokio::task::yield_now().await;
                engine
                    .preflight_foreground_script_vault(&request)
                    .await
                    .map_err(|_| {
                        anyhow::anyhow!("The local script could not be approved for vault access")
                    })?
            };
            // Preflight retired its generation; an old interrupt handle
            // cannot cancel the provider open or the following execution.
            let _interrupt = InterruptTask::for_current_generation(&engine);
            tokio::task::yield_now().await;
            let provider = open_provider(engine.interrupt_handle().token())
                .await
                .map_err(|_| anyhow::anyhow!("The selected script vault could not be opened"))?;
            // The terminal's explicit, per-run alias list is host consent.
            // No permission is inferred from the provider or script contents.
            let approval = challenge.approve(Rc::new(AllowedVault { names, provider }));
            Ok::<_, anyhow::Error>(
                engine
                    .execute_request_with_approved_script_vault(request, approval)
                    .await,
            )
        })
    })
    .await;
    let streams = match response {
        Ok(Ok(response)) => response
            .result
            .ok()
            .and_then(|outcome| {
                outcome.with_owned(|outcome| (!outcome.has_errors()).then_some(outcome.streams))
            })
            .context("The approved local script did not complete"),
        Ok(Err(error)) => Err(error),
        Err(_) => Err(anyhow::anyhow!(
            "The approved local script did not complete"
        )),
    };
    let retirement = engine.close_gracefully().await;

    // Never render workspace values, structured outcomes, source fragments,
    // or runtime error text from this route. Only explicit console entries
    // go to the terminal; the approved script can choose what it writes.
    let streams = streams?;
    if retirement.is_err() {
        bail!("The local script vault session could not be retired");
    }
    Ok(streams)
}

fn validate_route(
    invocation: &ScriptInvocation,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
    host: HostRoute,
) -> Result<()> {
    let is_m_file = invocation
        .script
        .extension()
        .and_then(|part| part.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("m"));
    if !is_m_file
        || !invocation.args.is_empty()
        || invocation.function.is_some()
        || !invocation.fea_root.is_empty()
        || invocation.execution != ExecutionTargetArgs::default()
        || cli.batch_statement.is_some()
    {
        bail!("--allow-secret requires a local .m file and cannot be combined with worker or remote options");
    }
    if invocation.json
        || invocation.emit_bytecode_path.is_some()
        || cli.artifacts_dir.is_some()
        || cli.artifacts_manifest.is_some()
    {
        bail!(
            "--allow-secret cannot be combined with machine output, artifacts, or bytecode export"
        );
    }
    require_private_console(cli, config, host.diagnostic_environment)?;
    if !host.direct_terminal {
        bail!("--allow-secret requires interactive stdin, stdout and stderr");
    }
    Ok(())
}

fn require_private_console(
    cli: &Cli,
    config: &RunMatRuntimeConfig,
    diagnostic_environment: bool,
) -> Result<()> {
    if cli.debug
        || cli.verbose
        || cli.gc_stats
        || config.runtime.verbose
        || config.gc.collect_stats
        || config.logging.debug
        || matches!(config.logging.level, LogLevel::Debug | LogLevel::Trace)
        || matches!(
            cli.log_level,
            crate::cli::LogLevel::Debug | crate::cli::LogLevel::Trace
        )
        || config.logging.file.is_some()
        || config.logging.otel.enabled
        || diagnostic_environment
    {
        bail!("The script vault requires diagnostic logging and export to be disabled");
    }
    Ok(())
}

fn diagnostic_environment_requested() -> bool {
    [
        "RUST_LOG",
        "RUST_BACKTRACE",
        "RUNMAT_LOG",
        "RUNMAT_WORKER_LOG_FILE",
        "RUNMAT_CONSTRUCTOR_TRACE",
        "RUNMAT_DEBUG_REPL",
        "RUNMAT_DEBUG_STACK",
        "RUNMAT_DEBUG_STORE_VAR",
        "RUNMAT_DEBUG_VARS",
        "RUNMAT_DEBUG_INDEX",
        "RUNMAT_DEBUG_FUSION",
        "RUNMAT_DEBUG_MAX",
        "RUNMAT_DEBUG_QR",
        "RUNMAT_DEBUG_ZEROS_FALLBACK",
    ]
    .into_iter()
    .any(|key| std::env::var_os(key).is_some())
}

fn allowed_names(names: &[String]) -> Result<BTreeSet<String>> {
    // Bound the explicit invocation grant; no globs, prefixes or fallback.
    if names.is_empty() || names.len() > 64 {
        bail!("Provide between 1 and 64 exact script vault names");
    }
    names
        .iter()
        .map(|name| {
            ScriptSecretName::parse(name)
                .map(|_| name.clone())
                .map_err(|_| anyhow::anyhow!("--allow-secret requires a valid nonempty name"))
        })
        .collect()
}

#[cfg(test)]
mod tests;
