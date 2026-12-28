use anyhow::{Context, Result};
use log::{info, warn};
use runmat_config::project::{resolve_project_source_input_from, ResolveProjectSourceInputError};
use runmat_config::runtime::RunMatRuntimeConfig;
use runmat_core::{
    abi::{
        DiagnosticSeverity, ExecutionOutcome, ExecutionRequest, ExecutionSourceContext,
        HostExecutionPolicy, RuntimeDiagnostic, RuntimeFlow, SourceInput,
    },
    TelemetryHost, TelemetryRunConfig, TelemetryRunFinish,
};
use runmat_runtime::context::RuntimeStartupMode;
use runmat_time::Instant;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::cli::{CaptureFiguresMode, Cli, ExecutionTarget, ExecutionTargetArgs, FigureSize};
use crate::commands::accel::dump_provider_telemetry_if_requested;
use crate::commands::bytecode::{emit_bytecode_with_catalog, write_bytecode_output};
use crate::commands::fea::execute_fea_path;
use crate::commands::package::install_project_for_source;
use crate::commands::piped_input::PipedInput;
use crate::commands::session::{
    create_session_with_startup, drive_with_graphics_callbacks, future::boxed_command,
};
use crate::commands::streams::emit_execution_streams;
use crate::diagnostics::{format_frontend_error, format_runtime_diagnostic};
use crate::presentation;
use crate::telemetry::{capture_provider_snapshot, TelemetryRunKind};
use crate::AlreadyReportedCliError;

#[path = "script/lifecycle.rs"]
mod lifecycle;

pub async fn execute_script(
    script: PathBuf,
    emit_bytecode_path: Option<PathBuf>,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
) -> Result<()> {
    execute_script_with_args(
        script,
        vec![],
        emit_bytecode_path,
        cli,
        config,
        false,
        ExecutionTargetArgs::default(),
    )
    .await
}

pub async fn execute_script_with_args(
    script: PathBuf,
    args: Vec<String>,
    emit_bytecode_path: Option<PathBuf>,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
    json: bool,
    execution: ExecutionTargetArgs,
) -> Result<()> {
    execute_script_with_graphics(
        ScriptInvocation {
            script,
            args,
            function: None,
            emit_bytecode_path,
            json,
            fea_root: crate::cli::FeaRootArgs::default(),
            execution,
        },
        cli,
        config,
        &runmat_core::SessionGraphicsHost::Unavailable,
    )
    .await
}

pub(crate) struct ScriptInvocation {
    pub(crate) script: PathBuf,
    pub(crate) args: Vec<String>,
    pub(crate) function: Option<String>,
    pub(crate) emit_bytecode_path: Option<PathBuf>,
    pub(crate) json: bool,
    /// `--study`/`--sweep` selection; only `.fea` documents accept it.
    pub(crate) fea_root: crate::cli::FeaRootArgs,
    pub(crate) execution: ExecutionTargetArgs,
}

pub(crate) async fn execute_script_with_graphics(
    invocation: ScriptInvocation,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
    graphics: &runmat_core::SessionGraphicsHost,
) -> Result<()> {
    let ScriptInvocation {
        script,
        args,
        function,
        emit_bytecode_path,
        json,
        fea_root,
        execution,
    } = invocation;
    if function.is_some()
        && (script.as_path() == Path::new("-")
            || crate::commands::fea::source::is_fea_source_path(&script)
            || !matches!(execution.resolve()?, ExecutionTarget::Remote(_)))
    {
        anyhow::bail!("--function requires remote execution of a MATLAB source file");
    }
    if script.as_path() == Path::new("-") {
        validate_local_script_arguments(&args)?;
        if !matches!(execution.resolve()?, ExecutionTarget::Local) {
            anyhow::bail!("remote execution requires a project-owned source file, not stdin");
        }
        return boxed_command(|| {
            execute_stdin_script_with_graphics(emit_bytecode_path, cli, config, graphics)
        })
        .await;
    }
    let script = resolve_script_input(script)?;
    info!("Executing script: {script:?}");

    if crate::commands::fea::source::is_fea_source_path(&script) {
        if emit_bytecode_path.is_some() {
            anyhow::bail!("--emit-bytecode is only supported for .m script files");
        }
        if !args.is_empty() {
            anyhow::bail!(".fea files do not accept positional script arguments");
        }
        return boxed_command(|| execute_fea_path(script, fea_root, cli, config, json, execution))
            .await;
    }
    if !fea_root.is_empty() {
        anyhow::bail!(
            "--study and --sweep select a root of a .fea document; {script:?} is not one"
        );
    }

    if let ExecutionTarget::Remote(target) = execution.resolve()? {
        if emit_bytecode_path.is_some() {
            anyhow::bail!("--emit-bytecode cannot be combined with remote execution");
        }
        return boxed_command(|| {
            crate::commands::job::submit::submit(
                crate::commands::job::submit::JobSubmission {
                    file: script,
                    project: target.project,
                    cluster: target.cluster,
                    queue: target.queue,
                    trust_identity: target.trust_identity,
                    function,
                    idempotency_key: target.idempotency_key,
                    workers: target.workers,
                    detach: target.detach,
                    json,
                    args,
                },
                cli,
                config,
            )
        })
        .await;
    }

    if let Some(path) = &emit_bytecode_path {
        validate_local_script_arguments(&args)?;
        let content = fs::read_to_string(&script)
            .with_context(|| format!("Failed to read script file: {script:?}"))?;
        let project = crate::commands::package::resolve_for_source(&script, cli).await?;
        let catalog = project.as_ref().map(|project| {
            runmat_package::source_symbols_from_frozen(&project.resolved.frozen, &script)
        });
        let output = emit_bytecode_with_catalog(&content, config, catalog.as_ref())
            .with_context(|| format!("Failed to emit bytecode for {script:?}"))?;
        write_bytecode_output(path, &output)?;
        return Ok(());
    }

    let source_name = script.to_string_lossy().to_string();
    boxed_command(|| {
        execute_script_request(
            script,
            SourceInput::Path(source_name),
            cli,
            config,
            graphics,
            RuntimeStartupMode::Standard,
            Some(args),
        )
    })
    .await
}

/// CLI stdin is a whole script, not a sequence of REPL submissions. Its
/// synthetic source name is deliberately not a project-owned file identity:
/// package installation comes from the current directory, while compilation
/// uses exactly the bytes captured by the CLI's exclusive stdin reader.
pub(crate) async fn execute_stdin_script_with_graphics(
    emit_bytecode_path: Option<PathBuf>,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
    graphics: &runmat_core::SessionGraphicsHost,
) -> Result<()> {
    let content = PipedInput::stdin()?
        .await
        .context("Failed to read stdin script")?;
    if let Some(path) = emit_bytecode_path {
        let output = emit_bytecode_with_catalog(&content, config, None)
            .context("Failed to emit bytecode for stdin script")?;
        return write_bytecode_output(&path, &output);
    }
    let cwd = std::env::current_dir().context("Failed to resolve current directory")?;
    boxed_command(|| {
        execute_script_request(
            cwd,
            SourceInput::Text {
                name: "<stdin>".to_owned(),
                text: content,
            },
            cli,
            config,
            graphics,
            RuntimeStartupMode::Standard,
            None,
        )
    })
    .await
}

pub(crate) async fn execute_batch_statement(
    statement: &str,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
    graphics: &runmat_core::SessionGraphicsHost,
) -> Result<()> {
    let cwd = std::env::current_dir().context("Failed to resolve current directory")?;
    boxed_command(|| {
        execute_script_request(
            cwd,
            SourceInput::Text {
                name: "<batch>".to_owned(),
                text: statement.to_owned(),
            },
            cli,
            config,
            graphics,
            RuntimeStartupMode::Batch,
            None,
        )
    })
    .await
}

pub(crate) fn validate_local_script_arguments(args: &[String]) -> Result<()> {
    if !args.is_empty() {
        anyhow::bail!(
            "local MATLAB script execution does not accept positional arguments; \
             invoke a typed function entrypoint through `runmat job submit --function`"
        );
    }
    Ok(())
}

pub(crate) fn resolve_script_input(script: PathBuf) -> Result<PathBuf> {
    let cwd = std::env::current_dir().context("failed to resolve current working directory")?;
    resolve_project_source_input_from(&cwd, &script).map_err(|err| match err {
        ResolveProjectSourceInputError::EntrypointResolve { .. } => {
            anyhow::anyhow!(
                "failed to resolve script target '{}': {}",
                script.display(),
                err
            )
        }
    })
}

pub(crate) async fn execute_script_contents(
    script: PathBuf,
    content: String,
    emit_bytecode_path: Option<PathBuf>,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
) -> Result<()> {
    info!("Executing script source: {script:?}");

    if let Some(path) = &emit_bytecode_path {
        let project = crate::commands::package::resolve_for_source(&script, cli).await?;
        let catalog = project.as_ref().map(|project| {
            runmat_package::source_symbols_from_frozen(&project.resolved.frozen, &script)
        });
        let output = emit_bytecode_with_catalog(&content, config, catalog.as_ref())
            .with_context(|| format!("Failed to emit bytecode for {script:?}"))?;
        write_bytecode_output(path, &output)?;
        return Ok(());
    }

    let source_name = script.to_string_lossy().to_string();
    boxed_command(|| {
        execute_script_request(
            script,
            SourceInput::Text {
                name: source_name,
                text: content.clone(),
            },
            cli,
            config,
            &runmat_core::SessionGraphicsHost::Unavailable,
            RuntimeStartupMode::Standard,
            None,
        )
    })
    .await
}

async fn close_script_session(
    engine: &runmat_core::RunMatSession,
) -> Result<(), runmat_runtime::RuntimeError> {
    let (result, streams) = boxed_command(|| engine.close_gracefully_with_streams()).await;
    emit_execution_streams(&streams);
    engine.shutdown_local_tasks();
    result
}

async fn execute_script_request(
    script: PathBuf,
    request_source: SourceInput,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
    graphics: &runmat_core::SessionGraphicsHost,
    startup_mode: RuntimeStartupMode,
    file_arguments: Option<Vec<String>>,
) -> Result<()> {
    let enable_jit = config.jit.enabled;
    let mut engine = create_session_with_startup(
        enable_jit,
        config.runtime.verbose,
        config,
        "Failed to create execution engine",
        graphics,
        startup_mode,
    )?;
    let _project_lease = install_project_for_source(&mut engine, &script, cli).await?;
    crate::commands::session::clipboard::install_cli_clipboard(&mut engine);
    crate::commands::session::external_web::install_interactive_external_web(
        &mut engine,
        matches!(&request_source, SourceInput::Path(_)) && atty::is(atty::Stream::Stdin),
    );
    let mut script_run = engine.telemetry_run(TelemetryRunConfig {
        kind: TelemetryRunKind::Script,
        jit_enabled: config.jit.enabled,
        accelerate_enabled: config.accelerate.enabled,
    });
    let start_time = Instant::now();
    let request = ExecutionRequest::for_source(
        request_source,
        crate::diagnostics::parser_compat(config.language.compat),
        HostExecutionPolicy::default(),
        engine.workspace_handle(),
    );
    // Only local file commands and explicit batch statements own a CLI
    // lifecycle. Stdin, bytecode emission and embedded requests stay literal.
    let mut startup = None;
    let mut finish = None;
    if file_arguments.is_some() || matches!(startup_mode, RuntimeStartupMode::Batch) {
        let cwd = std::env::current_dir()?;
        let selected = script.canonicalize().ok();
        let hook = |name: &str| -> Result<Option<ExecutionRequest>> {
            let path = cwd.join(name);
            if !path.is_file()
                || path
                    .canonicalize()
                    .ok()
                    .as_ref()
                    .is_some_and(|p| Some(p) == selected.as_ref())
            {
                return Ok(None);
            }
            Ok(Some(ExecutionRequest::for_source(
                SourceInput::Path(
                    path.to_str()
                        .context("Non-UTF-8 lifecycle path")?
                        .to_owned(),
                ),
                request.compatibility,
                request.host_policy.clone(),
                request.workspace,
            )))
        };
        startup = hook("startup.m")?;
        finish = hook("finish.m")?;
    }
    engine.enable_command_exit();
    let interrupt = engine.interrupt_handle();
    let signal_task = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            interrupt.cancel(runmat_execution::CancellationReason::User);
        }
    });
    tokio::task::yield_now().await;
    let local_tasks = engine.local_task_driver();
    let callbacks = engine.graphics_callback_queue().cloned();
    let response = boxed_command(|| {
        let execute = async {
            let mut early = None;
            if let Some(hook) = startup {
                let response = engine.execute_request(hook).await;
                let status = engine.take_command_exit();
                match &response.result {
                    Ok(outcome) if status.is_none() && !outcome.has_errors() => {
                        emit_execution_streams(&outcome.streams)
                    }
                    _ => early = Some((response, status)),
                }
            }
            let (response, status) = if let Some(started) = early {
                started
            } else {
                let response = match startup_mode {
                    RuntimeStartupMode::Batch => engine.execute_batch_request(request).await,
                    RuntimeStartupMode::Standard => match file_arguments {
                        Some(args) => engine.execute_file_command(request, args).await,
                        None => engine.execute_request(request).await,
                    },
                };
                (response, engine.take_command_exit())
            };
            if let Some(hook) = finish {
                if let Ok(outcome) = &response.result {
                    emit_execution_streams(&outcome.streams);
                }
                let cleanup = engine.execute_request(hook).await;
                let finish_status = engine.take_command_exit();
                let primary_failed =
                    status.is_none() && !response.result.as_ref().is_ok_and(|o| !o.has_errors());
                if !primary_failed
                    && (finish_status.is_some()
                        || !cleanup.result.as_ref().is_ok_and(|o| !o.has_errors()))
                {
                    return (cleanup, false, finish_status);
                }
                match &cleanup.result {
                    Ok(outcome) => {
                        emit_execution_streams(&outcome.streams);
                        if let Some(error) = outcome_error_diagnostic(outcome) {
                            eprintln!(
                                "{}",
                                format_script_runtime_diagnostic(error, &cleanup.source_context)
                            );
                        }
                    }
                    Err(error) => eprintln!("finish.m: {error}"),
                }
                return (response, true, status);
            }
            (response, false, status)
        };
        local_tasks.drive_until(drive_with_graphics_callbacks(
            callbacks,
            runmat_filesystem::LiveDatastoreScope::run_native_script(execute),
        ))
    })
    .await;
    signal_task.abort();
    let (response, emitted, status) =
        response.context("Local callback driver stopped during script execution")??;
    if let Some(code) = status {
        if !emitted {
            if let Ok(outcome) = &response.result {
                emit_execution_streams(&outcome.streams);
            }
        }
        let graphics = engine.flush_graphics().await;
        let jit_used = response.result.as_ref().is_ok_and(|o| o.used_jit);
        drop(response);
        let close = close_script_session(&engine).await;
        graphics.context("failed to flush native graphics")?;
        close.context("failed to close script session")?;
        if let Some(run) = script_run.take() {
            run.finish(TelemetryRunFinish {
                duration: Some(start_time.elapsed()),
                success: code == 0,
                jit_used,
                error: None,
                failure: None,
                host: Some(TelemetryHost::Cli),
                counters: None,
                provider: capture_provider_snapshot(),
            });
        }
        return if code == 0 {
            Ok(())
        } else {
            Err(crate::CommandExit(code).into())
        };
    }
    let source_context = response.source_context;
    let mut outcome = match response.result {
        Ok(outcome) => outcome,
        Err(err) => {
            if let Err(shutdown_error) = close_script_session(&engine).await {
                warn!("could not close script session after execution failure: {shutdown_error}");
            }
            let failure = err.telemetry_failure_info();
            if let Some(run) = script_run.take() {
                run.finish(TelemetryRunFinish {
                    duration: Some(start_time.elapsed()),
                    success: false,
                    jit_used: false,
                    error: Some(failure.code.clone()),
                    failure: Some(failure),
                    host: Some(TelemetryHost::Cli),
                    counters: None,
                    provider: capture_provider_snapshot(),
                });
            }
            if let Some(diag) = format_frontend_error(
                &err,
                source_context.source_name(),
                source_context.source_text(),
            ) {
                eprintln!("{diag}");
            } else {
                eprintln!("{}: {err}", presentation::stderr().error("Execution error"));
            }
            return Err(AlreadyReportedCliError.into());
        }
    };
    let graphics = engine.flush_graphics().await;
    let execution_time = start_time.elapsed();
    if !emitted {
        emit_execution_streams(&outcome.streams);
    }

    let provider_snapshot = capture_provider_snapshot();
    let error_payload = outcome_error_code(&outcome);
    let success = error_payload.is_none();

    let artifacts = ScriptArtifactsPlan::from_cli(cli);
    if let Ok(Some(artifacts_plan)) = &artifacts {
        if let Err(err) = write_script_artifacts(
            artifacts_plan,
            &script,
            &outcome,
            &source_context,
            execution_time,
            success,
            error_payload.as_deref(),
        )
        .await
        {
            warn!("Failed to write run artifacts: {err}");
            eprintln!(
                "{}: failed to write run artifacts: {err}",
                presentation::stderr().warning("Warning")
            );
        }
    }

    // Finish consuming script values before retiring the workspace. Keep
    // diagnostics available to compose the script and callback failures.
    let verbose_result = match &outcome.flow {
        RuntimeFlow::Single(value) if config.runtime.verbose => Some(format!("{value:?}")),
        _ => None,
    };
    outcome.flow = RuntimeFlow::NoValue;
    outcome.workspace_delta.upserts.clear();
    outcome.display_events.clear();
    let close = close_script_session(&engine).await;
    graphics.context("failed to flush native graphics")?;
    let _ = artifacts?;
    let lifecycle_failure = match lifecycle::complete(&outcome, close) {
        Ok(()) => None,
        Err(error) if outcome.has_errors() => Some(error),
        Err(error) => {
            return Err(anyhow::Error::new(error).context("failed to close script session"))
        }
    };

    if let Some(run) = script_run.take() {
        run.finish(TelemetryRunFinish {
            duration: Some(execution_time),
            success,
            jit_used: outcome.used_jit,
            error: error_payload.clone(),
            failure: None,
            host: Some(TelemetryHost::Cli),
            counters: None,
            provider: provider_snapshot,
        });
    }

    if let Some(diagnostic) = outcome_error_diagnostic(&outcome) {
        eprintln!(
            "{}",
            format_script_runtime_diagnostic(diagnostic, &source_context)
        );
        if let Some(failure) = lifecycle_failure {
            if let Some(cleanup) = failure.source {
                // Original structured diagnostic is rendered above, unchanged.
                // The canonical composition retains the cleanup as secondary.
                eprintln!("{cleanup}");
            }
        }
        return Err(AlreadyReportedCliError.into());
    } else {
        if outcome.used_jit {
            info!("Script executed successfully in {:?} (JIT)", execution_time);
        } else {
            info!("Script executed successfully in {:?}", execution_time);
        }
        // The session has already rendered unsuppressed values (including their
        // assignment labels) into streams. Flow is the structured return value,
        // not an additional console event. Keep verbose inspection diagnostic-only.
        if let Some(value) = verbose_result {
            eprintln!("Execution result: {value}");
        }
    }

    dump_provider_telemetry_if_requested();
    Ok(())
}

#[derive(Clone, Debug)]
struct ScriptArtifactsPlan {
    artifacts_dir: PathBuf,
    manifest_path: PathBuf,
    capture_figures: CaptureFiguresMode,
    figure_size: FigureSize,
    max_figures: usize,
}

impl ScriptArtifactsPlan {
    fn from_cli(cli: &Cli) -> Result<Option<Self>> {
        let artifacts_dir = match (&cli.artifacts_dir, &cli.artifacts_manifest) {
            (Some(dir), _) => Some(dir.clone()),
            (None, Some(manifest)) => manifest.parent().map(normalize_manifest_parent),
            (None, None) => None,
        };

        let Some(artifacts_dir) = artifacts_dir else {
            return Ok(None);
        };

        let manifest_path = cli
            .artifacts_manifest
            .clone()
            .unwrap_or_else(|| artifacts_dir.join("run_manifest.json"));

        Ok(Some(Self {
            artifacts_dir,
            manifest_path,
            capture_figures: cli.capture_figures,
            figure_size: cli.figure_size.clone(),
            max_figures: cli.max_figures,
        }))
    }
}

fn normalize_manifest_parent(parent: &Path) -> PathBuf {
    if parent.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        parent.to_path_buf()
    }
}

fn format_script_runtime_diagnostic(
    diagnostic: &RuntimeDiagnostic,
    source_context: &ExecutionSourceContext,
) -> String {
    format_runtime_diagnostic(
        diagnostic,
        Some(source_context.source_name()),
        source_context.source_text(),
    )
}

fn diagnostics_json(
    outcome: &ExecutionOutcome,
    source_context: &ExecutionSourceContext,
) -> Vec<serde_json::Value> {
    outcome
        .diagnostics
        .iter()
        .map(|diagnostic| {
            let span = diagnostic.span.as_ref().map(|span| {
                serde_json::json!({
                    "start": span.start,
                    "end": span.end,
                })
            });
            let rendered = if diagnostic.severity == DiagnosticSeverity::Error {
                Some(format_script_runtime_diagnostic(diagnostic, source_context))
            } else {
                None
            };
            serde_json::json!({
                "code": &diagnostic.code,
                "severity": format!("{:?}", diagnostic.severity).to_lowercase(),
                "message": &diagnostic.message,
                "span": span,
                "callstack": &diagnostic.callstack,
                "callstack_elided": diagnostic.callstack_elided,
                "rendered": rendered,
            })
        })
        .collect()
}

async fn write_script_artifacts(
    plan: &ScriptArtifactsPlan,
    script: &Path,
    outcome: &ExecutionOutcome,
    source_context: &ExecutionSourceContext,
    execution_time: Duration,
    success: bool,
    error_identifier: Option<&str>,
) -> Result<()> {
    fs::create_dir_all(&plan.artifacts_dir).with_context(|| {
        format!(
            "Failed to create artifacts directory {}",
            plan.artifacts_dir.display()
        )
    })?;

    let figure_exports = export_touched_figures(plan, &outcome.figures_touched).await;

    let mut stdout_bytes: usize = 0;
    let mut stderr_bytes: usize = 0;
    for stream in &outcome.streams {
        match stream.stream {
            runmat_core::ExecutionStreamKind::Stdout => stdout_bytes += stream.text.len(),
            runmat_core::ExecutionStreamKind::Stderr => stderr_bytes += stream.text.len(),
            runmat_core::ExecutionStreamKind::ClearScreen => {}
        }
    }

    let manifest = serde_json::json!({
        "schema_version": "runmat.artifacts.v1",
        "script": script.to_string_lossy(),
        "success": success,
        "execution_time_ms": execution_time.as_millis() as u64,
        "used_jit": outcome.used_jit,
        "error_identifier": error_identifier,
        "diagnostics": diagnostics_json(outcome, source_context),
        "figures_touched": outcome.figures_touched,
        "figure_exports": figure_exports,
        "stream_summary": {
            "entry_count": outcome.streams.len(),
            "stdout_bytes": stdout_bytes,
            "stderr_bytes": stderr_bytes,
        },
        "capture": {
            "capture_figures": format!("{:?}", plan.capture_figures).to_lowercase(),
            "figure_width": plan.figure_size.width,
            "figure_height": plan.figure_size.height,
            "max_figures": plan.max_figures,
        }
    });

    if let Some(parent) = plan.manifest_path.parent() {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "Failed to create manifest parent directory {}",
                parent.display()
            )
        })?;
    }
    fs::write(
        &plan.manifest_path,
        serde_json::to_string_pretty(&manifest)
            .context("Failed to serialize run artifacts manifest")?,
    )
    .with_context(|| {
        format!(
            "Failed to write artifacts manifest {}",
            plan.manifest_path.display()
        )
    })?;

    info!(
        "Wrote run artifacts manifest: {}",
        plan.manifest_path.display()
    );
    Ok(())
}

async fn export_touched_figures(
    plan: &ScriptArtifactsPlan,
    figures_touched: &[u32],
) -> Vec<serde_json::Value> {
    use runmat_runtime::builtins::plotting::{render_figure_snapshot, FigureHandle};

    let capture_enabled = match plan.capture_figures {
        CaptureFiguresMode::Off => false,
        CaptureFiguresMode::Auto => !figures_touched.is_empty(),
        CaptureFiguresMode::On => true,
    };
    if !capture_enabled {
        return Vec::new();
    }

    let figures_dir = plan.artifacts_dir.join("figures");
    if let Err(err) = fs::create_dir_all(&figures_dir) {
        warn!(
            "Failed to create figures artifact directory {}: {}",
            figures_dir.display(),
            err
        );
        return Vec::new();
    }

    let mut exports = Vec::new();

    for (index, handle_raw) in figures_touched.iter().enumerate().take(plan.max_figures) {
        let handle = FigureHandle::from(*handle_raw);
        match render_figure_snapshot(
            handle,
            plan.figure_size.width,
            plan.figure_size.height,
            None,
        )
        .await
        {
            Ok(bytes) => {
                let file_name = format!("figure_{:03}_h{}.png", index + 1, handle_raw);
                let file_path = figures_dir.join(file_name);
                if let Err(err) = fs::write(&file_path, bytes.as_slice()) {
                    exports.push(serde_json::json!({
                        "handle": handle_raw,
                        "ok": false,
                        "error": format!("failed_to_write: {}", err),
                    }));
                    continue;
                }
                exports.push(serde_json::json!({
                    "handle": handle_raw,
                    "ok": true,
                    "path": file_path.to_string_lossy(),
                    "format": "png",
                    "width": plan.figure_size.width,
                    "height": plan.figure_size.height,
                }));
            }
            Err(err) => {
                exports.push(serde_json::json!({
                    "handle": handle_raw,
                    "ok": false,
                    "error": err.to_string(),
                }));
            }
        }
    }

    exports
}

fn outcome_error_code(outcome: &ExecutionOutcome) -> Option<String> {
    outcome_error_diagnostic(outcome).map(|diagnostic| diagnostic.code.clone())
}

fn outcome_error_diagnostic(outcome: &ExecutionOutcome) -> Option<&RuntimeDiagnostic> {
    outcome
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.severity == DiagnosticSeverity::Error)
}

#[cfg(test)]
#[path = "script/future_size_tests.rs"]
mod future_size_tests;

#[cfg(test)]
mod tests {
    use super::{resolve_script_input, validate_local_script_arguments};
    use crate::test_support::ScopedCurrentDir;
    use std::fs;
    use std::path::PathBuf;

    #[test]
    fn local_script_arguments_reject_instead_of_being_discarded() {
        validate_local_script_arguments(&[]).unwrap();
        let error = validate_local_script_arguments(&["input".into()]).unwrap_err();
        assert!(error
            .to_string()
            .contains("does not accept positional arguments"));
    }

    #[test]
    fn resolves_named_entrypoint_to_manifest_path_target() {
        let tmp = tempfile::TempDir::new().unwrap();
        fs::create_dir_all(tmp.path().join("src")).unwrap();
        fs::write(tmp.path().join("src/main.m"), "x = 1;").unwrap();
        fs::write(
            tmp.path().join("runmat.toml"),
            r#"
[package]
name = "demo"

[sources]
roots = ["src"]

[entrypoints.main]
path = "src/main"
"#,
        )
        .unwrap();

        let _cwd = ScopedCurrentDir::enter(tmp.path());
        let resolved = resolve_script_input(PathBuf::from("main")).expect("resolve entrypoint");

        assert_eq!(
            resolved.canonicalize().unwrap(),
            tmp.path().join("src/main.m").canonicalize().unwrap()
        );
    }

    #[test]
    fn resolves_named_entrypoint_to_fea_file_target() {
        let tmp = tempfile::TempDir::new().unwrap();
        fs::create_dir_all(tmp.path().join("src")).unwrap();
        fs::create_dir_all(tmp.path().join("studies")).unwrap();
        fs::write(
            tmp.path().join("studies/bracket.fea"),
            "version: 1\nkind: study\nid: bracket\n",
        )
        .unwrap();
        fs::write(
            tmp.path().join("runmat.toml"),
            r#"
[package]
name = "demo"

[sources]
roots = ["src"]

[entrypoints.bracket]
path = "studies/bracket.fea"
"#,
        )
        .unwrap();

        let _cwd = ScopedCurrentDir::enter(tmp.path());
        let resolved = resolve_script_input(PathBuf::from("bracket")).expect("resolve entrypoint");

        assert_eq!(
            resolved.canonicalize().unwrap(),
            tmp.path()
                .join("studies/bracket.fea")
                .canonicalize()
                .unwrap()
        );
    }

    #[test]
    fn resolve_script_input_infers_m_extension_for_relative_path() {
        let tmp = tempfile::TempDir::new().unwrap();
        fs::create_dir_all(tmp.path().join("src")).unwrap();
        fs::write(tmp.path().join("src/main.m"), "x = 1;").unwrap();

        let _cwd = ScopedCurrentDir::enter(tmp.path());

        let resolved =
            resolve_script_input(PathBuf::from("src/main")).expect("should infer .m extension");

        assert_eq!(resolved, PathBuf::from("src/main.m"));
    }

    #[test]
    fn resolves_module_function_entrypoint_to_source_root_file() {
        let tmp = tempfile::TempDir::new().unwrap();
        fs::create_dir_all(tmp.path().join("src/app")).unwrap();
        fs::write(
            tmp.path().join("src/app/server.m"),
            "function y = main(); y = 1; end",
        )
        .unwrap();
        fs::write(
            tmp.path().join("runmat.toml"),
            r#"
[package]
name = "demo"

[sources]
roots = ["src"]

[entrypoints.server]
module = "app.server"
function = "main"
"#,
        )
        .unwrap();

        let _cwd = ScopedCurrentDir::enter(tmp.path());
        let resolved = resolve_script_input(PathBuf::from("server"))
            .expect("module/function entrypoint should resolve to module file");

        assert_eq!(
            resolved.canonicalize().unwrap(),
            tmp.path().join("src/app/server.m").canonicalize().unwrap()
        );
    }

    #[test]
    fn module_function_entrypoint_errors_when_module_file_missing() {
        let tmp = tempfile::TempDir::new().unwrap();
        fs::create_dir_all(tmp.path().join("src")).unwrap();
        fs::write(
            tmp.path().join("runmat.toml"),
            r#"
[package]
name = "demo"

[sources]
roots = ["src"]

[entrypoints.server]
module = "app.server"
function = "main"
"#,
        )
        .unwrap();

        let _cwd = ScopedCurrentDir::enter(tmp.path());
        let err = resolve_script_input(PathBuf::from("server"))
            .expect_err("missing module file should return explicit error");

        let message = err.to_string();
        assert!(
            message.contains("module/function target")
                || message.contains("did not resolve under configured source roots"),
            "unexpected error message: {message}"
        );
    }
}
