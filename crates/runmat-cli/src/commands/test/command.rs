use std::collections::BTreeSet;

use anyhow::{Context, Result};
use runmat_config::project::{ProjectCoverageFormat, ProjectTestIsolation, ProjectTestReport};
use runmat_config::runtime::RunMatRuntimeConfig;
use runmat_test::discovery::DiscoveryDiagnosticSeverity;
use runmat_test::result::TerminalDisposition;
use runmat_test_runner::artifact::persist_reports;
use runmat_test_runner::coverage::CoverageReportFormat;
use runmat_test_runner::host::IsolationMode;
use runmat_test_runner::plugin::{CoveragePlugin, PluginFanout};
use runmat_test_runner::reporter::{
    HumanReporter, JsonReporter, JunitReporter, ReporterFanout, TapReporter,
};
use runmat_test_runner::schedule::RetryPolicy;
use runmat_test_runner::worker::{RunSubmission, WorkerBackend};
use runmat_test_runner::{CoordinatedRun, Coordinator, CoordinatorConfig};
use runmat_test_runner_execution::{ExecutionBackendConfig, ExecutionWorkerBackend};
use runmat_test_runner_native::artifact::{export_reports, FilesystemArtifactStore};
use runmat_test_runner_native::host::{NativeCancellation, NativeClock};
use runmat_test_runner_native::telemetry::NativeTelemetry;
use runmat_test_runner_native::{
    LocalBackend, LocalBackendConfig, NativeWorkerExecutionConfig, ProcessBackend,
    ProcessBackendConfig,
};

use crate::cli::{Cli, TestArgs, TestCoverageFormatArg, TestIsolationArg, TestReportArg};
use crate::commands::outside_code;
use crate::presentation;

use super::discovery::prepare;
use super::exit::TestCommandError;
use super::remote::{RemoteTestBackend, RemoteTestBackendConfig};

pub async fn execute(args: TestArgs, cli: &Cli, runtime: &RunMatRuntimeConfig) -> Result<()> {
    // Circuit files named as targets run the circuit checks (ERC, review suites, DRC, simulation
    // limits); the other targets go to the test runner, which is skipped when none are left.
    let (circuits, rest): (Vec<_>, Vec<_>) = args
        .targets
        .iter()
        .cloned()
        .partition(|target| crate::commands::circuit_checks::is_circuit(target));
    let mut circuits_failed = false;
    if !circuits.is_empty() {
        let mut reports = Vec::new();
        for file in &circuits {
            let checked =
                outside_code::with_permission(args.allow_outside_code.as_deref(), || {
                    crate::commands::circuit_checks::check_file(file, true)
                })?;
            match checked {
                Ok(report) => reports.push(report),
                Err(error) => {
                    eprintln!("{}: {error:#}", presentation::stderr().error("Error"));
                    return Err(TestCommandError::new(2).into());
                }
            }
        }
        circuits_failed = !crate::commands::circuit_checks::print_reports(&reports, false)?;
        if rest.is_empty() {
            return if circuits_failed {
                Err(TestCommandError::new(1).into())
            } else {
                Ok(())
            };
        }
    }
    let args = TestArgs {
        targets: rest,
        ..args
    };
    let result = execute_runner(args, cli, runtime).await;
    if circuits_failed && result.is_ok() {
        return Err(TestCommandError::new(1).into());
    }
    result
}

async fn execute_runner(args: TestArgs, cli: &Cli, runtime: &RunMatRuntimeConfig) -> Result<()> {
    match execute_inner(args, cli, runtime).await {
        Ok(()) => Ok(()),
        Err(error) if error.downcast_ref::<TestCommandError>().is_some() => Err(error),
        Err(error) => {
            eprintln!("{}: {error:#}", presentation::stderr().error("Error"));
            Err(TestCommandError::new(2).into())
        }
    }
}

async fn execute_inner(args: TestArgs, cli: &Cli, runtime: &RunMatRuntimeConfig) -> Result<()> {
    let mut prepared = prepare(
        &args,
        cli,
        crate::diagnostics::parser_compat(runtime.language.compat),
    )
    .await?;
    let cluster = args.cluster.clone().or_else(|| {
        prepared
            .test_config
            .cluster
            .as_ref()
            .and_then(|cluster| cluster.profile.clone())
    });
    let project_policy = if cluster.is_some() {
        let project = prepared
            .project_handoff
            .as_ref()
            .context("remote tests require a frozen project")?;
        Some(
            runmat_config::runtime::ClusterRuntimePolicy::from_project_file(
                &project.project.manifest_path,
            )?,
        )
    } else {
        None
    };
    let project_runtime = project_policy
        .as_ref()
        .map(|policy| policy.runtime_config())
        .transpose()?;
    let runtime = project_runtime.as_ref().unwrap_or(runtime);
    if project_policy.is_some() {
        prepared = prepare(
            &args,
            cli,
            crate::diagnostics::parser_compat(runtime.language.compat),
        )
        .await?;
    }
    let enable_jit = runtime.jit.enabled;
    let mut session = runmat_core::RunMatSession::with_options(enable_jit, false)
        .context("failed to initialize test discovery session")?;
    session
        .apply_runtime_config(runtime)
        .context("failed to apply test runtime settings")?;
    if project_policy.is_some() {
        session.apply_cluster_runtime_config(runtime)?;
    }
    session.configure_test_snapshot(&prepared.snapshot)?;
    if let Some(project) = prepared.project_handoff.clone() {
        session
            .install_project_handoff(project)
            .await
            .context("failed to install frozen project for test discovery")?;
    }
    let prepared_run = session
        .prepare_tests(&prepared.snapshot, &prepared.selector)
        .context("test discovery and plan preparation failed")?;
    for diagnostic in &prepared_run.discovery.diagnostics {
        let source = diagnostic
            .source
            .as_ref()
            .map(|source| format!("{}: ", source.relative_path))
            .unwrap_or_default();
        match diagnostic.severity {
            DiscoveryDiagnosticSeverity::Error => eprintln!(
                "{}: {source}{} ({})",
                presentation::stderr().error("Error"),
                diagnostic.message,
                diagnostic.code
            ),
            DiscoveryDiagnosticSeverity::Warning => eprintln!(
                "{}: {source}{} ({})",
                presentation::stderr().warning("Warning"),
                diagnostic.message,
                diagnostic.code
            ),
            DiscoveryDiagnosticSeverity::Information => {
                eprintln!("Info: {source}{} ({})", diagnostic.message, diagnostic.code);
            }
        }
    }
    if prepared_run
        .discovery
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.severity == DiscoveryDiagnosticSeverity::Error)
    {
        anyhow::bail!("test discovery produced errors");
    }
    if prepared_run.plan.tests().next().is_none() {
        anyhow::bail!("no tests matched the requested selection");
    }
    let plan = prepared_run.plan;
    if args.list {
        for test in plan.tests() {
            println!(
                "{}\t{}\t{}",
                test.id.as_str(),
                test.display_name,
                test.procedure.source.relative_path
            );
        }
        return Ok(());
    }

    let isolation = isolation(&args, prepared.test_config.isolation)?;
    let allowed_environment = prepared
        .test_config
        .environment_allowlist
        .iter()
        .chain(args.environment_allowlist.iter())
        .cloned()
        .collect::<BTreeSet<_>>();
    let cancellation = NativeCancellation::default();
    let signal_cancellation = cancellation.clone();
    let signal_task = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            signal_cancellation.cancel("interrupted by user");
        }
    });
    let mut reporters = reporters(&args, &prepared.test_config.reports);
    let cluster_max_workers = args.max_workers.or_else(|| {
        prepared
            .test_config
            .cluster
            .as_ref()
            .and_then(|cluster| cluster.max_workers)
            .and_then(|value| usize::try_from(value).ok())
    });
    let mut jobs = args.jobs.or(prepared.test_config.jobs).unwrap_or(1);
    if let Some(max_workers) = cluster_max_workers {
        jobs = jobs.min(max_workers);
    }
    let config = CoordinatorConfig {
        isolation,
        jobs,
        timeout_ms: args.timeout_ms.or(prepared.test_config.timeout_ms),
        cancellation_grace_ms: 1_000,
        retry: RetryPolicy { max_attempts: 1 },
        shard_index: args
            .shard_index
            .or(prepared.test_config.shard.map(|shard| shard.index)),
        shard_count: args
            .shard_count
            .or(prepared.test_config.shard.map(|shard| shard.count)),
    };
    let submission = RunSubmission::new(plan, prepared.snapshot)?;
    let coordinator = Coordinator::new(config)?;
    let mut run = if let Some(cluster) = cluster {
        if !matches!(isolation, IsolationMode::Auto | IsolationMode::Process) {
            anyhow::bail!(
                "remote tests provide process isolation; '{}' was requested",
                isolation.as_str()
            );
        }
        let trust_identity = crate::cli::resolve_endpoint_trust(args.trust_identity.as_deref())?;
        let queue = args
            .queue
            .clone()
            .or_else(|| {
                prepared
                    .test_config
                    .cluster
                    .as_ref()
                    .and_then(|cluster| cluster.queue.clone())
            })
            .unwrap_or_else(|| "default".into());
        let project_handoff = prepared
            .project_handoff
            .clone()
            .context("remote tests require a project manifest with an exact frozen graph")?;
        let foreign_artifacts = crate::commands::package::prepare_foreign_artifacts(
            &project_handoff.project,
            runtime,
            false,
        )
        .context("failed to prepare project foreign artifacts for remote tests")?;
        let foreign_policy =
            runmat_core::foreign_artifacts::capture_foreign_policy_object(&runtime.foreign)
                .map_err(anyhow::Error::msg)?;
        let backend = RemoteTestBackend::new(RemoteTestBackendConfig {
            project: args.project,
            cluster: cluster.clone(),
            queue: queue.clone(),
            trust_identity,
            max_workers: jobs,
            project_handoff,
            interop: foreign_artifacts.interop,
            foreign_policy,
            runtime_policy: runmat_core::cluster_settings::capture_project_policy(
                project_policy
                    .as_ref()
                    .context("remote tests require project runtime policy")?,
            )
            .map_err(anyhow::Error::msg)?,
            foreign_artifacts: foreign_artifacts.objects,
            foreign_artifact_closures: foreign_artifacts.closures,
        })
        .map_err(|error| anyhow::anyhow!("failed to configure remote tests: {error}"))?;
        run_coordinator(
            &coordinator,
            submission,
            &backend,
            &cancellation,
            &mut reporters,
        )
        .await?
    } else {
        match isolation {
            IsolationMode::Auto | IsolationMode::Process => {
                let mut backend_config = ProcessBackendConfig::same_binary(
                    std::env::current_exe().context("failed to locate the runmat executable")?,
                );
                backend_config.project_handoff = prepared.project_handoff.clone();
                backend_config.execution = NativeWorkerExecutionConfig {
                    enable_jit,
                    accelerate: runtime.accelerate.clone(),
                    foreign: runtime.foreign.clone(),
                };
                for name in allowed_environment {
                    if let Ok(value) = std::env::var(&name) {
                        backend_config.environment.insert(name, value);
                    }
                }
                let backend = ProcessBackend::new(backend_config).map_err(|error| {
                    anyhow::anyhow!("failed to configure native workers: {error}")
                })?;
                let backend =
                    ExecutionWorkerBackend::new(backend, ExecutionBackendConfig::local(jobs))
                        .map_err(|error| {
                            anyhow::anyhow!("failed to configure execution-backed tests: {error}")
                        })?;
                run_coordinator(
                    &coordinator,
                    submission,
                    &backend,
                    &cancellation,
                    &mut reporters,
                )
                .await?
            }
            IsolationMode::Session | IsolationMode::None => {
                let mut backend_config = LocalBackendConfig::new(isolation);
                backend_config.execution = NativeWorkerExecutionConfig {
                    enable_jit,
                    accelerate: runtime.accelerate.clone(),
                    foreign: runtime.foreign.clone(),
                };
                backend_config.max_workers = jobs;
                backend_config.project_handoff = prepared.project_handoff.clone();
                let backend = LocalBackend::new(backend_config).map_err(|error| {
                    anyhow::anyhow!("failed to configure native sessions: {error}")
                })?;
                let backend =
                    ExecutionWorkerBackend::new(backend, ExecutionBackendConfig::local(jobs))
                        .map_err(|error| {
                            anyhow::anyhow!("failed to configure execution-backed tests: {error}")
                        })?;
                run_coordinator(
                    &coordinator,
                    submission,
                    &backend,
                    &cancellation,
                    &mut reporters,
                )
                .await?
            }
            IsolationMode::Worker => unreachable!("native worker isolation was rejected"),
        }
    };
    signal_task.abort();

    if coverage_requested(&args, prepared.test_config.coverage.enabled) {
        let coverage_config = &prepared.test_config.coverage;
        let roots = if args.coverage_roots.is_empty() {
            coverage_config
                .roots
                .iter()
                .map(|path| path.to_string_lossy().into_owned())
                .collect()
        } else {
            args.coverage_roots
                .iter()
                .map(|path| path.to_string_lossy().into_owned())
                .collect()
        };
        let exclude = coverage_config
            .exclude
            .iter()
            .chain(args.coverage_exclude.iter())
            .cloned()
            .collect();
        let filter = runmat_test::coverage::CoverageFilter {
            roots,
            exclude,
            include_generated: args.coverage_include_generated || coverage_config.include_generated,
            include_vendor: args.coverage_include_vendor || coverage_config.include_vendor,
        };
        let formats = coverage_formats(&args, &coverage_config.formats);
        let mut plugins = PluginFanout::default();
        plugins.push(CoveragePlugin::new(filter, formats));
        plugins.apply(&mut run);
        for event in &run.events {
            if let runmat_test::event::TestEventPayload::Plugin {
                plugin,
                status: runmat_test::event::PluginStatus::Failed,
                message,
                ..
            } = &event.payload
            {
                eprintln!(
                    "{}: plugin {plugin} failed: {}",
                    presentation::stderr().error("Error"),
                    message.as_deref().unwrap_or("unknown plugin failure")
                );
            }
        }
    }

    for report in &run.reports {
        if report.name == "test-results.txt" {
            print!("{}", String::from_utf8_lossy(&report.bytes));
        }
    }
    let report_root = if args.report_dir.is_absolute() {
        args.report_dir.clone()
    } else {
        prepared.project_root.join(&args.report_dir)
    };
    let store = FilesystemArtifactStore::new(report_root.as_path());
    let manifest = persist_reports(&store, &run.result.run_id, &run.reports).await?;
    export_reports(&report_root, &run.reports).await?;
    if run.result.state.is_success() {
        if run
            .reports
            .iter()
            .any(|report| report.name != "test-results.txt")
        {
            eprintln!("Reports: {} artifact(s)", manifest.artifacts.len());
        }
        return Ok(());
    }
    if run.result.state.disposition == TerminalDisposition::Cancelled {
        return Err(TestCommandError::new(130).into());
    }
    if run.infrastructure_failures > 0 || run.plugin_failures > 0 {
        return Err(TestCommandError::new(2).into());
    }
    Err(TestCommandError::new(1).into())
}

fn coverage_requested(args: &TestArgs, configured: bool) -> bool {
    configured
        || args.coverage
        || !args.coverage_formats.is_empty()
        || !args.coverage_roots.is_empty()
        || !args.coverage_exclude.is_empty()
        || args.coverage_include_generated
        || args.coverage_include_vendor
}

fn coverage_formats(
    args: &TestArgs,
    configured: &[ProjectCoverageFormat],
) -> Vec<CoverageReportFormat> {
    if !args.coverage_formats.is_empty() {
        return args
            .coverage_formats
            .iter()
            .map(|format| match format {
                TestCoverageFormatArg::Json => CoverageReportFormat::Json,
                TestCoverageFormatArg::Lcov => CoverageReportFormat::Lcov,
                TestCoverageFormatArg::Cobertura => CoverageReportFormat::Cobertura,
                TestCoverageFormatArg::Html => CoverageReportFormat::Html,
            })
            .collect();
    }
    if configured.is_empty() {
        return vec![CoverageReportFormat::Json, CoverageReportFormat::Html];
    }
    configured
        .iter()
        .map(|format| match format {
            ProjectCoverageFormat::Json => CoverageReportFormat::Json,
            ProjectCoverageFormat::Lcov => CoverageReportFormat::Lcov,
            ProjectCoverageFormat::Cobertura => CoverageReportFormat::Cobertura,
            ProjectCoverageFormat::Html => CoverageReportFormat::Html,
        })
        .collect()
}

async fn run_coordinator<B>(
    coordinator: &Coordinator,
    submission: RunSubmission,
    backend: &B,
    cancellation: &NativeCancellation,
    reporters: &mut ReporterFanout,
) -> Result<CoordinatedRun>
where
    B: WorkerBackend,
{
    coordinator
        .run(
            submission,
            backend,
            &NativeClock,
            cancellation,
            &NativeTelemetry,
            reporters,
        )
        .await
        .map_err(anyhow::Error::from)
}

fn isolation(args: &TestArgs, configured: Option<ProjectTestIsolation>) -> Result<IsolationMode> {
    let value = args
        .isolation
        .map(|value| match value {
            TestIsolationArg::Auto => IsolationMode::Auto,
            TestIsolationArg::Process => IsolationMode::Process,
            TestIsolationArg::Session => IsolationMode::Session,
            TestIsolationArg::None => IsolationMode::None,
        })
        .or_else(|| {
            configured.map(|value| match value {
                ProjectTestIsolation::Auto => IsolationMode::Auto,
                ProjectTestIsolation::Process => IsolationMode::Process,
                ProjectTestIsolation::Worker => IsolationMode::Worker,
                ProjectTestIsolation::Session => IsolationMode::Session,
                ProjectTestIsolation::None => IsolationMode::None,
            })
        })
        .unwrap_or(IsolationMode::Auto);
    if value == IsolationMode::Worker {
        anyhow::bail!("worker isolation is a browser capability; native hosts use process");
    }
    Ok(value)
}

fn reporters(args: &TestArgs, configured: &[ProjectTestReport]) -> ReporterFanout {
    let requested = if args.reports.is_empty() {
        if configured.is_empty() {
            vec![TestReportArg::Human]
        } else {
            configured
                .iter()
                .map(|format| match format {
                    ProjectTestReport::Human => TestReportArg::Human,
                    ProjectTestReport::Json => TestReportArg::Json,
                    ProjectTestReport::Junit => TestReportArg::Junit,
                    ProjectTestReport::Tap => TestReportArg::Tap,
                })
                .collect()
        }
    } else {
        args.reports.clone()
    };
    let mut reporters = ReporterFanout::default();
    let mut selected = Vec::new();
    for format in requested {
        if selected.contains(&format) {
            continue;
        }
        selected.push(format);
        match format {
            TestReportArg::Human => reporters.push(HumanReporter::default()),
            TestReportArg::Json => reporters.push(JsonReporter::default()),
            TestReportArg::Junit => reporters.push(JunitReporter::default()),
            TestReportArg::Tap => reporters.push(TapReporter::default()),
        }
    }
    reporters
}
