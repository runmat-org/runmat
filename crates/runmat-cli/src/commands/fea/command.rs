use anyhow::Result;
use runmat_analysis_language::{FeaDiagnostic, FeaSymbolKey, FeaSymbolKind};
use runmat_config::runtime::RunMatRuntimeConfig;
use runmat_runtime::analysis::{FeaRootSelector, FeaSourceCheckResult, ResolvedFeaRoot};
use std::path::PathBuf;

use crate::cli::{Cli, ExecutionTargetArgs, FeaRootArgs};
use crate::commands::script::resolve_script_input;
use crate::presentation;
use crate::AlreadyReportedCliError;

/// `runmat plan <file>.fea`
pub async fn plan(
    file: PathBuf,
    root: FeaRootArgs,
    json: bool,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
) -> Result<()> {
    let file = resolve_script_input(file)?;
    let checked = super::source::check_source(&file, cli, config).await?;
    require_valid(&checked, &file, json)?;
    super::plan::print(&resolve_root(&checked, &root)?, json)
}

/// `runmat run <file>.fea`: the run applies exactly the checks `runmat check` reports, then
/// prepares, meshes and solves the selected root.
pub(crate) async fn run(
    file: PathBuf,
    root: FeaRootArgs,
    execution: ExecutionTargetArgs,
    time_limit: Option<std::time::Duration>,
    json: bool,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
) -> Result<()> {
    let time_limit = time_limit
        .map(|limit| runmat_execution_runner_native::RunTimeLimit::starting_now(Some(limit)));
    let file = resolve_script_input(file)?;
    let checked = super::source::check_source(&file, cli, config).await?;
    require_valid(&checked, &file, json)?;
    let selected = resolve_root(&checked, &root)?;
    let notices = load_time_notices(&checked, &selected);
    if !notices.is_empty() {
        let sources = crate::commands::check::FeaDiagnosticSources::new(
            &file,
            &checked.root_module,
            &checked.source_root,
        );
        let styles = presentation::stderr();
        crate::commands::check::print_fea_diagnostics(&notices, &sources, &styles, true);
    }
    let options = super::run::RunOptions {
        execution,
        time_limit,
        json,
    };
    super::run::execute(file, checked, selected, options, cli, config).await
}

/// `runmat snapshot <file>.fea --out <metadata>`
pub struct SnapshotRequest {
    pub file: PathBuf,
    pub study: Option<String>,
    pub step: Option<String>,
    pub case: Option<String>,
    pub views: Vec<String>,
    pub out: PathBuf,
    pub presentation: crate::cli::SnapshotPresentationArgs,
}

pub async fn snapshot(
    request: SnapshotRequest,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
) -> Result<()> {
    let SnapshotRequest {
        file,
        study,
        step,
        case,
        views,
        out,
        presentation,
    } = request;
    let file = resolve_script_input(file)?;
    let checked = super::source::check_source(&file, cli, config).await?;
    require_valid(&checked, &file, true)?;
    let selected = resolve_root(&checked, &FeaRootArgs { study, sweep: None })?;
    super::snapshot::capture(
        &checked,
        selected,
        step.as_deref(),
        case.as_deref(),
        &views,
        &out,
        &presentation,
    )
    .await
}

pub async fn render_snapshot(
    snapshot: PathBuf,
    out: PathBuf,
    views: Vec<String>,
    presentation: crate::cli::SnapshotPresentationArgs,
) -> Result<()> {
    super::snapshot::render::render_saved(&snapshot, &out, &views, &presentation).await
}

pub fn verify_snapshot(snapshot: PathBuf, out: PathBuf) -> Result<()> {
    super::snapshot::verify::verify_saved_fields(&snapshot, &out)
}

/// `runmat reassess <file>.fea`
pub async fn reassess(
    file: PathBuf,
    study: Option<String>,
    original_definition: runmat_execution::Digest,
    result_manifest: PathBuf,
    json: bool,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
) -> Result<()> {
    let file = resolve_script_input(file)?;
    let checked = super::source::check_source(&file, cli, config).await?;
    require_valid(&checked, &file, json)?;
    let selected = resolve_root(&checked, &FeaRootArgs { study, sweep: None })?;
    let ResolvedFeaRoot::Study(study) = selected else {
        anyhow::bail!("reassessment requires one study; select it with --study");
    };
    let result = runmat_execution_runner_native::reassess_saved_fea_locally(
        &checked.session_source,
        original_definition,
        &result_manifest,
        &study.study,
        runmat_runtime::analysis::assessment::AssessmentEvaluationLimits::default(),
    )
    .await
    .map_err(anyhow::Error::msg)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&result)?);
    } else {
        let mut warned = std::collections::BTreeSet::new();
        for warning in result
            .assessments
            .iter()
            .flat_map(|assessment| &assessment.movement_warnings)
        {
            if warned.insert(warning.message.as_str()) {
                println!("warning: {}", warning.message);
            }
        }
        for diagnostic in &result.diagnostics {
            println!("warning: {}", diagnostic.message);
        }
        for assessment in &result.assessments {
            println!(
                "{}: {:?}",
                assessment.definition.assessment_id, assessment.result.status
            );
            if let Some(line) = &assessment.summary_line {
                println!("  {line}");
            }
            if let Some(peak) = &assessment.unsettled_peak {
                println!("  warning: {}", peak.message);
            }
            if let Some(judged) = &assessment.judged_samples {
                println!("  {}", judged.message);
            }
            if let Some(reason) = &assessment.last_value_only {
                println!("  {reason}");
            }
            if let Some(reason) = &assessment.verdict_withheld {
                println!("  {reason}");
            }
            let explained =
                assessment.last_value_only.is_some() || assessment.verdict_withheld.is_some();
            if let Some(issue) = assessment.result.issue.filter(|_| !explained) {
                println!("  evidence: {issue:?}");
            }
            if let Some(diagnostic) = &assessment.function_execution_diagnostic {
                println!("  execution: {diagnostic}");
            }
        }
        println!("Reassessment evidence: {}", result.evidence_artifact_path);
    }
    Ok(())
}

/// Whether `code` is a notice about loads and time steps, which `runmat run` gives before it
/// starts.
pub(super) fn is_load_time_notice(code: &str) -> bool {
    use runmat_analysis_fea::admission::{LOAD_ADDS_TIME_STEPS_CODE, LOAD_PEAK_MISSED_CODE};
    [LOAD_ADDS_TIME_STEPS_CODE, LOAD_PEAK_MISSED_CODE].contains(&code)
}

/// What the check says about the loads and time steps of `root`.
fn load_time_notices(
    source: &super::source::NativeCheckedFeaSource,
    root: &ResolvedFeaRoot,
) -> Vec<FeaDiagnostic> {
    let (kind, name) = match root {
        ResolvedFeaRoot::Study(study) => (FeaSymbolKind::Study, &study.study.study_id),
        ResolvedFeaRoot::Sweep(sweep) => (FeaSymbolKind::Sweep, &sweep.sweep.sweep_id),
    };
    let key = FeaSymbolKey {
        kind,
        name: name.clone(),
    };
    let Some(declaration) = source
        .program
        .declarations
        .get(&(source.root_module.clone(), key))
    else {
        return Vec::new();
    };
    source
        .check_result()
        .diagnostics
        .into_iter()
        .filter(|diagnostic| {
            is_load_time_notice(&diagnostic.code)
                && diagnostic
                    .location
                    .as_ref()
                    .is_some_and(|location| location.span == declaration.span)
        })
        .collect()
}

fn require_valid(
    source: &super::source::NativeCheckedFeaSource,
    file: &std::path::Path,
    json: bool,
) -> Result<()> {
    let report = source.check_result();
    if report.status.is_valid() {
        Ok(())
    } else {
        print_check_failure(source, file, &report, json)
    }
}

fn print_check_failure(
    source: &super::source::NativeCheckedFeaSource,
    file: &std::path::Path,
    report: &FeaSourceCheckResult,
    json: bool,
) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(report)?);
    } else {
        print_diagnostics(source, file, report);
    }
    Err(AlreadyReportedCliError.into())
}

/// Prints located diagnostics to stderr in the `runmat check` form, with its summary line.
fn print_diagnostics(
    source: &super::source::NativeCheckedFeaSource,
    file: &std::path::Path,
    report: &FeaSourceCheckResult,
) {
    if report.diagnostics.is_empty() {
        return;
    }
    let styles = presentation::stderr();
    let sources = crate::commands::check::FeaDiagnosticSources::new(
        file,
        &source.root_module,
        &source.source_root,
    );
    let counts =
        crate::commands::check::print_fea_diagnostics(&report.diagnostics, &sources, &styles, true);
    eprintln!("{}", counts.summary(file, &styles));
}

pub(crate) fn root_selector(args: &FeaRootArgs) -> Option<FeaRootSelector> {
    args.study
        .as_ref()
        .map(|id| FeaRootSelector::Study { id: id.clone() })
        .or_else(|| {
            args.sweep
                .as_ref()
                .map(|id| FeaRootSelector::Sweep { id: id.clone() })
        })
}

pub(crate) fn resolve_root(
    source: &super::source::NativeCheckedFeaSource,
    args: &FeaRootArgs,
) -> Result<ResolvedFeaRoot> {
    let selector = root_selector(args);
    source
        .resolve_root(selector.as_ref())
        .map_err(anyhow::Error::new)
}
