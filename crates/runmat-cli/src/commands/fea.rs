use anyhow::{Context, Result};
use runmat_config::runtime::RunMatRuntimeConfig;
use runmat_execution_runner_native::NativeStructuralStudyPlacement;
use runmat_runtime::analysis::{
    analysis_execute_structural_study_with_placement,
    analysis_execute_structural_sweep_with_placement, AnalysisStudyRunData, AnalysisStudySweepData,
};
use runmat_runtime::operations::{OperationContext, OperationEnvelope, OperationErrorEnvelope};
use serde::Serialize;
use std::path::PathBuf;

use crate::cli::{Cli, ExecutionTargetArgs};
use crate::presentation;
use crate::AlreadyReportedCliError;

mod child_run;
pub(crate) mod command;
mod input_materialization;
mod plan;
mod preparation;
mod progress;
pub(crate) mod remote;
pub(crate) mod result_presentation;
mod run;
mod snapshot;
pub(crate) mod source;

pub use command::{plan, reassess, render_snapshot, snapshot, verify_snapshot, SnapshotRequest};

#[derive(Debug)]
pub(crate) struct NativeAnalysisService {
    compatibility_mode: runmat_core::CompatMode,
}

impl NativeAnalysisService {
    pub(crate) const fn new(compatibility_mode: runmat_core::CompatMode) -> Self {
        Self { compatibility_mode }
    }
}

impl runmat_runtime::context::RuntimeAnalysisService for NativeAnalysisService {
    fn materialize_signal(
        &self,
        request: runmat_runtime::context::RuntimeSignalMaterializationRequest,
    ) -> runmat_runtime::context::RuntimeServiceFuture<
        Result<runmat_analysis_core::PhysicalSignal, runmat_runtime::RuntimeError>,
    > {
        Box::pin(async move {
            input_materialization::materialize_runtime_signal(request).map_err(|error| {
                runmat_runtime::build_runtime_error(error.to_string())
                    .with_identifier("RunMat:FEA:SignalMaterialization")
                    .build()
            })
        })
    }

    fn execute_study(
        &self,
        study: runmat_runtime::analysis::AnalysisStudySpec,
        context: OperationContext,
    ) -> runmat_runtime::context::RuntimeServiceFuture<
        Result<OperationEnvelope<AnalysisStudyRunData>, OperationErrorEnvelope>,
    > {
        let compatibility_mode = self.compatibility_mode;
        Box::pin(async move {
            let error_context = context.clone();
            let placement =
                NativeStructuralStudyPlacement::for_current_executable(compatibility_mode)
                    .map_err(|error| host_placement_error("study", error, &error_context))?;
            analysis_execute_structural_study_with_placement(&study, context, &placement).await
        })
    }

    fn execute_sweep(
        &self,
        sweep: runmat_runtime::analysis::AnalysisStudySweepSpec,
        context: OperationContext,
    ) -> runmat_runtime::context::RuntimeServiceFuture<
        Result<OperationEnvelope<AnalysisStudySweepData>, OperationErrorEnvelope>,
    > {
        let compatibility_mode = self.compatibility_mode;
        Box::pin(async move {
            let error_context = context.clone();
            let placement =
                NativeStructuralStudyPlacement::for_current_executable(compatibility_mode)
                    .map_err(|error| host_placement_error("sweep", error, &error_context))?;
            analysis_execute_structural_sweep_with_placement(&sweep, context, &placement).await
        })
    }
    fn execute_document(
        &self,
        path: PathBuf,
    ) -> runmat_runtime::context::RuntimeServiceFuture<
        Result<AnalysisStudyRunData, runmat_runtime::RuntimeError>,
    > {
        Box::pin(async move { run_document_through_cli(&path) })
    }
}

/// Runs a `.fea` document with this executable's public `run` command, then reads the
/// authenticated publication it wrote. The study runs exactly as it does from a shell.
#[expect(
    clippy::result_large_err,
    reason = "RuntimeAnalysisService requires the canonical owned RuntimeError; changing its storage belongs to runmat-runtime"
)]
fn run_document_through_cli(
    path: &std::path::Path,
) -> Result<AnalysisStudyRunData, runmat_runtime::RuntimeError> {
    let failure = |message: String| {
        runmat_runtime::build_runtime_error(message)
            .with_identifier("RunMat:fea:OperationFailed")
            .build()
    };
    let executable = std::env::current_exe()
        .map_err(|error| failure(format!("cannot locate the RunMat executable: {error}")))?;
    let mut command = std::process::Command::new(executable);
    command.arg("run").arg(path).arg("--json");
    let output = child_run::output(command)
        .map_err(|error| failure(format!("cannot run `runmat run`: {error}")))?;
    if runmat_runtime::interrupt::is_cancelled() {
        return Err(failure(format!(
            "`runmat run {}` was cancelled",
            path.display()
        )));
    }
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let reason = stderr
            .lines()
            .rev()
            .find(|line| line.trim_start().starts_with("Error"))
            .or_else(|| stderr.lines().rev().find(|line| !line.trim().is_empty()))
            .unwrap_or("no diagnostic was printed");
        let saved = serde_json::from_slice::<PrintedSweep>(&output.stdout)
            .map_or_else(|_| String::new(), |sweep| sweep.saved_cases());
        return Err(failure(format!(
            "`runmat run {}` failed: {reason}{saved}",
            path.display()
        )));
    }
    read_printed_study(path, &output.stdout).map_err(failure)
}

/// What `runmat run <study> --json` prints of one saved study.
#[derive(serde::Deserialize)]
struct PrintedStudy {
    study_definition_digest: String,
    result_manifest_artifact_path: String,
    /// Only names the run in an error, so its absence does not lose a solved study.
    #[serde(default)]
    step_run_ids: Vec<String>,
}

/// What `runmat run <path> --json` prints for a sweep, or for a study that solves one case per
/// frequency: one study for each case that succeeded.
#[derive(serde::Deserialize)]
struct PrintedSweep {
    cases: Vec<PrintedCase>,
}
#[derive(serde::Deserialize)]
struct PrintedCase {
    case_id: String,
    result: Option<PrintedStudy>,
}
impl PrintedSweep {
    /// The calls that open the saved cases, or nothing when no case was saved.
    fn saved_cases(&self) -> String {
        let calls = self
            .cases
            .iter()
            .filter_map(|case| {
                let run_id = case.result.as_ref()?.step_run_ids.last()?;
                Some(format!("{}: fea.results(\"{run_id}\")", case.case_id))
            })
            .collect::<Vec<_>>();
        if calls.is_empty() {
            return String::new();
        }
        format!(". To read the saved cases, use {}", calls.join(", "))
    }
}

/// The study that a finished `runmat run <path> --json` printed, read back from its saved
/// publication. The study is solved and saved by then, so an error names its last run.
fn read_printed_study(
    path: &std::path::Path,
    printed: &[u8],
) -> Result<AnalysisStudyRunData, String> {
    if let Ok(sweep) = serde_json::from_slice::<PrintedSweep>(printed) {
        return Err(format!(
            "`runmat run {}` solved and saved {} cases, but fea.run returns the result of one \
             study when it runs a file{}",
            path.display(),
            sweep.cases.len(),
            sweep.saved_cases()
        ));
    }
    let printed: PrintedStudy = serde_json::from_slice(printed).map_err(|error| {
        format!(
            "`runmat run {}` did not print one study result: {error}",
            path.display()
        )
    })?;
    let read_back = || {
        let definition: runmat_execution::Digest = printed
            .study_definition_digest
            .parse()
            .map_err(|error| format!("invalid study definition digest: {error}"))?;
        runmat_runtime::analysis::study_result_manifest::read_saved_study_publication(
            definition,
            std::path::Path::new(&printed.result_manifest_artifact_path),
        )
    };
    // One place for every cause: a program always learns where its finished study is.
    read_back().map_err(|error| {
        let open = printed
            .step_run_ids
            .last()
            .map_or_else(String::new, |run_id| {
                format!(" To read the saved result, use fea.results(\"{run_id}\").")
            });
        format!(
            "`runmat run {}` solved the study and saved its result, but this program could not \
             read the study back.{open} Cause: {error}",
            path.display()
        )
    })
}

fn host_placement_error(
    kind: &str,
    error: std::io::Error,
    context: &OperationContext,
) -> OperationErrorEnvelope {
    runmat_runtime::operations::operation_error(
        "fea.run_study",
        "fea.run_study/v1",
        context,
        runmat_runtime::operations::OperationErrorSpec {
            error_code: "RM.FEA.RUN_STUDY.HOST_PLACEMENT_UNAVAILABLE",
            error_type: runmat_runtime::operations::OperationErrorType::Backend,
            retryable: false,
            severity: runmat_runtime::operations::OperationErrorSeverity::Fatal,
        },
        format!("native {kind} placement is unavailable: {error}"),
        std::collections::BTreeMap::new(),
    )
}

pub async fn execute_fea_path(
    path: PathBuf,
    root: crate::cli::FeaRootArgs,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
    json: bool,
    execution: ExecutionTargetArgs,
    time_limit: Option<std::time::Duration>,
) -> Result<()> {
    command::run(path, root, execution, time_limit, json, cli, config).await
}

pub(crate) fn print_study_run_summary(data: &AnalysisStudyRunData, verbose: bool) {
    let styles = presentation::stdout();
    println!(
        "{}: {}",
        styles.success("FEA run complete"),
        styles.identifier(&data.study_id)
    );
    println!("  {} {}", styles.label("steps:"), data.steps.len());
    println!("  {} {:?}", styles.label("status:"), data.run_status);
    println!(
        "  {} {}",
        styles.label("numerically acceptable:"),
        data.numerically_acceptable
    );
    println!(
        "  {} {:?}",
        styles.label("solver:"),
        data.solver_convergence
    );
    println!("  {} {:?}", styles.label("quality:"), data.result_quality);
    println!(
        "  {} {}",
        styles.label("evidence:"),
        styles.path(&data.evidence_artifact_path)
    );
    for step in &data.steps {
        println!(
            "  step {}: {:?} / {:?} / {:?} on {:?}",
            styles.identifier(step.procedure_step.step_id.as_str()),
            step.procedure_step.family,
            step.procedure_step.procedure,
            step.procedure_step.solution_space,
            step.execution.backend
        );
        println!("    run id: {}", styles.identifier(&step.run_id));
        println!(
            "    results: {}",
            styles.help(format!("fea.results(\"{}\")", step.run_id))
        );
        for reason in &step.quality_reasons {
            println!("    quality {:?}: {}", reason.code, reason.detail);
        }
    }
    if verbose {
        println!("  sequence identity: {:?}", data.sequence_identity);
        println!("  study fingerprint: {}", data.study_fingerprint);
        println!("  operations:");
        for operation in &data.operation_sequence {
            println!("    {operation}");
        }
    }
}

pub(crate) fn print_sweep_run_summary(data: &AnalysisStudySweepData) {
    let styles = presentation::stdout();
    println!(
        "{}: {}",
        styles.success("FEA sweep complete"),
        styles.identifier(&data.sweep_id)
    );
    println!("  studies: {}", data.study_count);
    println!("  succeeded: {}", data.success_count);
    println!("  failed: {}", data.failed_count);
    println!(
        "  {} {}",
        styles.label("evidence:"),
        styles.path(&data.evidence_artifact_path)
    );
    if !data.run_entries.is_empty() {
        println!("  runs:");
        for entry in &data.run_entries {
            println!(
                "    {}  {} steps  {:?}  numerically acceptable: {}",
                entry.study_id,
                entry.result.steps.len(),
                entry.result.run_status,
                entry.result.numerically_acceptable
            );
        }
    }
    if !data.failure_entries.is_empty() {
        println!("  {}", styles.error("failures:"));
        for entry in &data.failure_entries {
            println!(
                "    {} [{}]: {} ({})",
                entry.study_id,
                entry.kind.as_str(),
                entry.message,
                entry.error_code
            );
        }
    }
}

pub(crate) fn print_envelope<T: Serialize>(
    envelope: &OperationEnvelope<T>,
    include_metadata: bool,
) -> Result<()> {
    if include_metadata {
        println!(
            "{}",
            serde_json::to_string_pretty(envelope).context("Failed to serialize FEA result")?
        );
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&envelope.data)
                .context("Failed to serialize FEA result")?
        );
    }
    Ok(())
}

fn report_operation_error(error: OperationErrorEnvelope) -> anyhow::Error {
    match serde_json::to_string_pretty(&error) {
        Ok(payload) => eprintln!("{payload}"),
        Err(_) => eprintln!("{}: {}", error.error_code, error.message.replace('\n', " ")),
    }
    AlreadyReportedCliError.into()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Printed by `runmat run modal-random-response.fea --json`, a study of two steps.
    const PRINTED_STUDY: &str = include_str!("../../tests/fixtures/printed_study.json");
    /// Printed by `runmat run bar-cooling-sweep.fea --json`.
    const PRINTED_SWEEP: &str = include_str!("../../tests/fixtures/printed_sweep.json");

    #[test]
    fn a_saved_study_that_cannot_be_read_back_is_named_by_its_run() {
        let study: serde_json::Value = serde_json::from_str(PRINTED_STUDY).unwrap();
        let last = study["step_run_ids"][1].as_str().unwrap();
        let mut damaged = study.clone();
        damaged["study_definition_digest"] = "damaged".into();
        for (printed, cause) in [
            (&study, "publication"),
            (&damaged, "invalid study definition digest"),
        ] {
            let error = read_printed_study(
                std::path::Path::new("bracket.fea"),
                printed.to_string().as_bytes(),
            )
            .unwrap_err();
            assert!(error.contains("solved the study and saved its result"));
            assert!(
                error.contains(&format!("fea.results(\"{last}\")")),
                "{error}"
            );
            let (_, stated) = error.split_once("Cause: ").unwrap();
            assert!(stated.contains(cause), "{error}");
        }
    }

    #[test]
    fn a_program_that_runs_a_sweep_learns_the_run_of_every_saved_case() {
        let sweep: serde_json::Value = serde_json::from_str(PRINTED_SWEEP).unwrap();
        let cases = sweep["cases"].as_array().unwrap();
        assert!(cases.len() > 1);
        let error = read_printed_study(
            std::path::Path::new("bar-cooling-sweep.fea"),
            PRINTED_SWEEP.as_bytes(),
        )
        .unwrap_err();
        assert!(error.contains("fea.run returns the result of one study when it runs a file"));
        for case in cases {
            let run_ids = case["result"]["step_run_ids"].as_array().unwrap();
            let call = format!(
                "{}: fea.results(\"{}\")",
                case["case_id"].as_str().unwrap(),
                run_ids.last().unwrap().as_str().unwrap()
            );
            assert!(error.contains(&call), "{error}");
        }
    }
}
