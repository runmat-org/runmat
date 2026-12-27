use anyhow::{bail, Result};
use runmat_analysis_fea::diagnostics::FeaDiagnosticSeverity;
use runmat_runtime::analysis::AnalysisStudyRunData;
use serde::Serialize;

use crate::presentation;

mod conjugate;
mod impact;
mod local;
use local::completed_summary;
pub(super) use local::print_completed_fea_result;

#[derive(Serialize)]
pub(super) struct LocalRunSummary {
    #[serde(flatten)]
    assessment_summary: AssessmentSummary,
    #[serde(flatten)]
    solve_placement: SolvePlacementSummary,
    /// Signed global heat balance of the final thermal solve, in watts.
    #[serde(skip_serializing_if = "Option::is_none")]
    thermal_energy_balance: Option<ThermalEnergyBalanceSummary>,
    /// Signed heat balance of a conjugate heat transfer study at its final state, in watts.
    #[serde(skip_serializing_if = "Option::is_none")]
    conjugate_energy_balance: Option<conjugate::ConjugateEnergyBalanceSummary>,
    /// Peak loads, energy balance and time steps of a drop or impact.
    #[serde(skip_serializing_if = "Option::is_none")]
    impact: Option<impact::ImpactRunSummary>,
    root_id: String,
    procedure: &'static str,
    study_definition_digest: String,
    mesh_digest: String,
    nodes: usize,
    elements: usize,
    boundary_faces: usize,
    step_run_ids: Vec<String>,
    /// Definition run ids of the steps; each resolves to its latest committed attempt, while
    /// `step_run_ids` name this execution's attempts.
    definition_run_ids: Vec<String>,
    /// Every committed attempt of each definition run id, oldest first (this execution last).
    attempt_run_ids: Vec<Vec<String>>,
    result_manifest_artifact_path: String,
}

/// A local run's summary with the natural frequencies of each step that extracted modes, in
/// mode order: what `runmat run` prints.
#[derive(Serialize)]
struct PrintedRunSummary {
    #[serde(flatten)]
    summary: LocalRunSummary,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    modes: Vec<StepModes>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    load_balance: Vec<StepLoadBalance>,
}

/// The applied loads, support reactions and their balance one static structural step published.
#[derive(Serialize)]
pub(super) struct StepLoadBalance {
    step: String,
    run_id: String,
    #[serde(flatten)]
    balance: runmat_analysis_fea::contracts::StructuralLoadBalance,
}

/// The load balance of every published static structural step, read from each step's stored
/// results.
pub(super) fn published_load_balances(
    publication: &AnalysisStudyRunData,
) -> Result<Vec<StepLoadBalance>> {
    let mut balances = Vec::new();
    for step in &publication.steps {
        let results = runmat_runtime::analysis::analysis_results_by_run_id_op(
            &step.run_id,
            runmat_runtime::analysis::AnalysisResultsQuery::metadata_only(),
            runmat_runtime::operations::OperationContext::new(None, None),
        )
        .map_err(|error| anyhow::anyhow!("{}: {}", error.error_code, error.message))?
        .data;
        if let Some(balance) = results.summary.structural_load_balance {
            balances.push(StepLoadBalance {
                step: step.procedure_step.step_id.as_str().to_string(),
                run_id: step.run_id.clone(),
                balance,
            });
        }
    }
    Ok(balances)
}

/// The natural frequencies one modal step published (its `modal.frequency_hz` list).
#[derive(Serialize)]
pub(super) struct StepModes {
    step: String,
    run_id: String,
    frequencies_hz: Vec<f64>,
}

/// The per-mode natural frequencies of every published step that extracted modes, read from
/// each step's stored results.
pub(super) fn published_modes(publication: &AnalysisStudyRunData) -> Result<Vec<StepModes>> {
    let mut modes = Vec::new();
    for step in &publication.steps {
        let results = runmat_runtime::analysis::analysis_results_by_run_id_op(
            &step.run_id,
            runmat_runtime::analysis::AnalysisResultsQuery::metadata_only(),
            runmat_runtime::operations::OperationContext::new(None, None),
        )
        .map_err(|error| anyhow::anyhow!("{}: {}", error.error_code, error.message))?
        .data;
        let frequencies = results.fields.iter().find(|field| {
            field.layout.quantity == runmat_analysis_core::ObservationQuantity::ModalFrequency
                && field.layout.location == runmat_analysis_core::FieldLocation::Mode
        });
        if let Some(values) = frequencies.and_then(|field| field.as_host_f64()) {
            modes.push(StepModes {
                step: step.procedure_step.step_id.as_str().to_string(),
                run_id: step.run_id.clone(),
                frequencies_hz: values.to_vec(),
            });
        }
    }
    Ok(modes)
}

pub(super) fn definition_run_ids(step_run_ids: &[String]) -> Vec<String> {
    step_run_ids
        .iter()
        .map(|id| {
            runmat_runtime::analysis::split_attempt_run_id(id)
                .map_or_else(|| id.clone(), |(definition, _)| definition.to_owned())
        })
        .collect()
}

/// Where the static solves ran and how: the effective memory ceiling the placement admitted and
/// the solve path each static step selected under it, and the method that solved each step.
/// Provenance only, outside every identity.
#[derive(Serialize, Default)]
pub(super) struct SolvePlacementSummary {
    #[serde(skip_serializing_if = "Option::is_none")]
    effective_memory_ceiling_bytes: Option<u64>,
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    static_solve_paths: std::collections::BTreeMap<
        String,
        runmat_analysis_fea::planning::resource::StaticSolvePath,
    >,
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    static_solve_methods: std::collections::BTreeMap<String, StaticSolveMethodSummary>,
}

/// The method that produced one static step's result, and the methods that stalled before it.
#[derive(Serialize)]
struct StaticSolveMethodSummary {
    solver_method: runmat_analysis_fea::SolverMethod,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    direct_fallbacks: Vec<runmat_analysis_fea::DirectSolveFallback>,
}

impl SolvePlacementSummary {
    fn of(numerical: &runmat_runtime::analysis::StructuralStudyNumericalResult) -> Self {
        match numerical {
            runmat_runtime::analysis::StructuralStudyNumericalResult::LinearSequence(sequence) => {
                Self {
                    effective_memory_ceiling_bytes: sequence.effective_memory_ceiling_bytes,
                    static_solve_paths: sequence
                        .steps
                        .iter()
                        .filter_map(|step| {
                            step.static_solve_path
                                .map(|path| (step.step_id.as_str().to_string(), path))
                        })
                        .collect(),
                    static_solve_methods: sequence
                        .steps
                        .iter()
                        .filter(|step| step.static_solve_path.is_some())
                        .map(|step| {
                            let run = &step.result.run;
                            let method = StaticSolveMethodSummary {
                                solver_method: run.solver_method,
                                direct_fallbacks: run.direct_fallbacks.clone(),
                            };
                            (step.step_id.as_str().to_string(), method)
                        })
                        .collect(),
                }
            }
            _ => Self::default(),
        }
    }
}

#[derive(Serialize)]
struct AssessmentSummary {
    run_status: runmat_runtime::analysis::RunStatus,
    numerically_acceptable: bool,
    assessments: Vec<runmat_runtime::analysis::assessment::PublishedStudyAssessment>,
    /// The study's diagnostics, such as a part that moves as one block.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    diagnostics: Vec<runmat_analysis_fea::diagnostics::FeaDiagnostic>,
}

#[derive(Serialize)]
pub(super) struct ThermalEnergyBalanceSummary {
    /// End of the time step the balance covers, in a study over time.
    #[serde(skip_serializing_if = "Option::is_none")]
    last_time_step_end_s: Option<f64>,
    applied_power_w: f64,
    boundary_loss_w: f64,
    storage_rate_w: f64,
    prescribed_boundary_power_w: f64,
    prescribed_heat_entering_w: f64,
    prescribed_heat_leaving_w: f64,
    residual_w: f64,
    relative_residual: f64,
}

impl ThermalEnergyBalanceSummary {
    fn new(
        balance: &runmat_analysis_fea::contracts::ThermalEnergyBalance,
        last_time_step_end_s: Option<f64>,
    ) -> Self {
        Self {
            last_time_step_end_s,
            applied_power_w: balance.applied_power_w.canonical_value(),
            boundary_loss_w: balance.boundary_loss_w.canonical_value(),
            storage_rate_w: balance.storage_rate_w.canonical_value(),
            prescribed_boundary_power_w: balance.prescribed_boundary_power_w.canonical_value(),
            prescribed_heat_entering_w: balance.prescribed_heat_flow.entering_w.canonical_value(),
            prescribed_heat_leaving_w: balance.prescribed_heat_flow.leaving_w.canonical_value(),
            residual_w: balance.residual_w.canonical_value(),
            relative_residual: balance.relative_residual,
        }
    }
}

/// A balance covers one solve: in a study over time its label says that this is the last time step.
fn balance_label(last_time_step_end_s: Option<f64>) -> &'static str {
    match last_time_step_end_s {
        Some(_) => "energy balance of the last time step:",
        None => "energy balance:",
    }
}

impl From<&AnalysisStudyRunData> for AssessmentSummary {
    fn from(publication: &AnalysisStudyRunData) -> Self {
        Self {
            run_status: publication.run_status,
            numerically_acceptable: publication.numerically_acceptable,
            assessments: publication.assessments.clone(),
            diagnostics: publication.diagnostics.clone(),
        }
    }
}

pub(super) fn local_summary(
    root_id: impl Into<String>,
    completed: &runmat_runtime::analysis::StructuralStudyResult,
    publication: &runmat_runtime::analysis::AnalysisStudyRunData,
) -> Result<LocalRunSummary> {
    Ok(LocalRunSummary {
        assessment_summary: publication.into(),
        solve_placement: SolvePlacementSummary::of(completed.numerical()),
        thermal_energy_balance: None,
        conjugate_energy_balance: None,
        impact: None,
        root_id: root_id.into(),
        procedure: numerical_kind(completed.numerical()),
        study_definition_digest: completed
            .definition_digest()
            .map_err(anyhow::Error::msg)?
            .to_string(),
        mesh_digest: stable_digest_hex(&completed.mesh().canonical_digest),
        nodes: completed.mesh().topology.nodes.len(),
        elements: completed.mesh().topology.volume_elements.len(),
        boundary_faces: completed.mesh().topology.boundary_faces.len(),
        step_run_ids: publication
            .steps
            .iter()
            .map(|step| step.run_id.clone())
            .collect(),
        definition_run_ids: Vec::new(),
        attempt_run_ids: Vec::new(),
        result_manifest_artifact_path: publication
            .result_manifest_artifact_path
            .clone()
            .ok_or_else(|| {
                anyhow::anyhow!("typed study publication omitted its result manifest")
            })?,
    })
}

pub(crate) fn print_fea_result(
    study_id: &str,
    completed: &runmat_execution_runner_native::CompletedFeaStudyResult,
    publication: &runmat_runtime::analysis::AnalysisStudyRunData,
    json: bool,
) -> Result<()> {
    print_completed_fea_result(study_id, completed, publication, json)
}

fn print_summary(
    study_id: &str,
    mut summary: LocalRunSummary,
    modes: Vec<StepModes>,
    load_balance: Vec<StepLoadBalance>,
    json: bool,
) -> Result<()> {
    summary.definition_run_ids = definition_run_ids(&summary.step_run_ids);
    summary.attempt_run_ids = summary
        .definition_run_ids
        .iter()
        .map(|definition| runmat_runtime::analysis::storage::run_attempts(definition))
        .collect::<Result<Vec<_>, _>>()
        .map_err(anyhow::Error::msg)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&PrintedRunSummary {
                summary,
                modes,
                load_balance,
            })?
        );
        return Ok(());
    }
    let styles = presentation::stdout();
    println!(
        "{} {}",
        styles.success("FEA run complete"),
        styles.identifier(study_id)
    );
    println!("  {} {}", styles.label("procedure:"), summary.procedure);
    println!(
        "  {} {}",
        styles.label("study definition:"),
        summary.study_definition_digest
    );
    println!("  {} {}", styles.label("mesh:"), summary.mesh_digest);
    println!(
        "  {} {}",
        styles.label("result runs:"),
        summary.step_run_ids.join(", ")
    );
    println!(
        "  {} {}",
        styles.label("result manifest:"),
        summary.result_manifest_artifact_path
    );
    println!(
        "  {} {} nodes, {} tetrahedra, {} boundary faces",
        styles.label("topology:"),
        summary.nodes,
        summary.elements,
        summary.boundary_faces
    );
    if let Some(impact) = &summary.impact {
        impact.print(&styles);
    }
    if let Some(balance) = &summary.thermal_energy_balance {
        println!(
            "  {} applied {:.6} W, boundary loss {:.6} W, storage {:.6} W, prescribed-temperature reaction {:.6} W, residual {:.3e} W (relative {:.3e})",
            styles.label(balance_label(balance.last_time_step_end_s)),
            balance.applied_power_w,
            balance.boundary_loss_w,
            balance.storage_rate_w,
            balance.prescribed_boundary_power_w,
            balance.residual_w,
            balance.relative_residual
        );
        println!(
            "  {} {:.6} W in, {:.6} W out",
            styles.label(match balance.last_time_step_end_s {
                Some(_) => "heat through prescribed temperatures in the last time step:",
                None => "heat through prescribed temperatures:",
            }),
            balance.prescribed_heat_entering_w,
            balance.prescribed_heat_leaving_w
        );
    }
    if let Some(balance) = &summary.conjugate_energy_balance {
        balance.print(&styles);
    }
    for step in &load_balance {
        print_load_balance(&styles, step);
    }
    for step in &modes {
        println!(
            "  {} {}",
            styles.label(format!("natural frequencies ({}):", step.step)),
            step.frequencies_hz
                .iter()
                .map(|hertz| format!("{hertz:.6} Hz"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    for diagnostic in &summary.assessment_summary.diagnostics {
        let label = match diagnostic.severity {
            FeaDiagnosticSeverity::Info => "note:",
            FeaDiagnosticSeverity::Warning | FeaDiagnosticSeverity::Error => "warning:",
        };
        println!("  {} {}", styles.label(label), diagnostic.message);
    }
    for assessment in &summary.assessment_summary.assessments {
        println!(
            "  {}: {:?}",
            assessment.definition.assessment_id, assessment.result.status
        );
        if let Some(line) = &assessment.summary_line {
            println!("    {line}");
        }
        if let Some(peak) = &assessment.unsettled_peak {
            println!("    warning: {}", peak.message);
        }
        if let Some(judged) = &assessment.judged_samples {
            println!("    {}", judged.message);
        }
        if let Some(reason) = &assessment.last_value_only {
            println!("    {reason}");
        }
        if let Some(reason) = &assessment.verdict_withheld {
            println!("    {reason}");
        }
        let explained =
            assessment.last_value_only.is_some() || assessment.verdict_withheld.is_some();
        if let Some(issue) = assessment.result.issue.filter(|_| !explained) {
            println!("    evidence: {issue:?}");
        }
        if let Some(diagnostic) = &assessment.function_execution_diagnostic {
            println!("    execution: {diagnostic}");
        }
    }
    Ok(())
}

fn print_load_balance(styles: &presentation::StreamStyles, step: &StepLoadBalance) {
    let vector =
        |value: [f64; 3]| format!("[{:.6e}, {:.6e}, {:.6e}] N", value[0], value[1], value[2]);
    for load in &step.balance.loads {
        let area = load
            .loaded_area_m2
            .map(|area| format!(", area {area:.6e} m^2"))
            .unwrap_or_default();
        println!(
            "  {} {} on `{}`: net {}, magnitude {:.6e} N{area}, {} faces, {} nodes",
            styles.label(format!("load {} ({}):", load.load_id, step.step)),
            load.kind,
            load.region_id.as_deref().unwrap_or("-"),
            vector(load.net_force_n),
            load.integrated_magnitude_n,
            load.face_count,
            load.node_count
        );
    }
    for support in &step.balance.supports {
        println!(
            "  {} reaction {}, {} faces, {} nodes",
            styles.label(format!(
                "support {} ({}):",
                support.constraint_id, step.step
            )),
            vector(support.reaction_force_n),
            support.face_count,
            support.node_count
        );
    }
    println!(
        "  {} applied {}, reactions {}, residual {} (relative {:.3e})",
        styles.label(format!("load balance ({}):", step.step)),
        vector(step.balance.applied_force_n),
        vector(step.balance.reaction_force_n),
        vector(step.balance.residual_force_n),
        step.balance.relative_residual
    );
}

pub(crate) fn print_fea_sweep_result(
    sweep_id: &str,
    case_ids: &[String],
    result: &super::remote::MaterializedFeaSweep,
    json: bool,
) -> Result<()> {
    if result.entries.len() != case_ids.len() {
        bail!("materialized FEA sweep differs from its submitted case count");
    }
    let cases = result
        .entries
        .iter()
        .zip(case_ids)
        .map(|(entry, case_id)| {
            if entry.study_index >= case_ids.len() || &case_ids[entry.study_index] != case_id {
                bail!("materialized FEA sweep changed its authored case order");
            }
            Ok(match &entry.terminal {
                super::remote::MaterializedFeaSweepTerminal::Succeeded(study) => {
                    serde_json::json!({
                        "case_id": case_id,
                        "status": "succeeded",
                        "result": completed_summary(case_id, &study.result, &study.publication)?,
                    })
                }
                super::remote::MaterializedFeaSweepTerminal::Failed(message) => serde_json::json!({
                    "case_id": case_id,
                    "status": "failed",
                    "message": message,
                }),
                super::remote::MaterializedFeaSweepTerminal::Cancelled => serde_json::json!({
                    "case_id": case_id,
                    "status": "cancelled",
                }),
                super::remote::MaterializedFeaSweepTerminal::Indeterminate(message) => {
                    serde_json::json!({
                        "case_id": case_id,
                        "status": "indeterminate",
                        "message": message,
                    })
                }
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let unsuccessful = result
        .entries
        .iter()
        .filter(|entry| {
            !matches!(
                entry.terminal,
                super::remote::MaterializedFeaSweepTerminal::Succeeded(_)
            )
        })
        .count();
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "sweep_id": sweep_id,
                "cases": cases,
            }))?
        );
        return sweep_outcome(sweep_id, case_ids, result);
    }
    let styles = presentation::stdout();
    let heading = if unsuccessful == 0 {
        styles.success("FEA sweep complete")
    } else {
        styles.error("FEA sweep finished with unsuccessful cases")
    };
    println!(
        "{} {} ({} cases)",
        heading,
        styles.identifier(sweep_id),
        cases.len()
    );
    for case in cases {
        let id = case["case_id"].as_str().unwrap_or("unknown");
        let status = case["status"].as_str().unwrap_or("unknown");
        match case.get("result") {
            Some(summary) => {
                println!(
                    "  {}: {} tetrahedra, {}",
                    id,
                    summary["elements"],
                    summary["procedure"].as_str().unwrap_or("unknown")
                );
                for diagnostic in summary["diagnostics"].as_array().into_iter().flatten() {
                    if let Some(message) = diagnostic["message"].as_str() {
                        println!("    {} {message}", styles.label("warning:"));
                    }
                }
            }
            None => match case["message"].as_str() {
                Some(message) => println!("  {id}: {status}: {message}"),
                None => println!("  {id}: {status}"),
            },
        }
    }
    sweep_outcome(sweep_id, case_ids, result)
}

/// The most unsuccessful cases whose reasons are printed; `--json` holds them all.
const PRINTED_CASE_REASONS: usize = 10;

const CANCELLED_CASE: &str = "cancelled";

/// The study a sweep runs, which its identifier names as `<study>.cases`.
fn swept_study(sweep_id: &str) -> &str {
    sweep_id.strip_suffix(".cases").unwrap_or(sweep_id)
}

/// Whether the sweep is a study without cases of its own, which some procedures run as one case
/// with the study's name.
fn is_unasked_case(sweep_id: &str, case_ids: &[String]) -> bool {
    matches!(case_ids, [case] if case == swept_study(sweep_id))
}

/// A sweep succeeds only when every case succeeds. The full per-case report is printed first;
/// any failed, cancelled or indeterminate case then fails the command (exit status 1), the same
/// convention `runmat test` uses for a run with failing tests.
fn sweep_outcome(
    sweep_id: &str,
    case_ids: &[String],
    result: &super::remote::MaterializedFeaSweep,
) -> Result<()> {
    use super::remote::MaterializedFeaSweepTerminal as Terminal;
    let mut only_failed = true;
    let mut reasons = Vec::new();
    for (entry, case_id) in result.entries.iter().zip(case_ids) {
        let reason = match &entry.terminal {
            Terminal::Succeeded(_) => continue,
            Terminal::Failed(message) => message.as_str(),
            Terminal::Cancelled => {
                only_failed = false;
                CANCELLED_CASE
            }
            Terminal::Indeterminate(message) => {
                only_failed = false;
                message.as_str()
            }
        };
        reasons.push((case_id, reason));
    }
    // Only the first reasons are printed, and a cancelled case explains nothing.
    reasons.sort_by_key(|(_, reason)| *reason == CANCELLED_CASE);
    let study = swept_study(sweep_id);
    match reasons.as_slice() {
        [] => return Ok(()),
        [(_, reason)] if is_unasked_case(sweep_id, case_ids) => bail!("{reason}"),
        _ => {}
    }
    let outcome = if only_failed {
        "failed"
    } else {
        "did not succeed"
    };
    let mut text = format!(
        "{} of {} cases of `{study}` {outcome}.",
        reasons.len(),
        case_ids.len()
    );
    for (case_id, reason) in reasons.iter().take(PRINTED_CASE_REASONS) {
        text.push_str(&format!("\n  {case_id}: {reason}"));
    }
    if reasons.len() > PRINTED_CASE_REASONS {
        text.push_str(&format!(
            "\n  … and {} more; `--json` lists every case.",
            reasons.len() - PRINTED_CASE_REASONS
        ));
    }
    bail!("{text}")
}

fn stable_digest_hex(digest: &runmat_meshing_core::StableDigest) -> String {
    digest.0.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn numerical_kind(
    result: &runmat_runtime::analysis::StructuralStudyNumericalResult,
) -> &'static str {
    use runmat_runtime::analysis::StructuralStudyNumericalResult;
    match result {
        StructuralStudyNumericalResult::ThermalPrestress { .. } => "thermal_prestress",
        StructuralStudyNumericalResult::LinearSequence(_) => "structural_linear_sequence",
        StructuralStudyNumericalResult::StructuralModal(_) => "structural_modal",
        StructuralStudyNumericalResult::StructuralModalTransient(_) => "structural_modal_transient",
        StructuralStudyNumericalResult::StructuralModalFrequency(_) => "structural_modal_frequency",
        StructuralStudyNumericalResult::StructuralModalResponseSpectrum(_) => {
            "structural_modal_response_spectrum"
        }
        StructuralStudyNumericalResult::StructuralRandomResponse(_) => "structural_random_response",
        StructuralStudyNumericalResult::StructuralBuckling(_) => "structural_buckling",
        StructuralStudyNumericalResult::StructuralPrestressedModal(_) => {
            "structural_prestressed_modal"
        }
        StructuralStudyNumericalResult::StructuralPrestressedFrequency(_) => {
            "structural_prestressed_frequency"
        }
        StructuralStudyNumericalResult::StructuralTransient(_) => "structural_transient",
        StructuralStudyNumericalResult::StructuralFrequency(_) => "structural_frequency",
    }
}

#[cfg(test)]
mod tests {
    use super::super::remote::{
        MaterializedFeaSweep, MaterializedFeaSweepEntry, MaterializedFeaSweepTerminal,
    };

    fn sweep(terminals: Vec<MaterializedFeaSweepTerminal>) -> MaterializedFeaSweep {
        MaterializedFeaSweep {
            entries: terminals
                .into_iter()
                .enumerate()
                .map(|(study_index, terminal)| MaterializedFeaSweepEntry {
                    study_index,
                    terminal,
                })
                .collect(),
        }
    }

    #[test]
    fn sweep_with_any_unsuccessful_case_fails_the_command() {
        let case_ids = vec!["a".to_string(), "b".to_string()];
        for json in [false, true] {
            let all_failed = sweep(vec![
                MaterializedFeaSweepTerminal::Failed("solver diverged".into()),
                MaterializedFeaSweepTerminal::Failed("solver diverged".into()),
            ]);
            let error = super::print_fea_sweep_result("s", &case_ids, &all_failed, json)
                .expect_err("a sweep whose cases all failed must fail the command");
            assert_eq!(
                error.to_string(),
                "2 of 2 cases of `s` failed.\n  a: solver diverged\n  b: solver diverged"
            );
            let partial = sweep(vec![
                MaterializedFeaSweepTerminal::Cancelled,
                MaterializedFeaSweepTerminal::Indeterminate("lost worker".into()),
            ]);
            let error = super::print_fea_sweep_result("s.cases", &case_ids, &partial, json)
                .expect_err("cancelled and lost cases fail the command");
            assert_eq!(
                error.to_string(),
                "2 of 2 cases of `s` did not succeed.\n  b: lost worker\n  a: cancelled"
            );
        }
        assert!(super::sweep_outcome("s.cases", &[], &sweep(Vec::new())).is_ok());
    }

    #[test]
    fn a_study_run_as_one_case_fails_with_its_reason_alone() {
        let failed = sweep(vec![MaterializedFeaSweepTerminal::Failed(
            "the reason".into(),
        )]);
        for json in [false, true] {
            let error = super::print_fea_sweep_result("q.cases", &["q".to_string()], &failed, json)
                .unwrap_err();
            assert_eq!(error.to_string(), "the reason");
            let error =
                super::print_fea_sweep_result("q.cases", &["pulse".to_string()], &failed, json)
                    .unwrap_err();
            assert_eq!(
                error.to_string(),
                "1 of 1 cases of `q` failed.\n  pulse: the reason"
            );
        }
    }

    #[test]
    fn a_failed_case_is_named_before_the_cancelled_ones() {
        let case_ids = (1..=12).map(|n| format!("c{n}")).collect::<Vec<_>>();
        let mut terminals = (0..12)
            .map(|_| MaterializedFeaSweepTerminal::Cancelled)
            .collect::<Vec<_>>();
        terminals[11] = MaterializedFeaSweepTerminal::Failed("the reason".into());
        let error = super::sweep_outcome("q.cases", &case_ids, &sweep(terminals))
            .unwrap_err()
            .to_string();
        assert_eq!(error.lines().nth(1), Some("  c12: the reason"), "{error}");
        assert_eq!(error.lines().nth(2), Some("  c1: cancelled"), "{error}");
    }

    #[test]
    fn at_most_ten_case_reasons_are_printed() {
        let failed = |count: usize| {
            let case_ids = (1..=count).map(|n| format!("c{n}")).collect::<Vec<_>>();
            let result = sweep(
                (0..count)
                    .map(|_| MaterializedFeaSweepTerminal::Failed("the reason".into()))
                    .collect(),
            );
            super::sweep_outcome("q.cases", &case_ids, &result)
                .unwrap_err()
                .to_string()
        };
        let ten = failed(10);
        assert_eq!(ten.lines().count(), 11);
        assert!(ten.ends_with("\n  c10: the reason"), "{ten}");
        let fifteen = failed(15);
        assert_eq!(fifteen.lines().count(), 12);
        assert!(
            fifteen.ends_with("\n  c10: the reason\n  … and 5 more; `--json` lists every case."),
            "{fifteen}"
        );
    }

    #[test]
    fn static_solve_paths_stay_strings_beside_the_methods_that_solved() {
        use runmat_analysis_fea::{
            planning::resource::StaticSolvePath, DirectSolveFallback, IterativeSolveStall,
            SolverMethod, SolverPreconditioner,
        };
        let fallback = DirectSolveFallback {
            abandoned_method: SolverMethod::AssembledPcg,
            abandoned_preconditioner: SolverPreconditioner::Amg,
            stall: IterativeSolveStall::Stagnated,
        };
        let step = |id: &str, path, solver_method, direct_fallbacks| {
            let method = super::StaticSolveMethodSummary {
                solver_method,
                direct_fallbacks,
            };
            ((id.to_string(), path), (id.to_string(), method))
        };
        let multigrid = StaticSolvePath::ElasticRigidityMultigrid;
        let cholesky = SolverMethod::SparseDirectCholesky;
        let (static_solve_paths, static_solve_methods) = [
            step("converged", multigrid, SolverMethod::AssembledPcg, vec![]),
            step("fell_back", multigrid, cholesky, vec![fallback]),
        ]
        .into_iter()
        .unzip();
        let summary = super::SolvePlacementSummary {
            effective_memory_ceiling_bytes: None,
            static_solve_paths,
            static_solve_methods,
        };
        assert_eq!(
            serde_json::to_value(&summary).unwrap(),
            serde_json::json!({
                "static_solve_paths": {
                    "converged": "elastic_rigidity_multigrid",
                    "fell_back": "elastic_rigidity_multigrid",
                },
                "static_solve_methods": {
                    "converged": { "solver_method": "assembled_pcg" },
                    "fell_back": {
                        "solver_method": "sparse_direct_cholesky",
                        "direct_fallbacks": [{
                            "abandoned_method": "assembled_pcg",
                            "abandoned_preconditioner": "amg",
                            "stall": "FEA_SOLVER_STAGNATED",
                        }],
                    },
                },
            })
        );
    }
}
