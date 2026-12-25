//! Native artifact production for documentation examples. Uses the admitted public
//! execution route and original persisted fields; playback never reruns this work.
use anyhow::{anyhow, bail, Context, Result};
use runmat_runtime::analysis::{
    AnalysisResultsData, AnalysisStudyRunData, AnalysisStudyStepRunData, FeaRootSelector,
    ResolvedFeaRoot,
};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub(super) mod render;
pub(super) mod verify;
mod views;

/// One captured analysis step: its run, the study publication it belongs to and its original
/// results. A study whose execution publishes several cases (electrothermal conduction and
/// heat, one harmonic case per frequency) captures one run per selected case.
#[derive(Serialize, Deserialize, PartialEq)]
struct CapturedRun {
    /// The execution case, when the study publishes several.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    case: Option<String>,
    /// The captured analysis step (the final step unless one was selected).
    step: String,
    run_id: String,
    publication: AnalysisStudyRunData,
    results: AnalysisResultsData,
}

#[derive(Serialize)]
struct Snapshot<'a> {
    schema_version: u16,
    /// The study's display of each field output (`display <output> { … }` or the unit the study
    /// writes that quantity in): legends are written in it. A render of this snapshot reuses it.
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    displays: &'a [runmat_analysis_core::AuthoredOutputDisplay],
    /// The primary run (the first captured case), at the top level.
    #[serde(flatten)]
    primary: &'a CapturedRun,
    views: Vec<views::View>,
    /// The other captured runs; each view names its run.
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    runs: &'a [CapturedRun],
}

/// The format of a snapshot file.
const SNAPSHOT_SCHEMA_VERSION: u16 = 1;

/// Refuses a snapshot file that a later version wrote, before anything else of it is read.
fn refuse_newer_snapshot(bytes: &[u8]) -> Result<()> {
    if runmat_runtime::analysis::storage::saved_by_a_newer_version(bytes, SNAPSHOT_SCHEMA_VERSION) {
        bail!(runmat_runtime::analysis::storage::SAVED_BY_A_NEWER_VERSION);
    }
    Ok(())
}

fn step_list<'a>(ids: impl Iterator<Item = &'a str>) -> String {
    ids.collect::<Vec<_>>().join(", ")
}

/// The published step a snapshot captures: the named step, or the final step.
fn captured_step<'a>(
    publication: &'a AnalysisStudyRunData,
    step: Option<&str>,
) -> Result<Option<&'a AnalysisStudyStepRunData>> {
    let mut published = publication.steps.iter();
    Ok(match step {
        Some(id) => published.find(|candidate| candidate.procedure_step.step_id.as_str() == id),
        None => Some(
            published
                .max_by_key(|candidate| candidate.ordinal)
                .ok_or_else(|| anyhow!("snapshot has no step"))?,
        ),
    })
}

/// The step's original result metadata as the public results query returns it: descriptors,
/// summary, diagnostics and provenance. Field values, mode bases and histories stay in their
/// paged artifacts, so the metadata stays small at any mesh size; views read values page by
/// page.
fn step_results(run_id: &str) -> Result<AnalysisResultsData> {
    Ok(runmat_runtime::analysis::analysis_results_by_run_id_op(
        run_id,
        runmat_runtime::analysis::AnalysisResultsQuery::metadata_only(),
        runmat_runtime::operations::OperationContext::new(None, None),
    )
    .map_err(|error| anyhow!("{}: {}", error.error_code, error.message))?
    .data)
}

/// Gives saved field descriptors the units a query returns today. A unit is derived from the
/// field, or for a reduced output from the study's definition of it, so a snapshot an earlier
/// version wrote can hold another unit, or none.
fn restate_units(
    run_id: &str,
    publication: &AnalysisStudyRunData,
    results: &mut AnalysisResultsData,
) {
    let step = publication
        .steps
        .iter()
        .find(|step| step.run_id == run_id)
        .map(|step| &step.procedure_step);
    for field in &mut results.field_descriptors {
        field.unit =
            runmat_analysis_fea::field_unit(&field.layout, &field.field_id).or_else(|| {
                let step = step?;
                runmat_analysis_fea::output_unit(
                    step.procedure,
                    step.observations.iter().filter_map(|output| output.spec()),
                    &field.field_id,
                )
            });
    }
}

fn selects_case(case_id: &str, selected: Option<&str>) -> bool {
    selected.is_none_or(|selected| {
        case_id == selected
            || case_id
                .strip_prefix(selected)
                .is_some_and(|rest| rest.starts_with('/'))
    })
}

/// Views of the captured runs (the named ones, or every view the runs offer), written beside
/// `output`, then the snapshot metadata.
async fn write_snapshot(
    runs: &[CapturedRun],
    selected: &[String],
    output: &Path,
    presentation: &views::Presentation,
    displays: &[runmat_analysis_core::AuthoredOutputDisplay],
    outputs: &views::OutputNames,
    assessed_outputs: &[runmat_analysis_core::AssessedOutput],
) -> Result<()> {
    let (primary, others) = runs
        .split_first()
        .ok_or_else(|| anyhow!("snapshot captured no run"))?;
    let parent = output
        .parent()
        .context("snapshot output requires a parent directory")?;
    std::fs::create_dir_all(parent)?;
    // The run fields each run's assessments read: a view of an assessed quantity draws them.
    let assessed = runs
        .iter()
        .map(|run| {
            let mut ids: Vec<String> = Vec::new();
            for assessment in &run.publication.assessments {
                let read = assessment
                    .evidence
                    .as_ref()
                    .and_then(|evidence| evidence.source_field_id.as_ref())
                    .filter(|_| assessment.run_id.as_deref() == Some(run.run_id.as_str()))
                    .map(|id| runmat_runtime::analysis::shown_field_id(id).into_owned());
                if let Some(id) = read.filter(|id| !ids.contains(id)) {
                    ids.push(id);
                }
            }
            (run.run_id.clone(), ids)
        })
        .collect();
    let profile = views::CaptureProfile::from_runs(
        &runs
            .iter()
            .map(|run| (run.run_id.as_str(), &run.results))
            .collect::<Vec<_>>(),
        &assessed,
    )?
    .select(selected)?;
    let views = views::capture(
        parent,
        profile,
        |run_id| {
            runs.iter()
                .find(|run| run.run_id == run_id)
                .and_then(|run| run.publication.solver_mesh_artifact_path.clone())
        },
        presentation,
        &views::LegendTerms {
            displays: displays.to_vec(),
            assessments: runs
                .iter()
                .map(|run| (run.run_id.clone(), run.publication.assessments.clone()))
                .collect(),
            regions: runs
                .iter()
                .map(|run| (run.run_id.clone(), run.publication.regions.clone()))
                .collect(),
            locations: runs
                .iter()
                .map(|run| {
                    let locations = run
                        .results
                        .field_descriptors
                        .iter()
                        .map(|field| (field.field_id.clone(), field.location))
                        .collect();
                    (run.run_id.clone(), locations)
                })
                .collect(),
            fields: runs
                .iter()
                .map(|run| {
                    let fields = &run.results.field_descriptors;
                    let fields = fields
                        .iter()
                        .map(|field| (field.field_id.clone(), field.clone()))
                        .collect();
                    (run.run_id.clone(), fields)
                })
                .collect(),
            assessed: assessed_outputs.to_vec(),
        },
        outputs,
    )
    .await?;
    std::fs::write(
        output,
        serde_json::to_vec_pretty(&Snapshot {
            schema_version: SNAPSHOT_SCHEMA_VERSION,
            displays,
            primary,
            views,
            runs: others,
        })?,
    )?;
    println!("{}", output.display());
    Ok(())
}

pub(super) async fn capture(
    source: &super::source::NativeCheckedFeaSource,
    root: ResolvedFeaRoot,
    step: Option<&str>,
    case: Option<&str>,
    selected_views: &[String],
    output: &Path,
    presentation: &crate::cli::SnapshotPresentationArgs,
) -> Result<()> {
    // Load context geometry and check the options before solving anything.
    let presentation = views::Presentation::from_args(presentation)?;
    let ResolvedFeaRoot::Study(study) = root else {
        bail!("snapshot requires one study");
    };
    let steps = &study.study.sequence.steps;
    if steps.is_empty() {
        bail!("snapshot requires at least one analysis step");
    }
    // Refuse an unknown step before solving anything.
    if let Some(id) = step {
        if !steps.iter().any(|declared| declared.step_id.as_str() == id) {
            bail!(
                "study has no analysis step '{id}'; steps: {}",
                step_list(steps.iter().map(|declared| declared.step_id.as_str()))
            );
        }
    }
    let result = runmat_execution_runner_native::execute_checked_fea_locally(
        &source.session_source,
        runmat_execution_runner_native::LocalFeaExecutionOptions {
            root: Some(FeaRootSelector::Study {
                id: study.study.study_id,
            }),
            ..Default::default()
        },
    )
    .await
    .map_err(anyhow::Error::msg)?;
    log::info!(
        "snapshot solve finished; peak resident {}",
        views::peak_resident_memory()
    );
    let completed = match result {
        runmat_execution_runner_native::LocalFeaExecution::Study(completed) => {
            vec![(None, completed.publication)]
        }
        runmat_execution_runner_native::LocalFeaExecution::Sweep { cases, .. } => cases
            .into_iter()
            .map(|case| match case.outcome {
                Ok(completed) => Ok((Some(case.case_id), completed.publication)),
                Err(message) => Err(anyhow!("case '{}' failed: {message}", case.case_id)),
            })
            .collect::<Result<Vec<_>>>()?,
    };
    let case_ids = completed
        .iter()
        .filter_map(|(case, _)| case.as_deref())
        .collect::<Vec<_>>()
        .join(", ");
    let mut runs = Vec::new();
    for (case_id, publication) in &completed {
        if !selects_case(case_id.as_deref().unwrap_or_default(), case) {
            continue;
        }
        if !publication.numerically_acceptable {
            bail!(
                "snapshot execution did not produce an acceptable numerical result{}",
                case_id
                    .as_deref()
                    .map(|case| format!(" in case '{case}'"))
                    .unwrap_or_default()
            );
        }
        // A case that does not run the selected step contributes nothing to its figure.
        let Some(captured) = captured_step(publication, step)? else {
            continue;
        };
        runs.push(CapturedRun {
            case: case_id.clone(),
            step: captured.procedure_step.step_id.as_str().to_string(),
            run_id: captured.run_id.clone(),
            publication: publication.clone(),
            results: step_results(&captured.run_id)?,
        });
    }
    if runs.is_empty() {
        bail!("no executed case matches the selection; cases: {case_ids}");
    }
    drop(completed);
    log::info!(
        "snapshot result metadata read; peak resident {}",
        views::peak_resident_memory()
    );
    let parent = output
        .parent()
        .context("snapshot output requires a parent directory")?;
    std::fs::create_dir_all(parent)?;
    let (primary, others) = runs.split_first().expect("runs are not empty");
    // Preserve the original accepted numerical checkpoint before expensive scene
    // export. The coordinator keeps failed projects diagnostic-only; this file
    // cannot make an incomplete figure capture publishable.
    let accepted_checkpoint = parent.join("accepted-solve.json");
    std::fs::write(
        &accepted_checkpoint,
        serde_json::to_vec_pretty(&Snapshot {
            schema_version: SNAPSHOT_SCHEMA_VERSION,
            displays: &study.study.displays,
            primary,
            views: Vec::new(),
            runs: others,
        })?,
    )?;
    let outputs = views::OutputNames::authored(
        &study.study.outputs,
        runs.iter()
            .map(|run| (run.run_id.as_str(), run.step.as_str())),
    );
    let assessed_outputs: Vec<_> = study
        .study
        .outputs
        .iter()
        .filter_map(|output| {
            runmat_analysis_core::assessed_output(&study.study.outputs, &output.output_id)
        })
        .collect();
    write_snapshot(
        &runs,
        selected_views,
        output,
        &presentation,
        &study.study.displays,
        &outputs,
        &assessed_outputs,
    )
    .await?;
    std::fs::remove_file(accepted_checkpoint)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    #[derive(Parser)]
    struct Redraw {
        #[command(flatten)]
        presentation: crate::cli::SnapshotPresentationArgs,
    }

    /// What a redraw and a field check answer for a snapshot file that holds `document`.
    fn refusals(document: &str) -> [String; 2] {
        let folder = tempfile::tempdir().unwrap();
        let input = folder.path().join("snapshot.json");
        let output = folder.path().join("out.json");
        std::fs::write(&input, document).unwrap();
        let presentation = Redraw::parse_from(["redraw"]).presentation;
        let redraw = tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(super::render::render_saved(
                &input,
                &output,
                &[],
                &presentation,
            ));
        [
            redraw.unwrap_err().to_string(),
            super::verify::verify_saved_fields(&input, &output)
                .unwrap_err()
                .to_string(),
        ]
    }

    #[test]
    fn a_snapshot_file_of_a_later_format_asks_for_an_update() {
        let newer = "A newer version of RunMat saved this result. Update RunMat to open it.";
        assert_eq!(refusals(r#"{"schema_version":2,"later":{}}"#), [newer; 2]);
        for damaged in [
            r#"{"schema_version":0}"#,
            r#"{"schema_version":1}"#,
            r#"{"schema_version":"2"}"#,
            r#"{}"#,
            "",
        ] {
            for refusal in refusals(damaged) {
                assert!(!refusal.contains("newer version"), "{damaged}: {refusal}");
            }
        }
    }
}
