//! One result projection for native and browser document execution.
use super::*;

pub fn analysis_document_study_result(
    path: String,
    run: AnalysisStudyRunData,
    progress_events: Vec<FeaProgressEvent>,
) -> Result<AnalysisDocumentRunResult, String> {
    // Every step's results come from one snapshot of the result store.
    let step_results = storage::with_result_reads(|| {
        run.steps
            .iter()
            .map(|step| {
                analysis_results_by_run_id_op(
                    &step.run_id,
                    AnalysisResultsQuery::metadata_only(),
                    crate::operations::OperationContext::new(None, None),
                )
                .map(|result| {
                    let mut data = result.data;
                    // The field behind the study's verdict comes first, ahead of declared outputs.
                    operations::move_fields_first(
                        &mut data.field_descriptors,
                        &operations::assessed_source_field_ids(&run.assessments, &step.run_id),
                        |descriptor| descriptor.field_id.as_str(),
                    );
                    (step, data)
                })
                .map_err(|error| error.message)
            })
            .collect::<Result<Vec<_>, _>>()
    })
    .map_err(|error| error.to_string())??;
    let field_bindings = project_study_field_bindings(&step_results);
    let (results, result_summary) = project_study_result_views(&step_results)?;
    let diagnostics = document_diagnostics(&run)?;
    Ok(AnalysisDocumentRunResult {
        assessments: run.assessments.clone(),
        case_assessments: None,
        path,
        document_kind: AnalysisDocumentKind::Study,
        run: serde_json::to_value(run).map_err(|e| e.to_string())?,
        results,
        field_bindings,
        result_summary,
        figure_handles: Vec::new(),
        artifact_manifest: None,
        diagnostics,
        progress_events,
    })
}

/// The warnings stored with the run, in the form of `runmat check`: a host lists both together and
/// drops an entry only if code, severity and message are equal. Information is left out, because
/// hosts take the first entry as what needs attention. The solver's own codes are left out too:
/// they reach the host as progress events while it solves.
fn document_diagnostics(run: &AnalysisStudyRunData) -> Result<Vec<serde_json::Value>, String> {
    use runmat_analysis_fea::diagnostics::FeaDiagnosticSeverity as Stored;
    use runmat_analysis_language::FeaDiagnosticSeverity as Checked;
    let mut entries = Vec::new();
    for diagnostic in &run.diagnostics {
        let severity = match diagnostic.severity {
            Stored::Error => Checked::Error,
            Stored::Warning => Checked::Warning,
            Stored::Info => continue,
        };
        if diagnostic.code.starts_with("FEA_SOLVER_") {
            continue;
        }
        let severity = serde_json::to_value(severity).map_err(|error| error.to_string())?;
        let entry = serde_json::json!({
            "code": diagnostic.code,
            "severity": severity,
            "message": source::root_message("study", &run.study_id, &diagnostic.message),
        });
        if !entries.contains(&entry) {
            entries.push(entry);
        }
    }
    Ok(entries)
}

#[doc(hidden)]
pub fn project_study_field_bindings(
    step_results: &[(&AnalysisStudyStepRunData, AnalysisResultsData)],
) -> Vec<AnalysisFieldBinding> {
    step_results
        .iter()
        .flat_map(|(step, results)| {
            results
                .field_descriptors
                .iter()
                .map(move |descriptor| AnalysisFieldBinding {
                    step_id: step.procedure_step.step_id.clone(),
                    run_id: step.run_id.clone(),
                    descriptor: descriptor.clone(),
                    render_topology: step.render_topology,
                })
        })
        .collect()
}
#[doc(hidden)]
pub fn project_study_result_views(
    step_results: &[(&AnalysisStudyStepRunData, AnalysisResultsData)],
) -> Result<(Option<serde_json::Value>, Option<serde_json::Value>), String> {
    match step_results {
        [] => Ok((None, None)),
        [(_, results)] => Ok((
            Some(serde_json::to_value(results).map_err(|e| e.to_string())?),
            Some(serde_json::to_value(&results.summary).map_err(|e| e.to_string())?),
        )),
        steps => Ok((
            Some(
                serde_json::json!({"steps":steps.iter().map(|(step,results)|serde_json::json!({"stepId":step.procedure_step.step_id,"runId":step.run_id,"results":results})).collect::<Vec<_>>()}),
            ),
            Some(
                serde_json::json!({"steps":steps.iter().map(|(step,results)|serde_json::json!({"stepId":step.procedure_step.step_id,"runId":step.run_id,"summary":results.summary})).collect::<Vec<_>>()}),
            ),
        )),
    }
}
