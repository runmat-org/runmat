//! The document a host gets for a finished study lists the warnings stored with its run, in the
//! form of `runmat check`.
use super::*;
use runmat_analysis_fea::diagnostics::{FeaDiagnostic, FeaDiagnosticSeverity};

fn entry(code: &str, severity: FeaDiagnosticSeverity, message: &str) -> FeaDiagnostic {
    FeaDiagnostic {
        code: code.into(),
        severity,
        message: message.into(),
    }
}

#[test]
fn a_document_lists_the_stored_warnings_of_its_run_as_the_check_writes_them() {
    use FeaDiagnosticSeverity::{Info, Warning};
    let _guard = analysis_test_guard();
    storage::reset_artifact_store_for_tests();
    let root = temp_artifact_root("document-diagnostics");
    let _ = fs::remove_dir_all(&root);
    let _runtime_guard = scoped_study_artifact_root(&root);
    let mut spec = sample_linear_static_study_spec();
    let (mesh_root, mesh_path) =
        write_ready_minimal_analysis_mesh_artifact("document-diagnostics-mesh");
    spec.solver_mesh_artifact_path = Some(mesh_path.display().to_string());
    let mut run = analysis_run_study_op(&spec, OperationContext::new(None, None))
        .expect("study run should succeed")
        .data;
    let document = |run: &AnalysisStudyRunData| {
        analysis_document_study_result("study.fea".into(), run.clone(), Vec::new())
    };

    // Without a warning the document has the empty list, and nothing else in it depends on it.
    run.diagnostics.clear();
    let without = document(&run).unwrap();
    assert!(without.diagnostics.is_empty());
    let text = serde_json::to_string(&without).unwrap();
    assert!(text.contains("\"diagnostics\":[],\"progressEvents\":[]"));

    let large = runmat_analysis_fea::LARGE_MOVEMENT_CODE;
    run.diagnostics = vec![
        entry("FEA_NOTE", Info, "Only information."),
        entry(
            "FEA_SOLVER_FALLBACK_DIRECT",
            Warning,
            "Shown while solving.",
        ),
        entry(large, Warning, "The movement is large."),
        entry(large, Warning, "The movement is large."),
        entry("FEA_BEAM_STRESS_UNDETERMINED", Warning, "Output `s`: no."),
    ];
    let with = document(&run).unwrap();
    let id = &run.study_id;
    assert_eq!(
        with.diagnostics,
        [
            serde_json::json!({
                "code": large,
                "severity": "Warning",
                "message": format!("study `{id}`: The movement is large."),
            }),
            serde_json::json!({
                "code": "FEA_BEAM_STRESS_UNDETERMINED",
                "severity": "Warning",
                "message": format!("study `{id}`: Output `s`: no."),
            }),
        ]
    );
    // The stored run is handed on as it is.
    assert_eq!(with.run, serde_json::to_value(&run).unwrap());
    let same = AnalysisDocumentRunResult {
        run: without.run.clone(),
        diagnostics: Vec::new(),
        ..with
    };
    assert_eq!(serde_json::to_string(&same).unwrap(), text);

    // A result that can't be read fails with its own cause, whatever warnings the run has.
    let mut broken = run.clone();
    broken.steps[0].run_id = "run_missing".into();
    let cause = document(&broken).unwrap_err();
    broken.diagnostics.clear();
    assert_eq!(document(&broken).unwrap_err(), cause);
    assert!(!cause.contains("movement"), "{cause}");

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&mesh_root);
}
