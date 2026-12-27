//! A study that requires accuracy evidence its solver has none of runs, keeps its values and is
//! marked indeterminate wherever its status is read.
use runmat_analysis_core::{
    AccuracyCriterion, AccuracyTarget, AccuracyTolerance, ErrorContributionKind,
    RequiredAccuracyEvidence, UnavailableEvidencePolicy,
};

use super::*;

fn mesh_criterion(mandatory: bool) -> AccuracyCriterion {
    AccuracyCriterion {
        criterion_id: "mesh".into(),
        target: AccuracyTarget::NumericalResult,
        contribution: ErrorContributionKind::SpatialDiscretization,
        tolerance: AccuracyTolerance::Relative(0.01),
        evidence: RequiredAccuracyEvidence::ConvergenceStudy,
        mandatory,
    }
}

struct Ran {
    study: AnalysisStudyRunData,
    record: AnalysisRunResult,
    results: AnalysisResultsData,
}

fn run(label: &str, author: impl FnOnce(&mut runmat_analysis_core::AccuracyPlan)) -> Ran {
    storage::reset_artifact_store_for_tests();
    let root = temp_artifact_root(label);
    let _ = fs::remove_dir_all(&root);
    let _runtime_guard = scoped_study_artifact_root(&root);
    let mut spec = sample_linear_static_study_spec();
    let plan = &mut spec.model.sequence.steps[0].accuracy;
    plan.accuracy_plan_id.0 = "demand".into();
    author(plan);
    let (mesh_root, mesh_path) = write_ready_minimal_analysis_mesh_artifact(label);
    spec.solver_mesh_artifact_path = Some(mesh_path.display().to_string());
    let study = analysis_run_study_op(&spec, OperationContext::new(None, None))
        .expect("the study runs")
        .data;
    let run_id = study.steps[0].run_id.clone();
    let record = storage::load_run_result(&run_id)
        .expect("the saved run is readable")
        .expect("the run is saved");
    let results = analysis_results_by_run_id_op(
        &run_id,
        AnalysisResultsQuery::default(),
        OperationContext::new(None, None),
    )
    .expect("results of the run are readable")
    .data;
    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&mesh_root);
    Ran {
        study,
        record,
        results,
    }
}

fn values(ran: &Ran) -> Vec<Option<Vec<f64>>> {
    ran.record
        .run
        .fields
        .iter()
        .map(|field| field.as_host_f64().map(<[f64]>::to_vec))
        .collect()
}

#[test]
fn a_required_mesh_proof_marks_the_result_indeterminate_and_keeps_its_values() {
    let _guard = analysis_test_guard();
    let plain = run("accuracy-plain", |_| {});
    assert_eq!(plain.study.result_quality, QualityGate::Pass);
    assert!(plain.study.numerically_acceptable);

    for policy in [
        UnavailableEvidencePolicy::MarkIndeterminate,
        UnavailableEvidencePolicy::Fail,
    ] {
        let marked = run("accuracy-marked", |plan| {
            plan.unavailable_evidence = policy;
            plan.criteria.push(mesh_criterion(true));
        });
        let reason = QualityReason {
            code: QualityReasonCode::AccuracyEvidenceIndeterminate,
            detail: "RunMat can't prove that the mesh error is below the limit that `demand` \
                     asks for (`mesh`), so the result is marked as indeterminate. Compare runs \
                     with finer meshes."
                .into(),
        };
        let study = &marked.study;
        assert_eq!(study.run_status, RunStatus::Degraded, "{policy:?}");
        assert_eq!(study.result_quality, QualityGate::Warn);
        assert_eq!(study.solver_convergence, QualityGate::Pass);
        assert!(!study.numerically_acceptable);
        let step = &study.steps[0];
        assert_eq!(step.run_status, RunStatus::Degraded);
        assert_eq!(step.result_quality, QualityGate::Warn);
        assert!(!step.numerically_acceptable);
        assert_eq!(step.quality_reasons, std::slice::from_ref(&reason));

        let record = &marked.record;
        assert_eq!(record.run_status, RunStatus::Degraded);
        assert_eq!(record.result_quality, QualityGate::Warn);
        assert!(!record.numerically_acceptable);
        assert_eq!(record.quality_reasons, std::slice::from_ref(&reason));
        assert_eq!(marked.results.run_status, RunStatus::Degraded);

        assert_eq!(values(&marked), values(&plain));
    }
}

#[test]
fn an_optional_mesh_criterion_changes_no_status() {
    let _guard = analysis_test_guard();
    let ran = run("accuracy-optional", |plan| {
        plan.criteria.push(mesh_criterion(false));
    });
    assert_eq!(ran.study.run_status, RunStatus::Completed);
    assert_eq!(ran.study.result_quality, QualityGate::Pass);
    assert!(ran.study.numerically_acceptable);
    assert!(ran.study.steps[0].quality_reasons.is_empty());
    assert_eq!(ran.record.run_status, RunStatus::Completed);
}
