//! A saved study is checked against changed limits within the memory this process may use,
//! whatever the size of its files.
use super::*;
use crate::analysis::assessment::{
    reassess_saved_study, AssessmentEvaluationError, AssessmentEvaluationLimits,
    PublishedStudyReassessment,
};
use crate::analysis::storage::{
    set_artifact_store_for_tests, AnalysisPublicationBuilder, FilesystemAnalysisArtifactStore,
    SavedContent,
};
use runmat_analysis_core::{AssessmentQuantity, AssessmentRule, AuthoredAssessment};
use runmat_analysis_fea::diagnostics::{FeaDiagnostic, FeaDiagnosticSeverity};

const MEASURED_METERS: f64 = 0.000_512_345_678_901_234_5;
/// Larger than 64 MiB, in texts within the storage format's length for one text.
const LARGE_TEXTS: usize = 1_200;
const TEXT_BYTES: usize = 60_000;

/// The texts that make a saved file of the wanted size.
fn texts(count: usize) -> impl Iterator<Item = String> {
    (0..count).map(|ordinal| format!("{ordinal:0width$}", width = TEXT_BYTES))
}

struct Saved {
    definition: Digest,
    manifest: std::path::PathBuf,
    run_record: std::path::PathBuf,
    criterion: AuthoredAssessment,
}

/// Save one study under `root`: its study record carries `study_texts` texts and its run record
/// `run_texts` texts and `run_notes` short notes beside one measured output.
fn save(root: &std::path::Path, study_texts: usize, run_texts: usize, run_notes: usize) -> Saved {
    let store = Arc::new(FilesystemAnalysisArtifactStore::new(root.to_path_buf()));
    set_artifact_store_for_tests(store.clone());
    let (mut publication, _) = fixture();
    let (compiled, _, criterion) = crate::analysis::assessment::tests::fixture();
    let definition = compiled.definition_digest().unwrap();
    let mut run = crate::analysis::analysis_run_linear_static_with_options(
        &crate::analysis::tests::sample_model(),
        runmat_analysis_fea::ComputeBackend::Cpu,
        Default::default(),
        crate::operations::OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    run.run_id = "immutable-run".into();
    run.observation_scalars = vec![
        runmat_analysis_fea::results::assessment::ScalarObservationEvidence {
            observation_id: runmat_analysis_core::ObservationId(criterion.output_id.clone()),
            value: MEASURED_METERS,
            source_identity: Digest::sha256(b"measured"),
            sample: None,
            entity: None,
            source_field_id: None,
            recovery_difference: None,
        },
    ];
    run.run.diagnostics.extend(
        texts(run_texts)
            .chain((0..run_notes).map(|_| String::new()))
            .map(|message| FeaDiagnostic {
                code: "TEST_NOTE".into(),
                severity: FeaDiagnosticSeverity::Info,
                message,
            }),
    );
    // The saved step is the one the checked output reads, with an accepted solution.
    run.numerically_acceptable = true;
    let step = &mut publication.completion.published.data.steps[0];
    step.procedure_step = compiled.model.sequence.steps[0].clone();
    step.execution.step_id = step.procedure_step.step_id.clone();
    step.numerically_acceptable = true;
    step.identity = run.run.identity.clone();
    publication.completion.published.data.assessments.clear();
    let (record, _) = preparation::manifest(&mut publication, &compiled);
    let mut record = serde_json::to_value(record).unwrap();
    record["workloads"] = texts(study_texts).collect::<Vec<_>>().into();
    let staging = AnalysisPublicationBuilder::new(definition, 4 << 30).unwrap();
    staging.stage_run(&run).unwrap();
    let manifest = store
        .commit_publication(staging.finish(record).unwrap())
        .unwrap()
        .manifest_artifact_path
        .unwrap();
    let run_record = manifest.with_file_name("runs").join("immutable-run.json");
    Saved {
        definition,
        manifest,
        run_record,
        criterion,
    }
}

/// Allow this process `memory` bytes until the guard drops.
fn allow(
    root: &std::path::Path,
    memory: u64,
) -> crate::analysis::tests::FeaRuntimeConfigRestoreGuard {
    let restore = crate::analysis::tests::scoped_study_artifact_root(&root.join("studies"));
    crate::analysis::configure_fea_runtime(crate::analysis::FeaRuntimeConfig {
        publication_staging_cap_bytes: Some(memory),
        ..crate::analysis::current_fea_runtime_config()
    })
    .unwrap();
    restore
}

/// Read the published study back with `memory` bytes allowed.
fn read_back(memory: u64, saved: &Saved) -> Result<AnalysisStudyRunData, String> {
    let _allowed = allow(saved.manifest.parent().unwrap(), memory);
    crate::analysis::study_result_manifest::read_saved_study_publication(
        saved.definition,
        &saved.manifest,
    )
}

/// Check the saved study against `maximum` meters with `memory` bytes allowed.
fn reassess(
    root: &std::path::Path,
    saved: &Saved,
    memory: u64,
    maximum: f64,
) -> Result<PublishedStudyReassessment, AssessmentEvaluationError> {
    let _allowed = allow(root, memory);
    let mut criterion = saved.criterion.clone();
    criterion.rule = AssessmentRule::Maximum {
        bound: AssessmentQuantity::try_from_descriptor(
            (runmat_types::PhysicalDimension::LENGTH).into(),
            maximum,
        )
        .unwrap(),
    };
    reassess_saved_study(
        saved.definition,
        &saved.manifest,
        &[criterion],
        AssessmentEvaluationLimits::default(),
        || false,
    )
}

#[test]
fn large_saved_studies_are_reassessed_within_the_memory_this_process_may_use() {
    const FORMER_FIXED_LIMIT: u64 = 64 * 1024 * 1024;
    let _guard = crate::analysis::tests::analysis_test_guard();
    let directory = tempfile::tempdir().unwrap();
    let small_root = directory.path().join("small");
    let small = save(&small_root, 0, 0, 0);
    let passed = reassess(&small_root, &small, 1 << 30, 0.001).unwrap();
    let failed = reassess(&small_root, &small, 1 << 30, 0.0005).unwrap();
    let result = &passed.assessments[0].result;
    assert_eq!(result.status, AssessmentStatus::Passed, "{result:?}");
    assert_eq!(
        failed.assessments[0].result.status,
        AssessmentStatus::Failed
    );
    let measured = passed.assessments[0].evidence.as_ref().unwrap().value;
    assert_eq!(measured.to_bits(), MEASURED_METERS.to_bits());

    for (name, study_texts, run_texts, content) in [
        ("study", LARGE_TEXTS, 0, SavedContent::StudyRecord),
        ("run", 0, LARGE_TEXTS, SavedContent::RunRecord),
    ] {
        let root = directory.path().join(name);
        let saved = save(&root, study_texts, run_texts, 0);
        let large = if name == "study" {
            &saved.manifest
        } else {
            &saved.run_record
        };
        let bytes = std::fs::metadata(large).unwrap().len();
        assert!(bytes > FORMER_FIXED_LIMIT, "{name}: {bytes}");
        // Programs that run a study file, and redrawn snapshots, read the study back this way.
        let published = read_back(1 << 30, &saved).unwrap();
        assert_eq!(published.steps.len(), 1);
        assert_eq!(published.steps[0].run_id, "immutable-run");
        for (maximum, small) in [(0.001, &passed), (0.0005, &failed)] {
            let report = reassess(&root, &saved, 1 << 30, maximum).unwrap();
            assert_eq!(report.assessments[0].result, small.assessments[0].result);
            assert_eq!(
                report.assessments[0].evidence,
                small.assessments[0].evidence
            );
        }
        // The file itself fits the second allowance, but not the values read from it.
        for memory in [bytes / 2, bytes + bytes / 2] {
            if name == "study" {
                let refused = read_back(memory, &saved).unwrap_err();
                assert!(refused.contains("too large to open here"), "{refused}");
            }
            let error = reassess(&root, &saved, memory, 0.001).err().unwrap();
            let AssessmentEvaluationError::SavedFileTooLarge(refused) = &error else {
                panic!("{name}: {error}");
            };
            assert_eq!(refused.content, content);
            assert_eq!(&refused.path, large);
            assert_eq!(refused.file_bytes, bytes);
            assert!(refused.available_bytes <= memory);
            assert!(refused.needed_bytes > refused.available_bytes);
            let message = error.to_string();
            for part in [
                "too large to open here".into(),
                crate::analysis::configuration::byte_text(refused.needed_bytes),
                crate::analysis::configuration::byte_text(bytes),
                crate::analysis::configuration::byte_text(refused.available_bytes),
                "a computer with more memory".into(),
            ] {
                assert!(message.contains(&part), "{message}");
            }
        }
    }
}

#[test]
fn run_records_up_to_the_established_size_open_where_larger_ones_are_refused() {
    const ESTABLISHED: u64 = 64 * 1024 * 1024;
    /// Small maps, which take many times their text in memory.
    const NOTES: usize = 100_000;
    /// Between the estimate of one decode and the memory that opening takes.
    const MEMORY: u64 = 390_000_000;
    let _guard = crate::analysis::tests::analysis_test_guard();
    let directory = tempfile::tempdir().unwrap();
    let size = |saved: &Saved| std::fs::metadata(&saved.run_record).unwrap().len();
    let notes = size(&save(&directory.path().join("notes"), 0, 0, NOTES));
    let below = usize::try_from((ESTABLISHED - notes) / (TEXT_BYTES as u64 + 200)).unwrap();
    for (name, run_texts, opens) in [("below", below, true), ("above", below + 10, false)] {
        let root = directory.path().join(name);
        let saved = save(&root, 0, run_texts, NOTES);
        let bytes = size(&saved);
        assert_eq!(bytes <= ESTABLISHED, opens, "{name}: {bytes}");
        assert!(bytes.abs_diff(ESTABLISHED) < 1024 * 1024, "{name}: {bytes}");
        let checked = reassess(&root, &saved, MEMORY, 0.001);
        if opens {
            let status = checked.unwrap().assessments[0].result.status;
            assert_eq!(status, AssessmentStatus::Passed);
            continue;
        }
        let error = checked.err().unwrap();
        let AssessmentEvaluationError::SavedFileTooLarge(refused) = &error else {
            panic!("{error}");
        };
        assert_eq!(refused.content, SavedContent::RunRecord);
        assert!(refused.needed_bytes > MEMORY && MEMORY > bytes);
        assert!(
            error.to_string().contains("too large to open here"),
            "{error}"
        );
        let report = reassess(&root, &saved, refused.needed_bytes * 2, 0.001).unwrap();
        assert_eq!(
            report.assessments[0].result.status,
            AssessmentStatus::Passed
        );
    }
}
