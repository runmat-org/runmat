use super::*;
use crate::analysis::{self, storage::AnalysisArtifactStore};

#[test]
fn captured_backend_and_ceiling_survive_ambient_configuration_changes() {
    let _guard = analysis::tests::analysis_test_guard();
    storage::reset_artifact_store_for_tests();
    let original = Arc::new(storage::InMemoryAnalysisArtifactStore::new());
    let replacement = Arc::new(storage::InMemoryAnalysisArtifactStore::new());
    storage::set_artifact_store_for_tests(original.clone());
    let config = configuration::current_fea_runtime_config();
    let run = analysis::analysis_run_linear_static_with_options(
        &analysis::tests::sample_model(),
        runmat_analysis_fea::ComputeBackend::Cpu,
        analysis::AnalysisRunOptions::default(),
        crate::operations::OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    let definition = Digest::sha256(b"captured-preparation");
    let preparation = PublicationPreparation::capture(definition, &run).unwrap();
    let mesh = runmat_meshing_core::fixtures::canonical_tetrahedron_solver_mesh(
        runmat_meshing_core::ElementOrder::Tet4,
    );
    let evidence = runmat_meshing_core::fixtures::canonical_tetrahedron_meshing_evidence(&mesh);
    let constrained = PublicationPreparation::capture_with_budget(
        definition,
        &(),
        storage::publication::typed_resident(
            &(),
            configuration::publication_staging_budget().unwrap(),
        )
        .unwrap()
            * 2
            + mesh.canonical_encoding_resident_bytes_estimate().unwrap() / 2,
    )
    .unwrap();
    let isolated = tempfile::tempdir().unwrap();
    let mesh_root = isolated.path().join("artifacts");
    configuration::configure_fea_runtime(configuration::FeaRuntimeConfig {
        artifact_root: Some(mesh_root.clone()),
        ..config.clone()
    })
    .unwrap();
    assert!(matches!(
        constrained.persist_mesh(&mesh, &evidence),
        Err(storage::AnalysisPublicationError::ResourceLimit { .. })
    ));
    assert!(
        !mesh_root.exists(),
        "mesh admission must precede filesystem writes"
    );
    configuration::configure_fea_runtime(config.clone()).unwrap();
    storage::set_artifact_store_for_tests(replacement.clone());
    configuration::configure_fea_runtime(configuration::FeaRuntimeConfig {
        publication_staging_cap_bytes: Some(1),
        ..config.clone()
    })
    .unwrap();
    let mut child = run;
    child.run_id = "captured_preparation_original".into();
    preparation.staging.stage_run(&child).unwrap();
    let prepared = preparation
        .staging
        .finish(serde_json::json!({
            "study_definition_digest": definition,
            "public_run": {"steps": [{"run_id": child.run_id}]}
        }))
        .unwrap();
    preparation.store.commit_publication(prepared).unwrap();
    assert!(original.load_run(&child.run_id).unwrap().is_some());
    assert!(replacement.load_run(&child.run_id).unwrap().is_none());
    assert!(matches!(
        PublicationPreparation::capture(definition, &child),
        Err(storage::AnalysisPublicationError::ResourceLimit { .. })
    ));
    configuration::configure_fea_runtime(config).unwrap();
    storage::reset_artifact_store_for_tests();
}
