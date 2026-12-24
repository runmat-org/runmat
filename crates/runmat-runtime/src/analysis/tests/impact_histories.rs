//! A metadata read of a stored impact returns its curves; reads of field values do not.
use super::*;
use runmat_analysis_fea::pipeline::impact::{
    ImpactBodyHistory, ImpactEnergyHistory, ImpactHistories, ImpactInterfaceHistory,
};

fn histories() -> ImpactHistories {
    ImpactHistories {
        times_s: vec![0.0, 1e-6],
        floor_force_n: vec![[0.0; 3], [0.0, 0.0, 120.0]],
        bodies: vec![ImpactBodyHistory {
            name: "lid".into(),
            mass_kg: 0.5,
            acceleration_m_per_s2: vec![[0.0; 3], [0.0, 0.0, 240.0]],
            force_n: vec![[0.0; 3], [0.0, 0.0, 120.0]],
        }],
        interfaces: vec![ImpactInterfaceHistory {
            name: "gasket".into(),
            force_n: vec![[0.0; 3], [0.0, 0.0, 60.0]],
        }],
        energy: ImpactEnergyHistory {
            kinetic_j: vec![1.0, 0.75],
            elastic_j: vec![0.0, 0.25],
            ..Default::default()
        },
        total_mass_kg: 0.5,
        added_mass_kg: 0.0,
        steps: 100,
        first_step_s: 1e-8,
        smallest_step_s: 1e-8,
        energy_error: 0.0,
    }
}

#[test]
fn stored_impact_curves_come_with_metadata_and_not_with_field_values() {
    let _guard = analysis_test_guard();
    storage::reset_artifact_store_for_tests();
    let root = temp_artifact_root("impact-histories");
    let _ = fs::remove_dir_all(&root);
    let mut model = sample_model();
    model.sequence.steps = vec![ProcedureStep::structural_transient("drop")];
    let mut run = analysis_run_transient_with_options_op(
        &model,
        ComputeBackend::Cpu,
        Default::default(),
        OperationContext::new(None, None),
    )
    .expect("transient run")
    .data;
    run.transient_results.as_mut().unwrap().impact = Some(histories());
    storage::configure_artifact_store(storage::AnalysisArtifactStoreConfig::Filesystem {
        root: root.clone(),
    })
    .unwrap();
    let store = storage::FilesystemAnalysisArtifactStore::new(root.clone());
    storage::AnalysisArtifactStore::persist_run(&store, &run).unwrap();
    let read = |query| {
        analysis_results_by_run_id_op(&run.run_id, query, OperationContext::new(None, None))
            .expect("stored results")
            .data
    };

    let metadata = read(AnalysisResultsQuery::metadata_only());
    assert!(metadata.transient_results.is_none());
    assert_eq!(metadata.impact_histories, Some(histories()));

    let full = read(AnalysisResultsQuery::default());
    assert!(full.impact_histories.is_none());
    assert_eq!(full.transient_results.unwrap().impact, Some(histories()));

    let field = &metadata.field_descriptors[0].field_id;
    let one_field = read(AnalysisResultsQuery::field_values(field.as_str()));
    assert!(one_field.impact_histories.is_none());

    storage::reset_artifact_store_for_tests();
    let _ = fs::remove_dir_all(root);
}
