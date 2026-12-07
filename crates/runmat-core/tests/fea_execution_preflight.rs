#![cfg(not(target_arch = "wasm32"))]
//! Choosing an execution host must not require an exact geometry backend or mesh.
use runmat_core::RunMatSession;

#[test]
fn checked_study_can_be_preflighted_without_materializing_geometry() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("study.fea");
    std::fs::write(
        &path,
        r#"
geometry part {
    construct {
        feature body = box(width = 1 m, depth = 1 m, height = 1 m)
        result = feature.body
    }
}
mesh volume on geometry.part {
    tetrahedra { order = linear; target_size = 0.1 m; maximum_deviation = 0.01 m }
}
model structure {}
study static {
    geometry = geometry.part
    mesh = mesh.volume
    model = model.structure
    analysis solve { structural static {} }
    output displacement = analysis.solve.field.node.displacement
}
"#,
    )
    .unwrap();
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let source =
        futures::executor::block_on(session.load_and_check_fea_source_path(&path)).unwrap();
    assert!(source.check_result().status.is_valid());
    let preflight = source.fea_execution_preflight().unwrap();
    assert!(preflight.browser_supported);
    // No imported-preview measurement exists for this constructed source.
    // Unknown demand must not be replaced by a fabricated precise number.
    assert_eq!(preflight.estimate, None);
    assert!(preflight.desktop_reason.is_none());
}

const DEFAULTED_INPUT_STUDY: &str = r#"
geometry part {
    construct {
        feature body = box(width = 1 m, depth = 1 m, height = 1 m)
        result = feature.body
    }
}
mesh volume on geometry.part {
    tetrahedra { order = linear; target_size = 0.1 m; maximum_deviation = 0.01 m }
}
model structure {
    input shelf_load : force = 1 kN
}
study static {
    input shelf_load : force = 2 kN
    geometry = geometry.part
    mesh = mesh.volume
    model = model.structure(shelf_load = input.shelf_load)
    analysis solve { structural static {} }
    output displacement = analysis.solve.field.node.displacement
}
"#;

fn checked(source: &str) -> (tempfile::TempDir, runmat_core::CheckedFeaSessionSource) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("study.fea");
    std::fs::write(&path, source).unwrap();
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let source =
        futures::executor::block_on(session.load_and_check_fea_source_path(&path)).unwrap();
    assert!(
        source.check_result().status.is_valid(),
        "{:#?}",
        source.check_result()
    );
    (directory, source)
}

/// A study input with a default binds to it in the browser exactly as a run without provided
/// inputs binds it natively, so the browser runs the study.
#[test]
fn a_study_with_defaulted_inputs_runs_in_the_browser() {
    let (_directory, source) = checked(DEFAULTED_INPUT_STUDY);
    let preflight = source.fea_execution_preflight().unwrap();
    assert!(
        preflight.browser_supported,
        "{:?}",
        preflight.desktop_reason
    );
    assert!(preflight.desktop_reason.is_none());
}

/// Serial preparation goes past the study's inputs to the geometry host.
#[test]
fn serial_preparation_of_a_defaulted_input_study_reaches_the_geometry_host() {
    struct ProfileProbe;
    impl runmat_core::FeaGeometryExecutionHost for ProfileProbe {
        async fn ensure_preparation_capacity(
            &self,
            _additional: runmat_simulation_usage::OperationCount,
        ) -> Result<(), runmat_runtime::analysis::fea_run_admission::FeaRunDenied> {
            Ok(())
        }
        async fn provider_profile(
            &self,
        ) -> Result<runmat_analysis_execution::GeometryProviderProfile, String> {
            Err("geometry host reached".into())
        }
        async fn materialize_and_mesh(
            &self,
            _program: runmat_analysis_execution::PreparedGeometryMaterializationProgram,
            _source: runmat_analysis_execution::PreparedGeometrySource,
            _settings: runmat_meshing_core::MeshingRequestSettings,
        ) -> Result<
            runmat_analysis_execution::PreparedFeaGeometry,
            runmat_core::FeaStudyPreparationError,
        > {
            unreachable!("the probe stops at the provider profile")
        }
    }
    let (_directory, source) = checked(DEFAULTED_INPUT_STUDY);
    let Err(error) = futures::executor::block_on(source.prepare_serial_fea_study(
        &ProfileProbe,
        "browser-fea:test",
        None,
    )) else {
        panic!("the probe host cannot materialize geometry");
    };
    assert!(
        matches!(&error, runmat_core::FeaStudyPreparationError::Invalid(reason) if reason == "geometry host reached"),
        "{error}"
    );
}
