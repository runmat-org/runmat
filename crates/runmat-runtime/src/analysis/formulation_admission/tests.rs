use super::*;

#[test]
fn proxy_branch_selection_preserves_hashed_acoustic_path() {
    let acoustic = admit_runtime_proxy(
        PhysicsFamily::Acoustic,
        AnalysisProcedure::HarmonicResponse,
        RuntimeProxyFormulation::AcousticHashedTargetGraphProjection,
    )
    .expect("generated acoustic formulation must be registered");
    assert_eq!(
        acoustic.realization().components[0].topologies,
        [TopologyImplementation::GeneratedGraph]
    );
    assert_eq!(
        acoustic.realization().components[0].sources,
        [SourceImplementation::AcousticHashedTargetGraphProjection]
    );
}

#[test]
fn proxy_branch_cannot_be_reused_for_another_physics_family() {
    let error = admit_runtime_proxy(
        PhysicsFamily::Structural,
        AnalysisProcedure::HarmonicResponse,
        RuntimeProxyFormulation::AcousticHashedTargetGraphProjection,
    )
    .expect_err("an acoustic realization must not qualify a structural request");
    assert!(matches!(
        error,
        RuntimeProxyAdmissionError::UnregisteredActualBranch {
            family: PhysicsFamily::Structural,
            ..
        }
    ));
}
