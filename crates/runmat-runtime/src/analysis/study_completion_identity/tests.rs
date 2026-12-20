use super::*;
#[test]
fn allocation_validation_and_physics_domains_are_distinct() {
    for invalid in ["", " leading", "trailing ", "line\nbreak", "nonasciié"] {
        assert!(AnalysisStudyCompletionIdentity::new(invalid).is_err());
    }
    assert!(AnalysisStudyCompletionIdentity::new("x".repeat(513)).is_err());
    let allocation = AnalysisStudyCompletionIdentity::new("server-run").unwrap();
    let definition = Digest::sha256(b"authored definition");
    let step = ProcedureStepId("step".into());
    let structural = allocation.local_run_id(PhysicsFamily::Structural, definition, &step);
    let thermal = allocation.local_run_id(PhysicsFamily::Thermal, definition, &step);
    assert_ne!(structural, thermal);
    assert_eq!(
        thermal,
        allocation.local_run_id(PhysicsFamily::Thermal, definition, &step)
    );
    assert_ne!(
        thermal,
        allocation.local_run_id(PhysicsFamily::Thermal, Digest::sha256(b"other"), &step)
    );
    assert_ne!(
        thermal,
        allocation.local_run_id(
            PhysicsFamily::Thermal,
            definition,
            &ProcedureStepId("other".into())
        )
    );
    let expected = Digest::sha256(
        [
            b"runmat-remote-structural-study-completion/v2\0".as_slice(),
            super::super::storage::ARTIFACT_SCHEMA_VERSION.as_bytes(),
            b"\0".as_slice(),
            b"server-run".as_slice(),
            definition.bytes(),
            step.as_str().as_bytes(),
        ]
        .concat(),
    );
    assert_eq!(
        structural,
        format!(
            "run_remote_{}",
            expected.to_string().trim_start_matches("sha256:")
        )
    );
}
