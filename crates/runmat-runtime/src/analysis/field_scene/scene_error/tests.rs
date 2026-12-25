use super::*;

#[test]
fn a_missing_render_topology_is_a_coded_diagnostic_with_the_run_id() {
    let error = FieldSceneError::render_topology_missing("run_1");
    assert_eq!(error.code(), Some("RM.FEA.RENDER_TOPOLOGY_MISSING"));
    assert_eq!(
        error.to_string(),
        "FEA run 'run_1' has no persisted render topology"
    );
    let diagnostic = error.diagnostic().expect("coded diagnostic");
    assert_eq!(diagnostic["identifier"], RENDER_TOPOLOGY_MISSING_CODE);
    assert_eq!(diagnostic["runId"], "run_1");
    assert_eq!(diagnostic["message"], error.to_string());
    let other = FieldSceneError::from("FEA run has no renderable surface mesh");
    assert_eq!(other.code(), None);
    assert!(other.diagnostic().is_none());
}
