//! A steady internal-flow study on a part's `fluid_volume`: the synthetic manifold in
//! `tests/fixtures/fluid_manifold` regenerates on OCCT, its coolant body travels under its
//! output's name and its ports and wetted walls as named faces, and the study that selects them
//! by name checks with no errors.

use super::read_design_geometry;

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/fluid_manifold");

#[test]
fn a_steady_flow_study_on_the_manifold_fluid_volume_checks() {
    let _filesystem = runmat_filesystem::provider_override_lock();
    let dir = tempfile::tempdir().unwrap();
    for name in ["manifold.part", "fluids.module", "steady_flow.fea"] {
        std::fs::copy(format!("{FIXTURE}/{name}"), dir.path().join(name)).unwrap();
    }
    let step = read_design_geometry(&dir.path().join("manifold.part")).unwrap();
    let text = String::from_utf8_lossy(&step);
    for region in ["port_A", "port_B", "wetted_walls"] {
        assert!(
            text.contains(&format!("ADVANCED_FACE('{region}'")),
            "the {region} region names its faces"
        );
    }
    assert!(
        text.contains("PRODUCT('coolant'"),
        "the fluid body travels under its output's name"
    );
    let program = crate::analysis::check_fea_path(&dir.path().join("steady_flow.fea"))
        .expect("the steady flow study on the fluid volume checks");
    assert!(program.is_valid(), "{:#?}", program.diagnostics);
}
