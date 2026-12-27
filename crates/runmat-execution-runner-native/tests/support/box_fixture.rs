//! The box that authored studies in tests import.

pub(crate) const BOX_BREP: &[u8] =
    include_bytes!("../../../runmat-geometry/io/tests/fixtures/box.brep");

/// Replace the box fixture's source ordinals (`face_00000N`, `solid_000001`) with the canonical
/// persistent selectors of `box.brep`; the solver matches canonical identities only.
pub(crate) fn box_selectors(source: &str) -> String {
    let imported = runmat_geometry_io::import_exact_cad(
        "box.brep",
        BOX_BREP,
        runmat_geometry_io::GeometryFormat::Brep,
        &runmat_geometry_io::ExactCadImportOptions {
            source_units: Some(runmat_geometry_core::LengthUnit::Meter),
            ..runmat_geometry_io::ExactCadImportOptions::default()
        },
        &runmat_geometry_io::GeometryImportContext::new(),
    )
    .unwrap();
    let mut source = source.replace(
        "\"solid_000001\"",
        &format!(
            "\"{}\"",
            imported.topology.solids[0]
                .id
                .analysis_selection_id()
                .unwrap()
        ),
    );
    for (ordinal, face) in &imported.source_face_ids {
        source = source.replace(
            &format!("\"face_{:06}\"", ordinal + 1),
            &format!("\"{}\"", face.analysis_selection_id().unwrap()),
        );
    }
    assert!(!source.contains("\"face_0"), "unmapped box face ordinal");
    source
}
