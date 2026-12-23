#[test]
fn preview_extents_use_resolved_physical_scale() {
    let imported = runmat_geometry_io::import_geometry(
        "tetra.obj",
        b"v 0 0 0\nv 10 0 0\nv 0 20 0\nv 0 0 30\nf 1 2 3\nf 1 4 2\nf 1 3 4\nf 2 4 3\n",
        runmat_geometry_io::GeometryImportOptions {
            units: runmat_geometry_core::LengthUnit::Millimeter,
            source_units: Some(runmat_geometry_core::LengthUnit::Millimeter),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        super::preview_extent_m(&imported.asset),
        Some([0.01, 0.02, 0.03])
    );
    let flat = runmat_geometry_io::import_geometry(
        "sheet.obj",
        b"v 0 0 0\nv 10 0 0\nv 0 20 0\nf 1 2 3\n",
        runmat_geometry_io::GeometryImportOptions {
            units: runmat_geometry_core::LengthUnit::Millimeter,
            source_units: Some(runmat_geometry_core::LengthUnit::Millimeter),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        super::preview_extent_m(&flat.asset),
        Some([0.01, 0.02, 0.0])
    );
    let mut empty = imported.asset;
    empty.surface_meshes.clear();
    assert_eq!(super::preview_extent_m(&empty), None);
}
