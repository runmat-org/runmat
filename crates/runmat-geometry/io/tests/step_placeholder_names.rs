#![cfg(feature = "occt-native")]
//! A common exporter writes the placeholder name NONE on almost every STEP entity. Those names
//! are absent: faces and bodies take the generated labels unnamed geometry gets, while real
//! names stay. Fixture: `fixtures/placeholder_names_assembly.step`, written by
//! `fixtures/generate_placeholder_names_assembly.cc` (two 10 mm cubes, each a product named
//! NONE, and a product "Pin" placed twice; every face and component is named NONE).

use runmat_geometry_core::Region;
use runmat_geometry_io::{import_geometry, GeometryImportOptions};

const PLACEHOLDERS: &[u8] = include_bytes!("fixtures/placeholder_names_assembly.step");
const NAMED_FACES: &[u8] = include_bytes!("fixtures/named-faces.step");

fn is_face(region: &Region) -> bool {
    region.tag.as_deref() == Some("occt_face")
}

fn is_body(region: &Region) -> bool {
    region.tag.as_deref() == Some("cad_body")
}

#[test]
fn placeholder_names_are_absent_and_labels_fall_back() {
    let imported = import_geometry(
        "placeholder_names_assembly.step",
        PLACEHOLDERS,
        GeometryImportOptions::default(),
    )
    .unwrap();
    let regions = &imported.asset.regions;
    let listing = || {
        regions
            .iter()
            .map(|r| (r.tag.clone(), r.name.clone()))
            .collect::<Vec<_>>()
    };
    assert!(
        regions
            .iter()
            .all(|r| !r.name.trim().eq_ignore_ascii_case("NONE")),
        "regions: {:?}",
        listing()
    );
    // Every face is unnamed, so each reads its generated "Face N" label, and no face label or
    // owner entry carries the placeholder.
    let faces: Vec<_> = regions.iter().filter(|r| is_face(r)).collect();
    assert_eq!(faces.len(), 24, "regions: {:?}", listing());
    for face in &faces {
        assert!(face.name.starts_with("Face "), "face {:?}", face.name);
        let ownership = face.cad_ownership.as_ref().unwrap();
        assert!(ownership.label.is_none(), "face {:?}", face.name);
        assert!(ownership
            .owner_path
            .iter()
            .all(|owner| !owner.name.trim().eq_ignore_ascii_case("NONE")));
    }
    // Four bodies, one per solid and placement, each with its own ID: the two unnamed cubes
    // read "Body N", and both placements of "Pin" keep the real product name.
    let bodies: Vec<_> = regions.iter().filter(|r| is_body(r)).collect();
    assert_eq!(bodies.len(), 4, "regions: {:?}", listing());
    let ids: std::collections::BTreeSet<_> = bodies.iter().map(|b| &b.region_id).collect();
    assert_eq!(ids.len(), 4);
    let mut names: Vec<_> = bodies.iter().map(|b| b.name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(names[2..], ["Pin", "Pin"], "bodies: {names:?}");
    assert_ne!(names[0], names[1]);
    for name in &names[..2] {
        let number = name.strip_prefix("Body ").expect("generated body label");
        assert!(number.parse::<usize>().is_ok(), "body {name:?}");
    }
}

// A real face name is kept: only blank and NONE names are absent.
#[test]
fn real_face_names_are_kept() {
    let imported = import_geometry(
        "named-faces.step",
        NAMED_FACES,
        GeometryImportOptions::default(),
    )
    .unwrap();
    let names: Vec<_> = imported
        .asset
        .regions
        .iter()
        .filter(|r| is_face(r))
        .map(|r| r.name.as_str())
        .collect();
    assert!(names.contains(&"Fixed end"), "faces: {names:?}");
    assert!(names.contains(&"Loaded end"), "faces: {names:?}");
}
