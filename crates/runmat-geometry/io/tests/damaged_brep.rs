#![cfg(feature = "occt-native")]
//! Damaged BREP files end in a message that names the file and the place. The kernel's reader
//! follows the counts and references in the text, so before the check these files crashed the
//! program or were read forever.
//!
//! `fixtures/brep-text` holds files written by the kernel itself: text versions 1 to 3, with
//! triangulations and normals, nested locations and Bezier curves.

use runmat_geometry_core::LengthUnit;
use runmat_geometry_io::{import::GeometryImportError, import_geometry, GeometryImportOptions};

const BOX: &[u8] = include_bytes!("fixtures/box.brep");
const CYLINDER: &[u8] = include_bytes!("fixtures/meshing_cylinder.brep");
const MESHED: [(&str, &[u8]); 3] = [
    (
        "box-mesh-v1.brep",
        include_bytes!("fixtures/brep-text/box-mesh-v1.brep"),
    ),
    (
        "cut-mesh-v2.brep",
        include_bytes!("fixtures/brep-text/cut-mesh-v2.brep"),
    ),
    (
        "cut-mesh-normals-v3.brep",
        include_bytes!("fixtures/brep-text/cut-mesh-normals-v3.brep"),
    ),
];

fn damage(name: &str, bytes: &[u8]) -> String {
    match import_geometry(name, bytes, GeometryImportOptions::default()) {
        Err(GeometryImportError::ParseFailed(message)) => message,
        Err(other) => panic!("{name}: expected a parse failure, got {other:?}"),
        Ok(_) => panic!("{name}: the damaged file loaded"),
    }
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn loads(name: &str, bytes: &[u8]) {
    // BREP text declares no length unit.
    let options = GeometryImportOptions {
        source_units: Some(LengthUnit::Meter),
        ..Default::default()
    };
    if let Err(error) = import_geometry(name, bytes, options) {
        panic!("{name} does not load: {error:?}");
    }
}

#[test]
fn a_file_cut_off_anywhere_is_reported_with_its_name() {
    for (name, bytes) in [("box.brep", BOX), ("cylinder.brep", CYLINDER)] {
        // From the first line after the header to just before the last reference.
        let first = 60;
        let last = bytes.trim_ascii_end().len() - 4;
        for step in 0..50 {
            let cut = first + (last - first) * step / 49;
            let message = damage(name, &bytes[..cut]);
            assert!(
                message.starts_with(&format!("`{name}` is damaged or incomplete: ")),
                "cut after {cut} bytes: {message}"
            );
        }
    }
}

#[test]
fn the_message_says_where_the_file_ends() {
    let source = text(BOX);
    let cut = source.find("Polygon3D").unwrap() - 6;
    assert_eq!(
        damage("folder/box.brep", &BOX[..cut]),
        "`box.brep` is damaged or incomplete: it ends inside the list of curves (line 41)"
    );
}

/// The kernel takes the line after a face as its optional triangulation. Without the blank line
/// there, it swallows the shape flags and loses its place.
#[test]
fn a_file_that_lost_its_blank_lines_is_reported() {
    let lines: Vec<_> = text(BOX)
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(str::to_owned)
        .collect();
    assert_eq!(
        damage("box.brep", (lines.join("\n") + "\n").as_bytes()),
        "`box.brep` is damaged or incomplete: line 114, in the list of shapes, has `+26` where the seven shape flags belong"
    );
}

#[test]
fn a_reference_to_a_missing_entry_is_reported() {
    let source = text(BOX);
    let altered = source.replacen("\n0  1e-07 3 0\n", "\n0  1e-07 999 0\n", 1);
    assert_ne!(source, altered);
    let message = damage("box.brep", altered.as_bytes());
    assert!(
        message.ends_with("in the list of shapes, refers to surface 999, but the file has 6"),
        "{message}"
    );
}

#[test]
fn intact_files_load_in_every_text_version_and_layout() {
    loads("box.brep", BOX);
    loads("cylinder.brep", CYLINDER);
    for (name, bytes) in MESHED {
        loads(name, bytes);
        loads(name, text(bytes).replace('\n', "\r\n").as_bytes());
        loads(name, format!("\n\n{}", text(bytes)).as_bytes());
        loads(
            name,
            format!("{}\nafter the end 1 2 3\n", text(bytes)).as_bytes(),
        );
    }
    let marked = format!("DBRep_DrawableShape\n\n{}", text(BOX).trim_start());
    loads("box.brep", marked.as_bytes());
}
