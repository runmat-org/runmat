#![cfg(feature = "occt-native")]
//! A STEP file can name other files (external references). OCCT's transfer opens each one from
//! disk by that name, so a study running on a cluster worker could make the worker read any
//! file on its disk. Every exchange import (the full import, the exact import and the
//! progressive preview) reads only the bytes it was given: a file with external references is
//! refused with `GeometryImportError::ExternalReferences`, and an ordinary STEP file imports as
//! it did before the refusal existed.

#[path = "support/step_external_reference.rs"]
mod support;

use runmat_geometry_io::import::GeometryImportError;
use runmat_geometry_io::normalize::deterministic_import_fingerprint;
use runmat_geometry_io::{
    import_exact_cad, import_geometry, start_cad_preview_session, ExactCadImportOptions,
    GeometryFormat, GeometryImportContext, GeometryImportOptions,
};
use support::{bracket, with_external_document_reference, with_external_reference, OutsideFile};

fn assert_refused(case: &str, result: Result<(), GeometryImportError>) {
    match result {
        Err(GeometryImportError::ExternalReferences) => {}
        other => panic!("{case}: expected ExternalReferences, got {other:?}"),
    }
}

#[test]
fn a_step_file_with_external_references_is_refused_by_every_import() {
    let outside = OutsideFile::new("exchange");
    // The referenced file is a valid STEP file: had a read followed a reference, the import
    // would have succeeded with its shapes.
    let cases = [
        (
            "associated document, absolute",
            with_external_reference(&outside.absolute),
        ),
        (
            "associated document, relative",
            with_external_reference(&outside.traversal),
        ),
        (
            "associated document, sibling",
            with_external_reference("secret.step"),
        ),
        (
            "applied document reference",
            with_external_document_reference(&outside.absolute),
        ),
    ];
    let context = GeometryImportContext::new();
    for (case, text) in &cases {
        let path = format!("{}/assembly.step", outside_dir(&outside));
        assert_refused(
            &format!("{case}: import"),
            import_geometry(&path, text.as_bytes(), GeometryImportOptions::default()).map(|_| ()),
        );
        assert_refused(
            &format!("{case}: exact import"),
            import_exact_cad(
                &path,
                text.as_bytes(),
                GeometryFormat::Step,
                &ExactCadImportOptions::default(),
                &context,
            )
            .map(|_| ()),
        );
        assert_refused(
            &format!("{case}: preview"),
            start_cad_preview_session(
                &path,
                text.as_bytes(),
                GeometryImportOptions::default(),
                &context,
            )
            .map(|_| ()),
        );
    }
}

/// The directory holding the outside file, so a sibling reference names it exactly.
fn outside_dir(outside: &OutsideFile) -> String {
    std::path::Path::new(&outside.absolute)
        .parent()
        .unwrap()
        .to_string_lossy()
        .into_owned()
}

#[test]
fn the_refusal_names_the_problem() {
    let message = GeometryImportError::ExternalReferences.to_string();
    assert!(
        message.starts_with("GEOMETRY_EXTERNAL_REFERENCES_REFUSED:"),
        "{message}"
    );
    assert!(message.contains("references other files"), "{message}");
}

#[test]
fn an_ordinary_step_file_imports_unchanged() {
    let text = bracket();
    let imported = import_geometry(
        "bracket.step",
        text.as_bytes(),
        GeometryImportOptions::default(),
    )
    .unwrap();
    let asset = &imported.asset;
    // The fingerprint is identical with and without the refusal on the same platform; the
    // counts below are what this file has always imported to.
    eprintln!(
        "bracket fingerprint {}",
        deterministic_import_fingerprint(asset).unwrap()
    );
    let faces = asset
        .regions
        .iter()
        .filter(|region| region.tag.as_deref() == Some("occt_face"))
        .count();
    let bodies = asset
        .regions
        .iter()
        .filter(|region| region.tag.as_deref() == Some("cad_body"))
        .count();
    assert_eq!((faces, bodies), (EXPECTED_FACES, EXPECTED_BODIES));
    let exact = import_exact_cad(
        "bracket.step",
        text.as_bytes(),
        GeometryFormat::Step,
        &ExactCadImportOptions::default(),
        &GeometryImportContext::new(),
    )
    .unwrap();
    eprintln!(
        "bracket exact topology {}",
        hex::encode(<sha2::Sha256 as sha2::Digest>::digest(
            serde_json::to_vec(&exact.topology).unwrap()
        ))
    );
    assert_eq!(
        (
            exact.topology.solids.len(),
            exact.topology.faces.len(),
            exact.topology.edges.len(),
            exact.topology.vertices.len(),
        ),
        EXPECTED_EXACT_TOPOLOGY
    );
}

const EXPECTED_FACES: usize = 63;
const EXPECTED_BODIES: usize = 1;
const EXPECTED_EXACT_TOPOLOGY: (usize, usize, usize, usize) = (1, 63, 153, 93);
