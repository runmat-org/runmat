#![cfg(feature = "occt-native")]
//! STEP and IGES files that were cut off. The kernel reads what is left of them, so without a
//! check a part of the model, or all of it, is missing from the import.

use runmat_geometry_core::GeometryDigest;
use runmat_geometry_io::{
    import::GeometryImportError, import_exact_cad, import_geometry, GeometryFormat,
    GeometryImportContext, GeometryImportOptions, ImportDiagnosticSeverity, ImportResult,
    STEP_CLOSING_LINE_MISSING,
};
use sha2::{Digest, Sha256};

const NAMED_FACES: &str = include_str!("fixtures/named-faces.step");
const ASSEMBLY: &str = include_str!("fixtures/two_box_assembly.step");
const WIREFRAME: &str = include_str!("fixtures/free_wireframe_part.step");
const IGES: &[u8] = include_bytes!("fixtures/box_metre_values_mm_label.igs");

const NO_DATA_END: &str = "`part.step` is incomplete: its data section has no end, so parts of the shape may be missing. Export the file again.";

fn import(name: &str, bytes: &[u8]) -> Result<ImportResult, String> {
    match import_geometry(name, bytes, GeometryImportOptions::default()) {
        Ok(result) => Ok(result),
        Err(GeometryImportError::ParseFailed(message)) => Err(message),
        Err(other) => panic!("{name}: expected a parse failure, got {other:?}"),
    }
}

/// A complete STEP file with these entities.
fn step(entities: &str) -> String {
    format!(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nFILE_NAME('part','',(''),(''),'','','');\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n{entities}ENDSEC;\nEND-ISO-10303-21;\n"
    )
}

#[test]
fn a_step_file_cut_off_in_its_data_is_reported() {
    for source in [NAMED_FACES, ASSEMBLY] {
        let last = source.rfind("ENDSEC;").unwrap();
        for step in 0..50 {
            let cut = 14 + (last - 14) * step / 49;
            assert_eq!(
                import("folder/part.step", &source.as_bytes()[..cut]).unwrap_err(),
                NO_DATA_END,
                "cut after {cut} bytes"
            );
        }
    }
}

#[test]
fn the_exact_import_reports_a_cut_off_step_file_too() {
    let cut = NAMED_FACES.rfind("ENDSEC;").unwrap();
    let error = import_exact_cad(
        "part.step",
        &NAMED_FACES.as_bytes()[..cut],
        GeometryFormat::Step,
        &Default::default(),
        &GeometryImportContext::default(),
    )
    .unwrap_err();
    let GeometryImportError::ParseFailed(message) = error else {
        panic!("expected a parse failure, got {error:?}");
    };
    assert_eq!(message, NO_DATA_END);
}

#[test]
fn a_step_file_without_its_closing_line_loads_with_a_notice() {
    let whole = import("part.step", NAMED_FACES.as_bytes()).unwrap();
    let notice = |result: &ImportResult| {
        result
            .asset
            .diagnostics
            .iter()
            .find(|item| item.code == STEP_CLOSING_LINE_MISSING)
            .map(|item| item.message.clone())
    };
    assert_eq!(notice(&whole), None);
    let cut = NAMED_FACES.rfind("END-ISO").unwrap();
    let result = import("part.step", &NAMED_FACES.as_bytes()[..cut]).unwrap();
    assert_eq!(
        notice(&result).as_deref(),
        Some("`part.step` has no closing line `END-ISO-10303-21;`. Its data section is complete, so the shape was loaded.")
    );
    assert!(result
        .report
        .diagnostics
        .iter()
        .any(|item| item.code == STEP_CLOSING_LINE_MISSING
            && item.severity == ImportDiagnosticSeverity::Warning));
    assert_eq!(result.asset.regions, whole.asset.regions);
    // A piece of the closing line may be left.
    for left in 0..="END-ISO-10303-21".len() {
        import("part.step", &NAMED_FACES.as_bytes()[..cut + left]).unwrap();
    }
}

/// The kernel is given the missing line; the checksum stays that of the file.
#[test]
fn the_checksum_of_a_step_file_without_its_closing_line_is_its_own() {
    let cut = &NAMED_FACES.as_bytes()[..NAMED_FACES.rfind("END-ISO").unwrap()];
    let digest: [u8; 32] = Sha256::digest(cut).into();
    let exact = import_exact_cad(
        "part.step",
        cut,
        GeometryFormat::Step,
        &Default::default(),
        &GeometryImportContext::default(),
    )
    .unwrap();
    assert_eq!(exact.source_digest, GeometryDigest::from_bytes(digest));
}

#[test]
fn a_step_file_without_a_shape_is_reported() {
    assert_eq!(
        import("part.step", step("").as_bytes()).unwrap_err(),
        "no shape was read from `part.step`: its data section is empty. Export the file again."
    );
}

/// Models without faces are not damaged.
#[test]
fn step_files_with_only_wires_points_or_products_load() {
    import("wires.step", WIREFRAME.as_bytes()).unwrap();
    for entities in [
        "#1=PRODUCT('Bracket','',$,());\n",
        "#1=CARTESIAN_POINT('',(0.,0.,0.));\n#2=CARTESIAN_POINT('',(1.,0.,0.));\n#3=POLYLINE('',(#1,#2));\n#4=GEOMETRIC_CURVE_SET('',(#3));\n",
        "#1=CARTESIAN_POINT('',(0.,0.,0.));\n#2=GEOMETRIC_SET('',(#1));\n",
    ] {
        import("part.step", step(entities).as_bytes()).unwrap();
    }
}

#[test]
fn an_iges_file_without_its_last_line_is_reported() {
    import("part.igs", IGES).unwrap();
    let lines: Vec<_> = IGES.split_inclusive(|byte| *byte == b'\n').collect();
    let last = IGES.len()
        - lines
            .iter()
            .rev()
            .find(|line| line.len() > 72)
            .unwrap()
            .len();
    // Cuts in the header are the kernel's to report; from the first record on, this check does.
    for step in 0..50 {
        let cut = 162 + (last - 162) * step / 49;
        assert_eq!(
            import("part.igs", &IGES[..cut]).unwrap_err(),
            "`part.igs` is incomplete: its last line, the one with `T` in column 73, is missing, so parts of the shape may be missing. Export the file again.",
            "cut after {cut} bytes"
        );
    }
}
