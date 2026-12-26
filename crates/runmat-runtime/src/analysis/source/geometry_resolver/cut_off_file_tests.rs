use runmat_analysis_language::{GeometryInspectionRequest, LogicalSourcePath};

/// The units stand at the end of many STEP files, so a file that was cut off often has none left.
#[test]
fn a_study_names_a_cut_off_step_file_and_not_its_missing_units() {
    let file = b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n#1=CARTESIAN_POINT('',(0.,0.,0.));\n";
    let path = LogicalSourcePath::new("parts/part.step".to_owned()).unwrap();
    let request = GeometryInspectionRequest {
        referrer: LogicalSourcePath::new("study.fea".to_owned()).unwrap(),
        logical_path: path,
        source_units: None,
        expected_content_digest: None,
        shared_interfaces: false,
    };
    let inspect = |bytes: &[u8]| super::inspect_geometry_bytes(bytes, &request).unwrap_err();
    let error = inspect(file);
    assert_eq!(error.code, "fea.host.geometry_inspection_failed");
    assert!(
        error
            .message
            .contains("`part.step` is incomplete: its data section has no end"),
        "{}",
        error.message
    );
    // The same file with its end declares no units.
    let whole = [&file[..], b"ENDSEC;\nEND-ISO-10303-21;\n"].concat();
    assert_eq!(inspect(&whole).code, "fea.host.geometry_units_undeclared");
}
