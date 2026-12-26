use std::fs;

use runmat_analysis_language::{FeaDiagnosticSeverity, GEOMETRY_CLOSING_LINE_MISSING};
use tempfile::tempdir;

use super::{prepare_fea_path_in_root, CheckedFeaSource};

const PART: &str = include_str!("../../../../runmat-geometry/io/tests/fixtures/named-faces.step");

fn checked(part: &str) -> CheckedFeaSource {
    let _filesystem = runmat_filesystem::provider_override_lock();
    let project = tempdir().unwrap();
    let path = project.path().join("main.fea");
    fs::write(project.path().join("part.step"), part).unwrap();
    fs::write(
        &path,
        r#"geometry part {
    file = "./part.step"
    region held : face { select name "Fixed end"; expect exactly_one }
}
"#,
    )
    .unwrap();
    let checked = prepare_fea_path_in_root(project.path(), &path)
        .unwrap()
        .check(Vec::new(), Vec::new())
        .unwrap();
    assert!(
        checked.program.is_valid(),
        "{:#?}",
        checked.program.diagnostics
    );
    checked
}

fn without_closing_line() -> CheckedFeaSource {
    checked(&PART[..PART.rfind("END-ISO").unwrap()])
}

#[test]
fn a_study_says_that_its_step_file_has_no_closing_line() {
    assert!(checked(PART).check_result().diagnostics.is_empty());
    let report = without_closing_line().check_result();
    assert!(report.status.is_valid());
    let [notice] = report.diagnostics.as_slice() else {
        panic!("{:#?}", report.diagnostics);
    };
    assert_eq!(notice.severity, FeaDiagnosticSeverity::Warning);
    assert_eq!(
        notice.message,
        "`part.step` has no closing line `END-ISO-10303-21;`. Its data section is complete, so the shape was loaded."
    );
    assert!(notice.location.is_some());
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["diagnostics"][0]["message"], notice.message);
}

/// The two files differ in their bytes, so their checksums differ. Everything read from them is
/// the same, and the notice itself changes nothing that identifies the study.
#[test]
fn the_notice_is_no_part_of_the_study_or_its_shape() {
    let whole = checked(PART);
    let mut cut = without_closing_line();
    let whole_facts = &whole
        .program
        .geometry_inspections
        .values()
        .next()
        .unwrap()
        .facts;
    let mut cut_facts = cut
        .program
        .geometry_inspections
        .values()
        .next()
        .unwrap()
        .facts
        .clone();
    assert!(cut_facts.closing_line_notice.is_some());
    assert_ne!(cut_facts.content_digest, whole_facts.content_digest);
    cut_facts.content_digest = whole_facts.content_digest;
    assert_eq!(
        serde_json::to_value(&cut_facts).unwrap(),
        serde_json::to_value(whole_facts).unwrap()
    );

    let with_notice = cut.check_result();
    cut.program
        .diagnostics
        .retain(|diagnostic| diagnostic.code != GEOMETRY_CLOSING_LINE_MISSING);
    for inspection in cut.program.geometry_inspections.values_mut() {
        inspection.facts.closing_line_notice = None;
    }
    let without_notice = cut.check_result();
    assert!(without_notice.diagnostics.is_empty());
    assert_eq!(with_notice.revision, without_notice.revision);
    assert_eq!(with_notice.program, without_notice.program);
}
