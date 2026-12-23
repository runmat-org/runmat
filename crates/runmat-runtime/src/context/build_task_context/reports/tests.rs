use super::*;

fn row(name: &str, passed: bool) -> TestRow {
    TestRow {
        name: name.to_owned(),
        passed,
        failed: !passed,
        incomplete: !passed,
        duration: 0.5,
    }
}

#[test]
fn junit_report_groups_cases_by_test_file() {
    let xml = junit_xml(&[row("tA/one", true), row("tA/two", false), row("tB", true)]);
    assert!(xml.contains("<testsuites tests=\"3\" failures=\"1\""));
    assert!(xml.contains("<testsuite name=\"tA\" tests=\"2\" failures=\"1\""));
    assert!(xml.contains("<testcase classname=\"tA\" name=\"two\""));
    assert!(xml.contains("<failure"));
}

#[test]
fn pdf_report_has_a_consistent_cross_reference_table() {
    let pdf = text_pdf(&["Total Tests: 1".to_owned()]);
    let text = String::from_utf8(pdf.clone()).unwrap();
    assert!(text.starts_with("%PDF-1.4"));
    let start: usize = text
        .rsplit("startxref\n")
        .next()
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(text[start..].starts_with("xref"));
    assert!(text.contains("(Total Tests: 1) Tj"));
}
