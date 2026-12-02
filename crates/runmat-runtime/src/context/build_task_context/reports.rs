//! Result files of the built-in CodeIssuesTask and TestTask.
//!
//! CodeIssuesTask `Results`: `.sarif` (through the codeIssues `export`
//! method) and `.mat` (the report's properties, saved as the struct
//! `issues`).
//! TestTask `TestResults`: `.xml` (JUnit), `.html`, `.pdf` and `.mat` (the
//! TestResult array, saved as `results`). TestTask `CodeCoverageResults`:
//! `.xml` (Cobertura), `.html` and `.mat` (the coverage summary, saved as
//! `coverage`). Relative paths resolve against the current folder, which is
//! the plan root while a task runs. Parent folders are created.

use super::builtin_tasks::{CodeIssuesTaskSettings, TestTaskSettings};
use super::{invalid, RuntimeContext};
use crate::BuiltinResult;
use runmat_value::{ObjectInstance, StringArray, Value};
use std::path::Path;

fn extension(file: &str) -> String {
    Path::new(file)
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
}

fn io_error(file: &str, error: std::io::Error) -> crate::RuntimeError {
    invalid(format!("cannot write the result file '{file}': {error}"))
}

async fn prepare_parent(file: &str) -> BuiltinResult<()> {
    if let Some(parent) = Path::new(file)
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        runmat_filesystem::create_dir_all_async(parent)
            .await
            .map_err(|error| io_error(file, error))?;
    }
    Ok(())
}

async fn write_file(file: &str, bytes: &[u8]) -> BuiltinResult<()> {
    prepare_parent(file).await?;
    runmat_filesystem::write_async(file, bytes)
        .await
        .map_err(|error| io_error(file, error))
}

async fn write_mat(file: &str, name: &str, value: &Value) -> BuiltinResult<()> {
    let bytes = crate::builtins::io::mat::save::encode_workspace_to_mat_bytes(&[(
        name.to_owned(),
        value.clone(),
    )])
    .await?;
    write_file(file, &bytes).await
}

fn strings(values: &[String]) -> BuiltinResult<Value> {
    StringArray::new(values.to_vec(), vec![1, values.len()])
        .map(Value::StringArray)
        .map_err(|error| invalid(error.to_string()))
}

/// Write the `Results` files of a code issues task.
pub(crate) async fn write_code_issues_results(
    runtime: &RuntimeContext,
    settings: &CodeIssuesTaskSettings,
) -> BuiltinResult<()> {
    if settings.results.is_empty() {
        return Ok(());
    }
    let mut arguments = vec![
        strings(&settings.source_files)?,
        Value::string("IncludeSubfolders"),
        Value::Bool(settings.include_subfolders),
    ];
    if settings.configuration != "active" {
        arguments.push(Value::string("CodeAnalyzerConfiguration"));
        arguments.push(Value::string(settings.configuration.as_str()));
    }
    let issues = crate::dispatcher::call_builtin_async_with_outputs_in_context(
        runtime,
        "codeIssues",
        &arguments,
        1,
    )
    .await?;
    for file in &settings.results {
        match extension(file).as_str() {
            "sarif" => {
                prepare_parent(file).await?;
                crate::dispatcher::call_builtin_async_with_outputs_in_context(
                    runtime,
                    "export",
                    &[issues.value().clone(), Value::string(file.as_str())],
                    0,
                )
                .await?;
            }
            "mat" => {
                let saved = saved_code_issues(runtime, issues.value()).await?;
                write_mat(file, "issues", &saved).await?
            }
            other => {
                return Err(invalid(format!(
                    "Results file '{file}' has the unsupported extension '.{other}'"
                )))
            }
        }
    }
    Ok(())
}

/// The codeIssues report as a MAT-file variable: a struct with the report's
/// properties, its issue tables as struct arrays (`table2struct`) and its
/// date as text. The report object itself holds a native analysis payload,
/// which a MAT-file cannot store.
async fn saved_code_issues(runtime: &RuntimeContext, issues: &Value) -> BuiltinResult<Value> {
    let Value::Object(report) = issues else {
        return Err(invalid("codeIssues did not return a report object"));
    };
    let call = |name: &'static str, value: Value| async move {
        crate::dispatcher::call_builtin_async_with_outputs_in_context(runtime, name, &[value], 1)
            .await
    };
    let mut fields = Vec::new();
    for (name, value) in report.properties().iter() {
        let is =
            |result: crate::execution::RootedValue| matches!(result.value(), Value::Bool(true));
        let saved = if is(call("istable", value.clone()).await?) {
            call("table2struct", value.clone()).await?.value().clone()
        } else if is(call("isdatetime", value.clone()).await?) {
            call("string", value.clone()).await?.value().clone()
        } else {
            value.clone()
        };
        fields.push((name.to_owned(), saved));
    }
    Ok(Value::Struct(
        runmat_value::StructValue::from_fields_unbounded(fields),
    ))
}

/// One row of a TestResult array, as the report writers read it.
struct TestRow {
    name: String,
    passed: bool,
    failed: bool,
    incomplete: bool,
    duration: f64,
}

fn test_rows(results: &Value) -> Vec<TestRow> {
    let row = |object: &ObjectInstance| {
        let flag = |name: &str| matches!(object.property(name), Some(Value::Bool(true)));
        TestRow {
            name: object
                .property("Name")
                .and_then(crate::builtins::common::validation::value_text_scalar_string)
                .unwrap_or_default(),
            passed: flag("Passed"),
            failed: flag("Failed"),
            incomplete: flag("Incomplete"),
            duration: match object.property("Duration") {
                Some(Value::Num(value)) if value.is_finite() => *value,
                _ => 0.0,
            },
        }
    };
    match results {
        Value::ObjectArray(array) => array
            .data()
            .iter()
            .filter_map(|value| match value {
                Value::Object(object) => Some(row(object)),
                _ => None,
            })
            .collect(),
        Value::Object(object) => vec![row(object)],
        _ => Vec::new(),
    }
}

/// The coverage summary the runner attached to the first TestResult.
struct CoverageSummary {
    statements_covered: f64,
    statements_total: f64,
    functions_covered: f64,
    functions_total: f64,
    /// The runner's per-file Cobertura report for this coverage, when the
    /// TestResult carries one.
    cobertura: Option<String>,
    value: Value,
}

fn coverage_summary(results: &Value) -> Option<CoverageSummary> {
    let first = match results {
        Value::ObjectArray(array) => array.data().first()?.clone(),
        value => value.clone(),
    };
    let Value::Object(result) = first else {
        return None;
    };
    let value = result.property("Coverage")?.clone();
    let Value::Object(coverage) = &value else {
        return None;
    };
    let number = |name: &str| match coverage.property(name) {
        Some(Value::Num(value)) => *value,
        _ => 0.0,
    };
    Some(CoverageSummary {
        statements_covered: number("StatementsCovered"),
        statements_total: number("StatementsTotal"),
        functions_covered: number("FunctionsCovered"),
        functions_total: number("FunctionsTotal"),
        cobertura: match coverage.property("Cobertura") {
            Some(Value::String(text)) => text
                .as_str()
                .filter(|text| !text.is_empty())
                .map(str::to_owned),
            _ => None,
        },
        value,
    })
}

fn xml_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn junit_xml(rows: &[TestRow]) -> String {
    let mut suites: Vec<(String, Vec<&TestRow>)> = Vec::new();
    for row in rows {
        let suite = row.name.split('/').next().unwrap_or_default().to_owned();
        match suites.iter_mut().find(|(name, _)| *name == suite) {
            Some((_, members)) => members.push(row),
            None => suites.push((suite, vec![row])),
        }
    }
    let failures = rows.iter().filter(|row| row.failed).count();
    let skipped = rows
        .iter()
        .filter(|row| row.incomplete && !row.failed)
        .count();
    let time: f64 = rows.iter().map(|row| row.duration).sum();
    let mut xml = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<testsuites tests=\"{}\" failures=\"{failures}\" errors=\"0\" skipped=\"{skipped}\" time=\"{time}\">\n",
        rows.len()
    );
    for (suite, members) in &suites {
        let failures = members.iter().filter(|row| row.failed).count();
        let skipped = members
            .iter()
            .filter(|row| row.incomplete && !row.failed)
            .count();
        let time: f64 = members.iter().map(|row| row.duration).sum();
        xml.push_str(&format!(
            "  <testsuite name=\"{}\" tests=\"{}\" failures=\"{failures}\" errors=\"0\" skipped=\"{skipped}\" time=\"{time}\">\n",
            xml_escape(suite),
            members.len()
        ));
        for row in members {
            let case = row
                .name
                .split_once('/')
                .map_or(row.name.as_str(), |(_, case)| case);
            xml.push_str(&format!(
                "    <testcase classname=\"{}\" name=\"{}\" time=\"{}\"",
                xml_escape(suite),
                xml_escape(case),
                row.duration
            ));
            if row.failed {
                xml.push_str(">\n      <failure type=\"VerificationFailure\" message=\"Test failed\"/>\n    </testcase>\n");
            } else if row.incomplete {
                xml.push_str(
                    ">\n      <skipped message=\"Test did not complete\"/>\n    </testcase>\n",
                );
            } else {
                xml.push_str("/>\n");
            }
        }
        xml.push_str("  </testsuite>\n");
    }
    xml.push_str("</testsuites>\n");
    xml
}

fn status(row: &TestRow) -> &'static str {
    if row.failed {
        "Failed"
    } else if row.incomplete {
        "Incomplete"
    } else if row.passed {
        "Passed"
    } else {
        "Not run"
    }
}

fn test_summary_lines(rows: &[TestRow]) -> Vec<String> {
    let count = |predicate: fn(&TestRow) -> bool| rows.iter().filter(|row| predicate(row)).count();
    let mut lines = vec![
        "Test Report".to_owned(),
        format!("Total Tests: {}", rows.len()),
        format!("Passed: {}", count(|row| row.passed)),
        format!("Failed: {}", count(|row| row.failed)),
        format!("Incomplete: {}", count(|row| row.incomplete)),
        format!(
            "Duration: {:.4} seconds",
            rows.iter().map(|row| row.duration).sum::<f64>()
        ),
        String::new(),
    ];
    lines.extend(
        rows.iter()
            .map(|row| format!("{}  {}  {:.4} s", status(row), row.name, row.duration)),
    );
    lines
}

fn test_html(rows: &[TestRow]) -> String {
    let count = |predicate: fn(&TestRow) -> bool| rows.iter().filter(|row| predicate(row)).count();
    let mut html = String::from(
        "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"><title>Test Report</title>\n<style>body{font-family:sans-serif}table{border-collapse:collapse}td,th{border:1px solid #999;padding:4px 8px;text-align:left}</style></head><body>\n<h1>Test Report</h1>\n",
    );
    html.push_str(&format!(
        "<p>Total Tests: {} &mdash; Passed: {} &mdash; Failed: {} &mdash; Incomplete: {}</p>\n<table><tr><th>Name</th><th>Status</th><th>Duration (s)</th></tr>\n",
        rows.len(),
        count(|row| row.passed),
        count(|row| row.failed),
        count(|row| row.incomplete)
    ));
    for row in rows {
        html.push_str(&format!(
            "<tr><td>{}</td><td>{}</td><td>{:.4}</td></tr>\n",
            xml_escape(&row.name),
            status(row),
            row.duration
        ));
    }
    html.push_str("</table>\n</body></html>\n");
    html
}

/// A one-or-more-page PDF of text lines in Helvetica 10 pt.
fn text_pdf(lines: &[String]) -> Vec<u8> {
    const PER_PAGE: usize = 60;
    let pages = lines.chunks(PER_PAGE).collect::<Vec<_>>();
    let page_count = pages.len().max(1);
    // Objects: 1 catalog, 2 pages, 3 font, then a page and a content stream
    // for each page.
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
        format!(
            "<< /Type /Pages /Kids [{}] /Count {page_count} >>",
            (0..page_count)
                .map(|page| format!("{} 0 R", 4 + 2 * page))
                .collect::<Vec<_>>()
                .join(" ")
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_owned(),
    ];
    let empty: &[String] = &[];
    for (index, page) in pages
        .iter()
        .copied()
        .chain((pages.is_empty()).then_some(empty))
        .enumerate()
    {
        let mut stream = String::from("BT /F1 10 Tf 50 800 Td 13 TL\n");
        for line in page {
            let escaped = line
                .chars()
                .map(|ch| if ch.is_ascii() { ch } else { '?' })
                .collect::<String>()
                .replace('\\', "\\\\")
                .replace('(', "\\(")
                .replace(')', "\\)");
            stream.push_str(&format!("({escaped}) Tj T*\n"));
        }
        stream.push_str("ET");
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R >>",
            5 + 2 * index
        ));
        objects.push(format!(
            "<< /Length {} >>\nstream\n{stream}\nendstream",
            stream.len()
        ));
    }
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::with_capacity(objects.len());
    for (index, object) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{object}\nendobj\n", index + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for offset in offsets {
        pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

fn rate(covered: f64, total: f64) -> f64 {
    if total > 0.0 {
        covered / total
    } else {
        1.0
    }
}

fn cobertura_xml(summary: &CoverageSummary, sources: &[String]) -> String {
    if let Some(report) = &summary.cobertura {
        return report.clone();
    }
    let line_rate = rate(summary.statements_covered, summary.statements_total);
    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs());
    let mut xml = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE coverage SYSTEM \"http://cobertura.sourceforge.net/xml/coverage-04.dtd\">\n<coverage line-rate=\"{line_rate}\" branch-rate=\"0\" lines-covered=\"{}\" lines-valid=\"{}\" branches-covered=\"0\" branches-valid=\"0\" complexity=\"0\" version=\"1.0\" timestamp=\"{timestamp}\">\n  <sources>\n",
        summary.statements_covered, summary.statements_total
    );
    for source in sources {
        xml.push_str(&format!("    <source>{}</source>\n", xml_escape(source)));
    }
    xml.push_str(&format!(
        "  </sources>\n  <packages>\n    <package name=\"\" line-rate=\"{line_rate}\" branch-rate=\"0\" complexity=\"0\">\n      <classes/>\n    </package>\n  </packages>\n</coverage>\n"
    ));
    xml
}

fn coverage_html(summary: &CoverageSummary, sources: &[String]) -> String {
    let percent = |covered: f64, total: f64| 100.0 * rate(covered, total);
    format!(
        "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"><title>Code Coverage Report</title>\n<style>body{{font-family:sans-serif}}table{{border-collapse:collapse}}td,th{{border:1px solid #999;padding:4px 8px;text-align:left}}</style></head><body>\n<h1>Code Coverage Report</h1>\n<p>Source: {}</p>\n<table><tr><th>Metric</th><th>Covered</th><th>Total</th><th>Percent</th></tr>\n<tr><td>Statement</td><td>{}</td><td>{}</td><td>{:.2}%</td></tr>\n<tr><td>Function</td><td>{}</td><td>{}</td><td>{:.2}%</td></tr>\n</table>\n</body></html>\n",
        xml_escape(&sources.join(", ")),
        summary.statements_covered,
        summary.statements_total,
        percent(summary.statements_covered, summary.statements_total),
        summary.functions_covered,
        summary.functions_total,
        percent(summary.functions_covered, summary.functions_total),
    )
}

/// Write the `TestResults` and `CodeCoverageResults` files of a test task
/// from the TestResult array `runtests` returned.
pub async fn write_test_task_reports(
    runtime: &RuntimeContext,
    settings: &TestTaskSettings,
    results: &Value,
) -> BuiltinResult<()> {
    let _ = runtime;
    let rows = test_rows(results);
    for file in &settings.test_results {
        match extension(file).as_str() {
            "xml" => write_file(file, junit_xml(&rows).as_bytes()).await?,
            "html" => write_file(file, test_html(&rows).as_bytes()).await?,
            "pdf" => write_file(file, &text_pdf(&test_summary_lines(&rows))).await?,
            "mat" => write_mat(file, "results", results).await?,
            other => {
                return Err(invalid(format!(
                    "TestResults file '{file}' has the unsupported extension '.{other}'"
                )))
            }
        }
    }
    if settings.code_coverage_results.is_empty() {
        return Ok(());
    }
    let summary = coverage_summary(results).unwrap_or(CoverageSummary {
        statements_covered: 0.0,
        statements_total: 0.0,
        functions_covered: 0.0,
        functions_total: 0.0,
        cobertura: None,
        value: Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0])),
    });
    for file in &settings.code_coverage_results {
        match extension(file).as_str() {
            "xml" => {
                write_file(
                    file,
                    cobertura_xml(&summary, &settings.source_files).as_bytes(),
                )
                .await?
            }
            "html" => {
                write_file(
                    file,
                    coverage_html(&summary, &settings.source_files).as_bytes(),
                )
                .await?
            }
            "mat" => write_mat(file, "coverage", &summary.value).await?,
            other => {
                return Err(invalid(format!(
                    "CodeCoverageResults file '{file}' has the unsupported extension '.{other}'"
                )))
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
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
}
