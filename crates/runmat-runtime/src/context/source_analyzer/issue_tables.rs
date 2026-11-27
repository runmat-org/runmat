//! Project analyzer facts into ordinary RunMat tables without changing the
//! diagnostic inventory used by the core checker.
use super::{
    AnalyzedSource, AnalyzerDiagnostic, AnalyzerSeverity, AnalyzerSuppressionScope, RuntimeContext,
};
use crate::{
    builtins::{common::fs::path_to_string, table::table_from_columns},
    execution::RootedValue,
    BuiltinResult, GpuGatherRetry, RuntimeError,
};
use runmat_value::{StringArray, Tensor, Value};
use std::{collections::HashSet, path::Path};

const NAME: &str = "codeIssues";

#[derive(Clone, Copy)]
struct Row<'a> {
    file: &'a Path,
    detail: &'a AnalyzerDiagnostic,
}

fn failed(detail: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("{NAME}: {detail}"))
        .with_builtin(NAME)
        .with_identifier("RunMat:CodeAnalyzer:IssueProjectionFailed")
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build()
}

fn text_column(rows: &[Row<'_>], get: impl Fn(Row<'_>) -> String) -> BuiltinResult<Value> {
    StringArray::new(rows.iter().copied().map(get).collect(), vec![rows.len(), 1])
        .map(Value::StringArray)
        .map_err(failed)
}

/// Severity, Fixability and CheckID are categorical columns, as in MATLAB's
/// issue tables; their categories are the distinct values present.
fn category_column(rows: &[Row<'_>], get: impl Fn(Row<'_>) -> String) -> BuiltinResult<Value> {
    let labels = text_column(rows, get)?;
    crate::builtins::table::categorical_from_args(crate::call::FunctionArgumentView::from_slice(&[
        labels,
    ]))
}

fn extent_column(
    rows: &[Row<'_>],
    get: impl Fn(super::AnalyzerLocation) -> usize,
) -> BuiltinResult<Value> {
    Tensor::new(
        rows.iter()
            .map(|row| {
                row.detail
                    .location
                    .map_or(f64::NAN, |location| get(location) as f64)
            })
            .collect(),
        vec![rows.len(), 1],
    )
    .map(Value::Tensor)
    .map_err(failed)
}

type Columns = Vec<(&'static str, Value)>;

fn table(
    runtime: &RuntimeContext,
    rows: &[Row<'_>],
    suppressed: bool,
) -> BuiltinResult<RootedValue> {
    let _scope = runtime.enter();
    let mut columns: Columns = vec![
        (
            "Location",
            text_column(rows, |row| {
                row.file
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path_to_string(row.file))
            })?,
        ),
        (
            "Severity",
            category_column(rows, |row| {
                match row.detail.severity {
                    AnalyzerSeverity::Error => "error",
                    AnalyzerSeverity::Warning => "warning",
                    AnalyzerSeverity::Information | AnalyzerSeverity::Help => "info",
                }
                .into()
            })?,
        ),
        (
            "Fixability",
            category_column(rows, |row| {
                if row.detail.replacement.is_some() {
                    "auto"
                } else {
                    "manual"
                }
                .into()
            })?,
        ),
        (
            "Description",
            text_column(rows, |row| row.detail.message.clone())?,
        ),
    ];
    if suppressed {
        columns.push((
            "Suppression",
            text_column(rows, |row| {
                match row.detail.suppression.map(|value| value.scope) {
                    Some(AnalyzerSuppressionScope::Line) => "line directive",
                    Some(AnalyzerSuppressionScope::File) => "file directive",
                    None => "",
                }
                .into()
            })?,
        ));
    }
    columns.extend([
        (
            "CheckID",
            category_column(rows, |row| row.detail.code.clone())?,
        ),
        (
            "LineStart",
            extent_column(rows, |location| location.start_line)?,
        ),
        (
            "LineEnd",
            extent_column(rows, |location| location.end_line)?,
        ),
        (
            "ColumnStart",
            extent_column(rows, |location| location.start_column)?,
        ),
        (
            "ColumnEnd",
            extent_column(rows, super::AnalyzerLocation::inclusive_end_column)?,
        ),
        (
            "FullFilename",
            text_column(rows, |row| path_to_string(row.file))?,
        ),
    ]);
    let (names, values) = columns
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value))
        .unzip();
    RootedValue::in_context(table_from_columns(names, values)?, runtime)
}

impl RuntimeContext {
    /// Form the ordinary and suppressed issue tables from the selected
    /// analyzer's reports. Retain original paths for reached helper files.
    pub fn analyzer_issue_tables(
        &self,
        reports: &[AnalyzedSource],
    ) -> BuiltinResult<[RootedValue; 2]> {
        crate::context::host_allocation::require_unbounded_workspace(
            Some(self),
            NAME,
            "source issue table construction has no finite workspace bound",
        )?;
        let mut ordinary = Vec::new();
        let mut suppressed = Vec::new();
        let mut seen = HashSet::new();
        for report in reports {
            for detail in &report.diagnostics {
                let file = detail.source.as_deref().unwrap_or(&report.path);
                // More than one selected primary can reach the same helper.
                // Keep the first occurrence of each identical source issue.
                if !seen.insert((
                    file,
                    &detail.code,
                    &detail.message,
                    detail.location,
                    detail.severity,
                    detail.replacement.is_some(),
                    detail.suppression,
                )) {
                    continue;
                }
                let output = if detail.suppression.is_some() {
                    &mut suppressed
                } else {
                    &mut ordinary
                };
                output.push(Row { file, detail });
            }
        }
        Ok([
            table(self, &ordinary, false)?,
            table(self, &suppressed, true)?,
        ])
    }
}
