use super::super::{
    issue_rows::{Row, Rows},
    names,
};
use super::invalid;
use crate::{
    builtins::{common::fs::path_to_string, table::TABLE_CLASS},
    context::RuntimeContext,
    BuiltinResult,
};
use runmat_value::{ObjectInstance, Value};
use std::{collections::HashSet, path::Path};

pub(super) async fn select<'a>(
    runtime: &RuntimeContext,
    report: &'a ObjectInstance,
    selector: &'a Value,
    filenames: Option<&Value>,
    paths: &[String],
) -> BuiltinResult<Vec<Row<'a>>> {
    let original = Rows::from_table(
        report
            .property("Issues")
            .ok_or_else(|| invalid("report has no active issue table"))?,
    )?;
    if matches!(selector, Value::Object(table) if table.is_class(TABLE_CLASS)) {
        if filenames.is_some() {
            return Err(invalid(
                "a table selection does not take a filename argument",
            ));
        }
        let inventory = original.iter().collect::<BuiltinResult<HashSet<_>>>()?;
        let mut seen = HashSet::new();
        let mut result = Vec::new();
        for row in Rows::from_table(selector)?.iter() {
            let row = row?;
            if !inventory.contains(&row) {
                return Err(invalid(
                    "every selected issue must occur in the report's Issues table",
                ));
            }
            if seen.insert(row) {
                result.push(row);
            }
        }
        return Ok(result);
    }
    let checks = names(selector)?
        .into_iter()
        .map(|check| check.to_ascii_uppercase())
        .collect::<HashSet<_>>();
    let mut files = HashSet::new();
    if let Some(value) = filenames {
        for name in names(value)? {
            let path = Path::new(&name);
            if path.extension().is_some_and(|extension| {
                extension.eq_ignore_ascii_case("mlx") || extension.eq_ignore_ascii_case("mlapp")
            }) {
                continue;
            }
            files.insert(find_report_file(runtime, path, paths).await?);
        }
    }
    let mut result = Vec::new();
    for row in original.iter() {
        let row = row?;
        if checks.contains(&row.check.to_ascii_uppercase())
            && (filenames.is_none() || files.contains(row.path))
        {
            result.push(row);
        }
    }
    Ok(result)
}

async fn find_report_file<'a>(
    runtime: &RuntimeContext,
    path: &Path,
    paths: &'a [String],
) -> BuiltinResult<&'a str> {
    let canonical = runtime
        .scope(runmat_filesystem::canonicalize_async(path))
        .await;
    if let Ok(canonical) = canonical {
        let canonical = path_to_string(&canonical);
        if let Some(exact) = paths.iter().find(|candidate| **candidate == canonical) {
            return Ok(exact.as_str());
        }
    }
    let mut matches = paths.iter().filter(|candidate| {
        let candidate = Path::new(candidate.as_str());
        candidate == path || (path.is_relative() && candidate.ends_with(path))
    });
    match (matches.next(), matches.next()) {
        (Some(only), None) => Ok(only.as_str()),
        (None, _) => Err(invalid(format_args!(
            "'{}' is not in the report's Files",
            path.display()
        ))),
        _ => Err(invalid(format_args!(
            "'{}' names more than one checked file",
            path.display()
        ))),
    }
}
