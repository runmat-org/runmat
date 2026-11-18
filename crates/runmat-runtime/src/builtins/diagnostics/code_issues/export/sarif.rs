//! Convert canonical report tables to SARIF without rereading any source file.
use std::path::{Component, Path};

use runmat_filesystem::FsPathNamespace;
use runmat_value::{ObjectInstance, StringElement, StructValue, Value};
use serde_json::{json, Value as Json};
use url::Url;

use super::{error, text, BuiltinResult, RuntimeContext, StagedCpuCooperation, NAME};
use crate::builtins::table::{table_height, table_variables_ref, TABLE_CLASS};

const SOURCE_ROOT: &str = "%SRCROOT%";

fn property<'a>(report: &'a ObjectInstance, name: &str) -> BuiltinResult<&'a Value> {
    report
        .property(name)
        .ok_or_else(|| error(format_args!("report is missing {name}")))
}

fn text_column<'a>(
    table: &'a StructValue,
    name: &str,
    height: usize,
) -> BuiltinResult<&'a [StringElement]> {
    match table.fields.get(name) {
        Some(Value::StringArray(array)) if array.shape() == [height, 1] => Ok(array.data()),
        _ => Err(error(format_args!("invalid report column {name}"))),
    }
}

fn extent_column<'a>(
    table: &'a StructValue,
    name: &str,
    height: usize,
) -> BuiltinResult<&'a [f64]> {
    match table.fields.get(name) {
        Some(Value::Tensor(array)) if array.shape() == [height, 1] => array
            .as_f64_slice()
            .ok_or_else(|| error(format_args!("invalid report column {name}"))),
        _ => Err(error(format_args!("invalid report column {name}"))),
    }
}

fn element(value: &StringElement) -> BuiltinResult<&str> {
    value
        .as_str()
        .ok_or_else(|| error("report contains missing text"))
}

fn from_segments(path: &Path) -> BuiltinResult<Url> {
    let mut url = Url::parse("file:///").expect("canonical file URI root");
    {
        let mut segments = url
            .path_segments_mut()
            .expect("file URI supports path segments");
        // Preserve reserved path characters as bytes, not URL delimiters.
        for component in path.components() {
            match component {
                Component::RootDir | Component::CurDir => {}
                Component::Normal(name) => {
                    segments.push(
                        name.to_str()
                            .ok_or_else(|| error("path component is not text"))?,
                    );
                }
                _ => return Err(error("report path is not normalized")),
            }
        }
    }
    Ok(url)
}

fn absolute_file(path: &Path, namespace: FsPathNamespace) -> BuiltinResult<Url> {
    if !namespace.is_absolute(path) {
        return Err(error("report contains a non-absolute source path"));
    }
    if namespace == FsPathNamespace::VirtualRooted || cfg!(target_arch = "wasm32") {
        return from_segments(path);
    }
    #[cfg(not(target_arch = "wasm32"))]
    return Url::from_file_path(path)
        .map_err(|()| error("cannot express source path as a file URI"));
    #[cfg(target_arch = "wasm32")]
    return Err(error("cannot express source path as a file URI"));
}

fn artifact(path: &Path, root: Option<&Path>, namespace: FsPathNamespace) -> BuiltinResult<Json> {
    if let Some(relative) = root.and_then(|root| path.strip_prefix(root).ok()) {
        let relative = from_segments(relative)?;
        let path = relative.path().trim_start_matches('/');
        // A colon in the first segment can otherwise be parsed as a scheme.
        let uri = if path
            .split('/')
            .next()
            .is_some_and(|segment| segment.contains(':'))
        {
            format!("./{path}")
        } else {
            path.to_owned()
        };
        return Ok(json!({"uri": uri, "uriBaseId": SOURCE_ROOT}));
    }
    Ok(json!({"uri": absolute_file(path, namespace)?.as_str()}))
}

fn region(values: [f64; 4]) -> BuiltinResult<Option<Json>> {
    if values.iter().all(|value| value.is_nan()) {
        return Ok(None);
    }
    if !values.iter().all(|value| {
        value.is_finite() && value.fract() == 0. && *value >= 1. && *value < (1_u64 << 53) as f64
    }) {
        return Err(error("report contains invalid source coordinates"));
    }
    let [start_line, end_line, start_column, end_column] = values.map(|value| value as u64);
    if (end_line, end_column) < (start_line, start_column) {
        return Err(error("report source end precedes its start"));
    }
    Ok(Some(json!({
        "startLine": start_line, "endLine": end_line,
        "startColumn": start_column, "endColumn": end_column + 1,
    })))
}

async fn append(
    value: &Value,
    suppressed: bool,
    root: Option<&Path>,
    namespace: FsPathNamespace,
    cooperation: &mut StagedCpuCooperation<'_>,
    results: &mut Vec<Json>,
) -> BuiltinResult<()> {
    let Value::Object(table) = value else {
        return Err(error("invalid issue table"));
    };
    if !table.is_class(TABLE_CLASS) {
        return Err(error("expected an issue table"));
    }
    let height = table_height(table)?;
    let fields =
        table_variables_ref(table)?.ok_or_else(|| error("empty issue column inventory"))?;
    let check = text_column(fields, "CheckID", height)?;
    let severity = text_column(fields, "Severity", height)?;
    let message = text_column(fields, "Description", height)?;
    let path = text_column(fields, "FullFilename", height)?;
    let [start_line, end_line, start_column, end_column] =
        ["LineStart", "LineEnd", "ColumnStart", "ColumnEnd"]
            .map(|name| extent_column(fields, name, height));
    let (start_line, end_line, start_column, end_column) =
        (start_line?, end_line?, start_column?, end_column?);
    for index in 0..height {
        let level = match element(&severity[index])? {
            "error" => "error",
            "warning" => "warning",
            "info" => "note",
            _ => return Err(error("invalid issue severity")),
        };
        let path = Path::new(element(&path[index])?);
        let mut location = json!({"artifactLocation": artifact(path, root, namespace)?});
        if let Some(region) = region([
            start_line[index],
            end_line[index],
            start_column[index],
            end_column[index],
        ])? {
            location["region"] = region;
        }
        let mut result = json!({
            "ruleId": element(&check[index])?, "level": level,
            "message": {"text": element(&message[index])?},
            "locations": [{"physicalLocation": location}],
        });
        if suppressed {
            result["suppressions"] = json!([{"kind": "inSource"}]);
        }
        results.push(result);
        cooperation.completed(1).await?;
    }
    Ok(())
}

pub(super) async fn encode(
    runtime: &RuntimeContext,
    report: &ObjectInstance,
    root: Option<&Path>,
    namespace: FsPathNamespace,
) -> BuiltinResult<Vec<u8>> {
    let date = crate::dispatcher::call_builtin_async_with_outputs_in_context(
        runtime,
        "string",
        std::slice::from_ref(property(report, "Date")?),
        1,
    )
    .await?;
    let mut cooperation = StagedCpuCooperation::new(Some(runtime), NAME);
    let mut results = Vec::new();
    for (property_name, suppressed) in [("Issues", false), ("SuppressedIssues", true)] {
        append(
            property(report, property_name)?,
            suppressed,
            root,
            namespace,
            &mut cooperation,
            &mut results,
        )
        .await?;
    }
    let mut run = json!({
        "tool": {"driver": {"name": "RunMat Code Analyzer"}},
        "columnKind": "unicodeCodePoints",
        "results": results,
    });
    if let Some(root) = root {
        let mut root_uri = absolute_file(root, namespace)?;
        root_uri
            .path_segments_mut()
            .expect("file URI supports path segments")
            .pop_if_empty()
            .push("");
        run["originalUriBaseIds"] = json!({(SOURCE_ROOT): {"uri": root_uri.as_str()}});
    }
    serde_json::to_vec_pretty(&json!({
        "version": "2.1.0",
        "properties": {
            "Date": text(date.value())?,
            "Release": text(property(report, "Release")?)?,
            "CodeAnalyzerConfiguration": text(property(report, "CodeAnalyzerConfiguration")?)?,
        },
        "runs": [run],
    }))
    .map_err(|source| error(source))
}
