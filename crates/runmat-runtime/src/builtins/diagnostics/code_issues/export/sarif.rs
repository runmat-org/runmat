//! Convert canonical report tables to SARIF without rereading any source file.
use std::path::{Component, Path};

use runmat_filesystem::FsPathNamespace;
use runmat_value::{ObjectInstance, Value};
use serde_json::{json, Value as Json};
use url::Url;

use super::{
    error,
    report::{property, Rows, Severity},
    text, BuiltinResult, RuntimeContext, StagedCpuCooperation, NAME,
};

const SOURCE_ROOT: &str = "%SRCROOT%";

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

async fn append(
    value: &Value,
    suppressed: bool,
    root: Option<&Path>,
    namespace: FsPathNamespace,
    cooperation: &mut StagedCpuCooperation<'_>,
    results: &mut Vec<Json>,
) -> BuiltinResult<()> {
    for row in Rows::from_table(value)?.iter() {
        let row = row?;
        let level = match row.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Information => "note",
        };
        let path = Path::new(row.path);
        let mut location = json!({"artifactLocation": artifact(path, root, namespace)?});
        if let Some(region) = row.region {
            location["region"] = json!({
                "startLine": region.start_line, "endLine": region.end_line,
                "startColumn": region.start_column, "endColumn": region.inclusive_end_column + 1,
            });
        }
        let mut result = json!({
            "ruleId": row.check, "level": level,
            "message": {"text": row.message},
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
    let Value::StringArray(files) = property(report, "Files")? else {
        return Err(error("report Files property is not a string array"));
    };
    let mut artifacts = Vec::with_capacity(files.data().len());
    for file in files.data() {
        let file = file
            .as_str()
            .ok_or_else(|| error("report contains a missing source path"))?;
        let location = artifact(Path::new(file), root, namespace)?;
        artifacts.push(json!({"location": location}));
        cooperation.completed(1).await?;
    }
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
        "artifacts": artifacts,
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
