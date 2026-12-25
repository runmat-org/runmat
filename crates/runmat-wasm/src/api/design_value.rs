//! A design value computed by an `.m` function, in a session of its own.
use runmat_core::design_value;
use runmat_filesystem::ProjectReads;
use runmat_runtime::context::{ComputationFiles, ProjectAccess};
use serde::{Deserialize, Serialize};
use std::path::Path;
use wasm_bindgen::prelude::*;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DesignValueRequest {
    /// The project's folder. The function reads the files below it and no others.
    root: String,
    /// The path and text of the function's file, then of the ones it uses.
    sources: Vec<(String, String)>,
    function: String,
    arguments: Vec<f64>,
}

/// What a call gave: its result's elements, or the function's error.
#[derive(Default, Serialize)]
struct DesignValueAnswer {
    #[serde(skip_serializing_if = "Option::is_none")]
    values: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    /// The project's files the call read or looked for ([`ProjectReads::paths`]).
    reads: Vec<String>,
}

/// Runs one call in a new computation-only session over the installed project files. The answer
/// holds the elements of its result or the function's error, and the project's files it depends
/// on. It shares no variable, path, setting or service with the page's other sessions. Stop a
/// call that runs too long by ending its worker.
#[wasm_bindgen(js_name = computeDesignValue)]
pub async fn compute_design_value(request: JsValue) -> Result<JsValue, JsValue> {
    let request: DesignValueRequest = serde_wasm_bindgen::from_value(request)
        .map_err(|error| JsValue::from_str(&format!("Invalid design value request: {error}")))?;
    runmat_runtime::builtins::wasm_registry::register_all();
    let sources = request.sources;
    let reads = ProjectReads::default();
    let files = ComputationFiles::open(
        runmat_filesystem::current_provider(),
        ProjectAccess {
            root: Path::new(&request.root),
            functions: sources.first().and_then(|(file, _)| {
                design_value::functions_folder(Path::new(file), &request.function)
            }),
            outside_code: false,
            on_disk: None,
            reads: Some(&reads),
        },
    )
    .await
    .map_err(|error| JsValue::from_str(&format!("Cannot open the project's files: {error}")))?;
    let script = design_value::value_script(&sources, &request.function, &request.arguments);
    let mut answer = DesignValueAnswer::default();
    match runmat_core::compute_numbers(files, script.clone(), |_| {}).await {
        Ok(values) => answer.values = Some(values),
        Err(error) => answer.error = Some(design_value::explain(&script, &sources, &error)),
    }
    answer.reads = reads.paths();
    serde_wasm_bindgen::to_value(&answer).map_err(|error| JsValue::from_str(&error.to_string()))
}
