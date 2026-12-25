//! A design value computed by an `.m` function, in a session of its own.
use runmat_core::design_value;
use serde::Deserialize;
use std::path::{Path, PathBuf};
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

/// Runs one call in a new computation-only session over the installed project files, and returns
/// the elements of its result. It shares no variable, path, setting or service with the page's
/// other sessions. Stop a call that runs too long by ending its worker.
#[wasm_bindgen(js_name = computeDesignValue)]
pub async fn compute_design_value(request: JsValue) -> Result<Vec<f64>, JsValue> {
    let request: DesignValueRequest = serde_wasm_bindgen::from_value(request)
        .map_err(|error| JsValue::from_str(&format!("Invalid design value request: {error}")))?;
    runmat_runtime::builtins::wasm_registry::register_all();
    let sources = request.sources;
    let folder = sources
        .first()
        .and_then(|(file, _)| design_value::functions_folder(Path::new(file), &request.function));
    let files = runmat_runtime::context::ComputationFiles::project(
        runmat_filesystem::current_provider(),
        &PathBuf::from(request.root),
        folder,
    )
    .await
    .map_err(|error| JsValue::from_str(&format!("Cannot open the project's files: {error}")))?;
    let script = design_value::value_script(&sources, &request.function, &request.arguments);
    runmat_core::compute_numbers(files, script.clone(), |_| {})
        .await
        .map_err(|error| JsValue::from_str(&design_value::explain(&script, &sources, &error)))
}
