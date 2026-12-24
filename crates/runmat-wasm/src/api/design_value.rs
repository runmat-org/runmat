//! A design value computed by an `.m` function, in a session of its own.
use serde::Deserialize;
use std::path::PathBuf;
use wasm_bindgen::prelude::*;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DesignValueRequest {
    /// The project's folder. The function reads the files below it and no others.
    root: String,
    /// The folder the function is found from.
    folder: String,
    /// The call, as one expression.
    call: String,
}

/// Runs one call in a new computation-only session over the installed project files, and returns
/// the elements of its result. It shares no variable, path, setting or service with the page's
/// other sessions. Stop a call that runs too long by ending its worker.
#[wasm_bindgen(js_name = computeDesignValue)]
pub async fn compute_design_value(request: JsValue) -> Result<Vec<f64>, JsValue> {
    let request: DesignValueRequest = serde_wasm_bindgen::from_value(request)
        .map_err(|error| JsValue::from_str(&format!("Invalid design value request: {error}")))?;
    runmat_runtime::builtins::wasm_registry::register_all();
    let folder = PathBuf::from(request.folder);
    let files = runmat_runtime::context::ComputationFiles::project(
        runmat_filesystem::current_provider(),
        &PathBuf::from(request.root),
        Some(&folder),
    )
    .await
    .map_err(|error| JsValue::from_str(&format!("Cannot open the project's files: {error}")))?;
    runmat_core::compute_numbers(files, request.call, |_| {})
        .await
        .map_err(|error| JsValue::from_str(&error.to_string()))
}
