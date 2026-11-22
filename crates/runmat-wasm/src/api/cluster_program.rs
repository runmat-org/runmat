//! Browser selection, interop admission, and JS encoding for cluster programs.
use runmat_config::runtime::ClusterRuntimePolicy;
use runmat_core::cluster_settings::{self, CompiledClusterProgram};
use runmat_filesystem::{
    pinned::{InputSnapshotReference, RunInputSelection},
    CapturedReadScope,
};
use std::path::Path;
use wasm_bindgen::prelude::*;

#[wasm_bindgen(js_name = prepareClusterProgram)]
pub async fn prepare_cluster_program(
    source_path: String,
    function: Option<String>,
) -> Result<JsValue, JsValue> {
    let (read, paths) =
        CapturedReadScope::capture(&[Path::new(&source_path), Path::new(".")], None)
            .map_err(error)?;
    let compiled =
        cluster_settings::prepare_program_in_read_scope(&read, &paths[0], function.as_deref())
            .await
            .map_err(error)?;
    encode_project_program(compiled)
}

/// Resolve the project and compile through the same retained immutable input
/// authority. An absent snapshot or provider is an error, not a live read.
#[wasm_bindgen(js_name = prepareCapturedClusterProgram)]
pub async fn prepare_captured_cluster_program(
    source_path: String,
    function: Option<String>,
    snapshot: JsValue,
) -> Result<JsValue, JsValue> {
    let snapshot: InputSnapshotReference =
        serde_wasm_bindgen::from_value(snapshot).map_err(error)?;
    let (original, paths) =
        CapturedReadScope::capture(&[Path::new(&source_path), Path::new(".")], None)
            .map_err(error)?;
    let provider = original
        .pin_selected_inputs(RunInputSelection::Snapshot(snapshot))
        .map_err(error)?;
    let scope = original.pinned(provider).map_err(error)?;
    if paths[0].to_str().is_none() {
        return Err(error("captured cluster source path is not UTF-8"));
    }
    let compiled =
        cluster_settings::prepare_captured_program(&scope, &paths[0], function.as_deref())
            .await
            .map_err(error)?;
    encode_project_program(compiled)
}

pub(super) fn encode_project_program(program: CompiledClusterProgram) -> Result<JsValue, JsValue> {
    crate::runtime::settings::validate_browser_interop(&program.envelope().manifest.interop)
        .map_err(error)?;
    let artifacts = program.into_artifacts().map_err(error)?;
    let result = js_sys::Object::new();
    js_sys::Reflect::set(
        &result,
        &"bundleArchive".into(),
        &js_sys::Uint8Array::from(artifacts.bundle_archive.as_slice()),
    )?;
    js_sys::Reflect::set(
        &result,
        &"descriptor".into(),
        &js_sys::Uint8Array::from(artifacts.descriptor.as_slice()),
    )?;
    Ok(result.into())
}

fn error(error: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&error.to_string())
}

/// Attach real project-only settings before serializing/encrypting a selected
/// Graph Program. Different compiled language/foreign semantics are rejected.
#[wasm_bindgen(js_name = prepareClusterGraph)]
pub fn prepare_cluster_graph(program_json: Vec<u8>, project: JsValue) -> Result<Vec<u8>, JsValue> {
    if program_json.len() as u64 > runmat_execution::resource::MAX_GRAPH_PROGRAM_WIRE_BYTES {
        return Err(JsValue::from_str(
            "Graph Program exceeds its wire-size limit",
        ));
    }
    let project: runmat_config::runtime::HostConfigDocument =
        serde_wasm_bindgen::from_value(project).map_err(error)?;
    let policy = ClusterRuntimePolicy::from_project_document(&project.source, project.format)
        .map_err(error)?;
    let graph: runmat_execution_artifact::GraphExecutionRequest =
        serde_json::from_slice(&program_json).map_err(error)?;
    let graph = cluster_settings::prepare_graph_for_cluster(graph, &policy).map_err(error)?;
    serde_json::to_vec(&graph).map_err(error)
}
