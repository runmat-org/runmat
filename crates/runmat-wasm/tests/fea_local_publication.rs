#![cfg(target_arch = "wasm32")]
//! Signed-out browser workspaces publish simulation results through their own
//! local workspace transactions. The test provider implements the contract
//! that the SDK's in-memory and IndexedDB providers declare with
//! `localWorkspaceTransactions`; it has no cloud `workspaceTransfer`.

use runmat_runtime::analysis::{self, storage};
use runmat_runtime::operations::OperationContext;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_test::wasm_bindgen_test;

wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_node_experimental);

// This target uses only the workspace provider helper.
#[allow(dead_code)]
#[path = "support/symptom_regressions_shared.rs"]
mod shared;

/// A one-element steel cantilever beam with a 1 kN tip load: the smallest
/// structural linear static study the in-process solver accepts.
const BEAM_MODEL: &str = include_str!("support/fea_beam_model.json");

fn init_options() -> JsValue {
    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &JsValue::from_str("enableGpu"), &JsValue::FALSE)
        .expect("disable GPU");
    js_sys::Reflect::set(
        &options,
        &JsValue::from_str("telemetryConsent"),
        &JsValue::FALSE,
    )
    .expect("disable telemetry");
    options.into()
}

/// A signed-out runtime on the local workspace provider, with the result store
/// on that provider at the default root.
async fn signed_out_runtime() -> (runmat_wasm::RunMatWasm, JsValue) {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize the browser runtime");
    let provider = shared::test_workspace_fs_provider();
    runtime
        .set_fs_provider(provider.clone())
        .expect("select the local browser workspace");
    let installed = runmat_filesystem::current_provider();
    assert!(installed.workspace_transfer().is_none());
    assert!(installed.supports_local_async_workspace());
    assert!(
        installed.supports_workspace_transactions(),
        "a local browser workspace offers result transactions without signing in"
    );
    storage::configure_artifact_store(storage::AnalysisArtifactStoreConfig::Filesystem {
        root: storage::default_filesystem_artifact_root(),
    })
    .expect("select the browser result store");
    (runtime, provider)
}

fn beam_model() -> runmat_analysis_core::AnalysisModel {
    serde_json::from_str(BEAM_MODEL).expect("decode the beam model")
}

/// Solve the beam and stage its result in the open result transaction.
fn solve_and_stage(model: &runmat_analysis_core::AnalysisModel) -> Result<String, String> {
    let run = analysis::analysis_run_linear_static_with_options(
        model,
        runmat_analysis_fea::contracts::ComputeBackend::Cpu,
        analysis::AnalysisRunOptions::default(),
        OperationContext::new(None, None),
    )
    .map_err(|error| error.message)?
    .data;
    storage::persist_run_result(&run)?;
    Ok(run.run_id)
}

fn results_query() -> analysis::AnalysisResultsQuery {
    analysis::AnalysisResultsQuery {
        include_fields: Vec::new(),
        include_field_values: false,
        include_diagnostics: false,
        ..Default::default()
    }
}

async fn write_browser_file(provider: &JsValue, path: &str, contents: &[u8]) {
    let write: js_sys::Function = js_sys::Reflect::get(provider, &JsValue::from_str("writeFile"))
        .expect("browser filesystem writeFile")
        .dyn_into()
        .expect("writeFile is a function");
    let pending = write
        .call2(
            provider,
            &JsValue::from_str(path),
            &js_sys::Uint8Array::from(contents).into(),
        )
        .expect("write through the browser filesystem");
    JsFuture::from(js_sys::Promise::resolve(&pending))
        .await
        .expect("browser file saved");
}

#[wasm_bindgen_test(async)]
async fn signed_out_local_workspace_publishes_a_study_result_and_reads_it_back() {
    let (runtime, _provider) = signed_out_runtime().await;
    let model = beam_model();
    let run_id = storage::with_artifact_access(true, |_| solve_and_stage(&model))
        .await
        .expect("the local workspace commits the result transaction")
        .expect("solve and stage the beam result");

    // The committed result is a file of the local workspace.
    let committed = runmat_filesystem::current_provider()
        .capture_workspace(runmat_filesystem::workspace::WorkspaceCaptureRequest {
            root: "/.artifacts".into(),
            excluded_subtrees: Vec::new(),
            max_files: 4096,
            max_bytes: 256 * 1024 * 1024,
        })
        .await
        .expect("capture the result root");
    assert!(
        !committed.files.is_empty(),
        "the result transaction published files"
    );

    // The read operation behind fea.results answers from one captured snapshot.
    let results = storage::with_artifact_access(false, |_| {
        analysis::analysis_results_by_run_id_op(
            &run_id,
            results_query(),
            OperationContext::new(None, None),
        )
        .map_err(|error| error.message)
    })
    .await
    .expect("capture the result snapshot")
    .expect("read the published result");
    assert!(
        !results.data.fields.is_empty(),
        "the published run carries its result fields"
    );

    // fea.results in a program reads the same published run.
    let program =
        format!("r = fea.results(\"{run_id}\");\nassert(numel(r.fields) > 0, 'result fields');\n");
    let payload = runtime
        .execute_request_js(shared_text_request("fea_results_readback.m", &program))
        .await
        .expect("execute the read-back program");
    let error = js_sys::Reflect::get(&payload, &JsValue::from_str("error"))
        .expect("execution payload error field");
    assert!(
        error.is_null() || error.is_undefined(),
        "fea.results read-back failed: {}",
        js_sys::JSON::stringify(&error)
            .ok()
            .and_then(|text| text.as_string())
            .unwrap_or_default()
    );
}

#[wasm_bindgen_test(async)]
async fn a_result_transaction_commits_nothing_when_the_workspace_changes_first() {
    let (_runtime, provider) = signed_out_runtime().await;
    let model = beam_model();
    let outcome = storage::with_artifact_access_async(true, |scope| {
        let provider = provider.clone();
        let model = model.clone();
        async move {
            let run_id = scope.enter(|_| solve_and_stage(&model))?;
            // Another writer changes the result root after capture.
            write_browser_file(&provider, "/.artifacts/concurrent.txt", b"other writer").await;
            Ok::<_, String>(run_id)
        }
    })
    .await;
    let error = outcome.expect_err("a changed workspace refuses the stale publication");
    assert!(
        error.to_string().contains("changed during publication"),
        "{error}"
    );
    let snapshot = runmat_filesystem::current_provider()
        .capture_workspace(runmat_filesystem::workspace::WorkspaceCaptureRequest {
            root: "/.artifacts".into(),
            excluded_subtrees: Vec::new(),
            max_files: 4096,
            max_bytes: 256 * 1024 * 1024,
        })
        .await
        .expect("capture the result root");
    let paths: Vec<_> = snapshot
        .files
        .iter()
        .map(|file| file.path.display().to_string())
        .collect();
    assert_eq!(
        paths,
        vec!["concurrent.txt".to_string()],
        "no staged result file reached the workspace"
    );
}

fn shared_text_request(name: &str, text: &str) -> JsValue {
    let source = js_sys::Object::new();
    for (key, value) in [("kind", "text"), ("name", name), ("text", text)] {
        js_sys::Reflect::set(&source, &JsValue::from_str(key), &JsValue::from_str(value))
            .expect("set source field");
    }
    let request = js_sys::Object::new();
    js_sys::Reflect::set(&request, &JsValue::from_str("source"), source.as_ref())
        .expect("set source request");
    request.into()
}
