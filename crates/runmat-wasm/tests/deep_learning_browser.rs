#![cfg(target_arch = "wasm32")]

//! Browser coverage for the 0.7.3 deep learning family: the R2026a doc
//! examples of every closed API (the same scripts as the native suite in
//! runmat-vm/tests/deep_learning_builtins.rs) and every portable catalog
//! example of the layer constructors.

use runmat_builtins::{
    builtin_catalog_entry_by_name, BuiltinExampleFixture, BuiltinExampleHarness,
    BuiltinExampleVerification,
};
use serde::Deserialize;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_test::wasm_bindgen_test;

#[path = "../../runmat-vm/tests/support/deep_learning_doc_examples.rs"]
mod doc_examples;
#[path = "../../runmat-vm/tests/support/deep_learning_fixtures.rs"]
mod doc_fixtures;
#[path = "support/symptom_regressions_shared.rs"]
#[allow(dead_code)]
mod shared;

wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ExecPayload {
    error: Option<ExecError>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code)] // read through Debug in assertion messages
struct ExecError {
    message: String,
    identifier: Option<String>,
}

fn init_options() -> JsValue {
    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &JsValue::from_str("enableGpu"), &JsValue::FALSE)
        .expect("disable browser GPU for portable examples");
    js_sys::Reflect::set(
        &options,
        &JsValue::from_str("telemetryConsent"),
        &JsValue::FALSE,
    )
    .expect("disable telemetry for browser qualification");
    options.into()
}

fn text_request(name: &str, text: &str) -> JsValue {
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

async fn execute(runtime: &runmat_wasm::RunMatWasm, name: &str, program: &str) -> ExecPayload {
    serde_wasm_bindgen::from_value(
        runtime
            .execute_request_js(text_request(name, program))
            .await
            .expect("execute browser program"),
    )
    .expect("decode browser execution payload")
}

const CATALOG: &[&str] = &[
    "inputLayer",
    "dropoutLayer",
    "gruLayer",
    "convolution2dLayer",
    "maxPooling2dLayer",
    "batchNormalizationLayer",
    "flattenLayer",
    "additionLayer",
    "softmax",
    "initialize",
];

#[wasm_bindgen_test(async)]
async fn deep_learning_doc_examples_execute_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    let provider = shared::test_fs_provider();
    runtime
        .set_fs_provider(provider.clone())
        .expect("select the browser filesystem");
    for (name, contents) in doc_fixtures::doc_example_files() {
        write_browser_file(&provider, &format!("/{name}"), &contents).await;
    }
    // The importTensorFlowNetwork examples unzip their SavedModel folders
    // themselves and write their generated custom layers to the browser
    // filesystem (+Namespace in the current folder).
    for (api, script) in doc_examples::DOC_EXAMPLES
        .iter()
        .chain(doc_examples::SESSION_DOC_EXAMPLES)
        .chain(doc_examples::SESSION_DOC_EXAMPLES_NOISE)
    {
        let program = format!("cd('/');\n{script}\n{}", doc_examples::DISPLAY_CHECK);
        let payload = execute(&runtime, &format!("{api}_doc.m"), &program).await;
        assert!(
            payload.error.is_none(),
            "{api} doc example failed: {:?}",
            payload.error
        );
    }
    // trainNetwork with Plots="training-progress" draws the Training
    // Progress figure: an accuracy panel and a loss panel, each with a
    // training line and the dashed validation points. Figures do not persist
    // between executions, so one program trains and inspects the figure.
    let payload = execute(
        &runtime,
        "training_progress_panels.m",
        "rng(5); X = [randn(20,2)+2; randn(20,2)-2]; Y = categorical([ones(20,1); 2*ones(20,1)]);\n\
         layers = [featureInputLayer(2); fullyConnectedLayer(2); softmaxLayer; classificationLayer];\n\
         options = trainingOptions('sgdm', MaxEpochs=3, MiniBatchSize=10, Verbose=false, ...\n\
             ValidationData={X,Y}, ValidationFrequency=4, Plots='training-progress');\n\
         net = trainNetwork(X, Y, layers, options);\n\
         f = findobj('Type','figure','Name','Training Progress');\n\
         assert(~isempty(f), 'no Training Progress figure');\n\
         ax = findobj(f(end),'Type','axes');\n\
         assert(numel(ax) == 2, sprintf('%d panels', numel(ax)));\n\
         for k = 1:2\n\
             lines = findobj(ax(k),'Type','line');\n\
             assert(numel(lines) >= 2, sprintf('panel %d has %d lines', k, numel(lines)));\n\
             dashed = false;\n\
             for j = 1:numel(lines)\n\
                 dashed = dashed || strcmp(get(lines(j),'LineStyle'), '--');\n\
             end\n\
             assert(dashed, 'no dashed validation line');\n\
         end\n\
         l1 = string(get(get(ax(1),'YLabel'),'String')); l2 = string(get(get(ax(2),'YLabel'),'String'));\n\
         assert((l1 == \"Accuracy (%)\" && l2 == \"Loss\") || (l1 == \"Loss\" && l2 == \"Accuracy (%)\"), l1 + \", \" + l2);\n",
    )
    .await;
    assert!(
        payload.error.is_none(),
        "training-progress panels: {:?}",
        payload.error
    );
}

#[wasm_bindgen_test(async)]
async fn bert_tokenizer_examples_execute_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    for (api, script) in doc_examples::BERT_TOKENIZER_EXAMPLES {
        let program = format!("{script}\n{}", doc_examples::DISPLAY_CHECK);
        let payload = execute(&runtime, &format!("{api}_bert.m"), &program).await;
        assert!(
            payload.error.is_none(),
            "{api} example failed: {:?}",
            payload.error
        );
    }
}

#[wasm_bindgen_test(async)]
async fn bert_names_the_install_command_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    let program = r#"
try
    net = bert(Model="large");
    error("bert returned a network without an installed model");
catch err
    assert(contains(err.message, "runmat models install bert --model large"), err.message);
    assert(strcmp(err.identifier, "RunMat:bert:ModelNotInstalled"), err.identifier);
end
try
    net = bert(Model="huge");
    error("bert accepted an unknown model");
catch err
    assert(strcmp(err.identifier, "RunMat:bert:InvalidModel"), err.identifier);
end
"#;
    let payload = execute(&runtime, "bert_missing.m", program).await;
    assert!(payload.error.is_none(), "bert failed: {:?}", payload.error);
}

#[wasm_bindgen_test(async)]
async fn deep_learning_layer_catalog_examples_execute_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    for name in CATALOG {
        let entry = builtin_catalog_entry_by_name(name)
            .unwrap_or_else(|| panic!("{name} has a catalog entry"));
        let mut ran = 0usize;
        for example in entry.documentation.examples {
            if !matches!(
                example.harness,
                BuiltinExampleHarness::Portable | BuiltinExampleHarness::Browser
            ) || example.fixture != BuiltinExampleFixture::None
            {
                continue;
            }
            let file = format!("{}_{}.m", name, example.id.replace(['-', '.'], "_"));
            let program = match example.verification {
                BuiltinExampleVerification::Succeeds => example.program.to_string(),
                BuiltinExampleVerification::Assertions { source } => {
                    format!("{}\n{}\n", example.program, source)
                }
                _ => continue,
            };
            let payload = execute(&runtime, &file, &program).await;
            assert!(
                payload.error.is_none(),
                "{name} example {} failed: {:?}",
                example.id,
                payload.error
            );
            ran += 1;
        }
        assert!(
            ran > 0,
            "{name} has no portable example to run in the browser"
        );
    }
}

/// importONNXNetwork and importONNXLayers examples 2-3: squeezenet reads the
/// installed SqueezeNet fixture files from /runmat/models, the browser's
/// model folder, then exports to ONNX and imports back.
#[wasm_bindgen_test(async)]
async fn squeezenet_onnx_round_trip_doc_examples_execute_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    let provider = shared::test_fs_provider();
    runtime
        .set_fs_provider(provider.clone())
        .expect("select the browser filesystem");
    for (name, contents) in doc_fixtures::squeezenet_model_files() {
        write_browser_file(&provider, &format!("/runmat/models/{name}"), &contents).await;
    }
    for (api, script) in doc_examples::SQUEEZENET_DOC_EXAMPLES {
        let program = format!("cd('/');\n{script}\n{}", doc_examples::DISPLAY_CHECK);
        let payload = execute(&runtime, &format!("{api}_squeezenet.m"), &program).await;
        assert!(
            payload.error.is_none(),
            "{api} squeezenet example failed: {:?}",
            payload.error
        );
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

/// unzip publishes every file entry of a folder archive through the browser
/// filesystem (the importTensorFlowNetwork examples unzip a SavedModel).
#[wasm_bindgen_test(async)]
async fn unzip_publishes_folder_archive_files_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    let provider = shared::test_fs_provider();
    runtime
        .set_fs_provider(provider.clone())
        .expect("select the browser filesystem");
    write_browser_file(
        &provider,
        "/digitsDAGnet.zip",
        &doc_fixtures::digits_dag_net_saved_model_zip(),
    )
    .await;
    let payload = execute(
        &runtime,
        "unzip_probe.m",
        "cd('/'); files = unzip('digitsDAGnet.zip');",
    )
    .await;
    let read_dir: js_sys::Function = js_sys::Reflect::get(&provider, &JsValue::from_str("readDir"))
        .expect("readDir")
        .dyn_into()
        .expect("readDir is a function");
    let listing = read_dir
        .call1(&provider, &JsValue::from_str("/digitsDAGnet"))
        .expect("list the extracted folder");
    let listing = js_sys::JSON::stringify(&listing)
        .map(String::from)
        .unwrap_or_default();
    assert!(payload.error.is_none(), "unzip failed: {:?}", payload.error);
    assert!(
        listing.contains("saved_model.pb") && listing.contains("variables"),
        "extracted folder: {listing}"
    );
    let payload = execute(
        &runtime,
        "unzip_probe_exist.m",
        "assert(exist('/digitsDAGnet/saved_model.pb','file') == 2);",
    )
    .await;
    assert!(payload.error.is_none(), "{:?} ({listing})", payload.error);
}

/// Builtins calling methods of user classes loaded from class files:
/// minibatchqueue, readall, subset, partition and shuffle over custom
/// datastores (the scripts the native VM suite runs), and feval, arrayfun
/// and cellfun calling a method of an ordinary user class.
#[wasm_bindgen_test(async)]
async fn custom_class_scripts_execute_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    let provider = shared::test_fs_provider();
    runtime
        .set_fs_provider(provider.clone())
        .expect("select the browser filesystem");
    let scripts = [
        (
            "mbq",
            doc_examples::MINIBATCHQUEUE_READS_CUSTOM_DATASTORES_LAZILY,
        ),
        (
            "subsettable",
            doc_examples::MINIBATCHQUEUE_READS_A_SUBSETTABLE_CUSTOM_DATASTORE,
        ),
        ("methods", doc_examples::BUILTINS_CALL_USER_CLASS_METHODS),
    ];
    let mut failures = Vec::new();
    for (folder, script) in scripts {
        // The browser session loads classes from class files: each classdef
        // of the script becomes /<folder>/<Name>.m and the statements run
        // in that folder.
        let mut parts = script.split("\nclassdef ");
        let statements = parts.next().expect("script statements");
        for class in parts {
            let name = class
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .next()
                .expect("class name");
            write_browser_file(
                &provider,
                &format!("/{folder}/{name}.m"),
                format!("classdef {class}").as_bytes(),
            )
            .await;
        }
        let program = format!("cd('/{folder}');\n{statements}");
        let payload = execute(&runtime, &format!("{folder}_classes.m"), &program).await;
        if let Some(error) = payload.error {
            failures.push(format!("{folder}: {error:?}"));
        }
    }
    assert!(failures.is_empty(), "custom class scripts: {failures:?}");
}

/// An indexing error raised through a variable that shadows a function
/// (here `single`, a dlarray) carries the statement's source location.
#[wasm_bindgen_test(async)]
async fn shadowed_function_index_error_has_a_source_location() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    let payload: serde_json::Value = serde_wasm_bindgen::from_value(
        runtime
            .execute_request_js(text_request(
                "shadowed_index.m",
                "single = dlarray(5);\nI = uint8(magic(4));\ny = single(I);\n",
            ))
            .await
            .expect("execute browser program"),
    )
    .expect("decode browser execution payload");
    let error = &payload["error"];
    assert_eq!(
        error["identifier"].as_str(),
        Some("RunMat:IndexOutOfBounds"),
        "{error}"
    );
    assert_eq!(error["span"]["line"].as_u64(), Some(3), "{error}");
}
