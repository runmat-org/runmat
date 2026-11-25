//! Remote file locations in the browser (worker, synchronous requests).
//!
//! - `runmat-server://`: runs when `RUNMAT_TEST_BROWSER_SERVER_URL` was set at
//!   build time to a CORS-enabled project server for `acme/wing`, such as the
//!   one `remote_location_builtins::serve_project_for_browser_tests` starts.
//! - `s3://` and `gs://`: runs when `RUNMAT_TEST_BROWSER_SIGN_SERVER_URL`,
//!   `…_SIGN_TOKEN` and `…_SIGN_PROJECT` name a RunMat server that signs for
//!   buckets `rmtest` (read-write) and, on S3, `rmro` (read-only), such as the
//!   private server's `storage_sign::serve_storage_signing_for_browser_tests`
//!   over CORS-enabled emulators.
//! - `wasbs://`: runs when `RUNMAT_TEST_BROWSER_AZURE_ENDPOINT` (for example
//!   `http://127.0.0.1:10000/devstoreaccount1`) and `…_AZURE_SAS` name a
//!   CORS-enabled account with container `rmtest`.
//! - Remote run inputs through a session (`remoteInputEntries`, then a run
//!   that reads the pinned versions): `wasbs://` with the Azure settings;
//!   `s3://` with the signing settings, and must list when
//!   `RUNMAT_TEST_BROWSER_S3_EXPOSES_ETAG` is set (a bucket whose CORS rule
//!   exposes ETag); otherwise it must fail with the message naming that rule.
#![cfg(target_arch = "wasm32")]

use std::rc::Rc;
use std::sync::Arc;

use runmat_filesystem::remote_location::credentials::set_remote_setting;
use runmat_filesystem::{self as vfs, MemoryFsProvider};
use runmat_runtime::context::RuntimeContext;
use runmat_runtime::execution::RuntimeExecutionService;
use runmat_value::Value;
use serde::Serialize;
use wasm_bindgen_test::{wasm_bindgen_test, wasm_bindgen_test_configure};

wasm_bindgen_test_configure!(run_in_worker);

const SERVER: Option<&str> = option_env!("RUNMAT_TEST_BROWSER_SERVER_URL");
const SIGN_SERVER: Option<&str> = option_env!("RUNMAT_TEST_BROWSER_SIGN_SERVER_URL");
const SIGN_TOKEN: Option<&str> = option_env!("RUNMAT_TEST_BROWSER_SIGN_TOKEN");
const SIGN_PROJECT: Option<&str> = option_env!("RUNMAT_TEST_BROWSER_SIGN_PROJECT");
const AZURE_ENDPOINT: Option<&str> = option_env!("RUNMAT_TEST_BROWSER_AZURE_ENDPOINT");
const AZURE_SAS: Option<&str> = option_env!("RUNMAT_TEST_BROWSER_AZURE_SAS");
const S3_EXPOSES_ETAG: Option<&str> = option_env!("RUNMAT_TEST_BROWSER_S3_EXPOSES_ETAG");

fn text(value: &Value) -> String {
    String::try_from(value).unwrap_or_else(|_| format!("{value:?}"))
}

async fn call(context: &RuntimeContext, name: &str, args: &[Value]) -> Result<Value, String> {
    runmat_runtime::call_builtin_async_in_context(context, name, args)
        .await
        .map(|value| value.value().clone())
        .map_err(|err| format!("{name}: {}", err.message()))
}

/// Each function in the browser against one project: the outcome per label.
async fn exercise(context: &RuntimeContext, base: &str) -> Vec<(&'static str, Result<(), String>)> {
    let at = |name: &str| Value::from(format!("{base}/{name}"));
    let mut results = Vec::new();
    let expect = |value: Value, wanted: &str| -> Result<(), String> {
        (text(&value) == wanted)
            .then_some(())
            .ok_or(format!("got {value:?}"))
    };

    let lines = Value::StringArray(
        runmat_value::StringArray::new(vec!["x,y".into(), "1,2".into()], vec![2, 1]).unwrap(),
    );
    results.push((
        "mkdir",
        call(context, "mkdir", &[Value::from(base.to_owned())])
            .await
            .map(|_| ()),
    ));
    results.push((
        "writelines",
        call(context, "writelines", &[lines, at("in/data.csv")])
            .await
            .map(|_| ()),
    ));
    results.push((
        "fileread",
        match call(context, "fileread", &[at("in/data.csv")]).await {
            Ok(value) => expect(value, "x,y\n1,2\n"),
            Err(err) => Err(err),
        },
    ));
    results.push((
        "readlines",
        call(context, "readlines", &[at("in/data.csv")])
            .await
            .map(|_| ()),
    ));
    results.push((
        "isfile",
        match call(context, "isfile", &[at("in/data.csv")]).await {
            Ok(Value::Bool(true)) => Ok(()),
            other => Err(format!("got {other:?}")),
        },
    ));
    results.push((
        "isfolder",
        match call(context, "isfolder", &[at("in")]).await {
            Ok(Value::Bool(true)) => Ok(()),
            other => Err(format!("got {other:?}")),
        },
    ));
    results.push((
        "exist",
        match call(context, "exist", &[at("in/data.csv")]).await {
            Ok(Value::Num(n)) if n == 2.0 => Ok(()),
            other => Err(format!("got {other:?}")),
        },
    ));
    results.push((
        "readtable",
        match call(context, "readtable", &[at("in/data.csv")]).await {
            Ok(table) => match call(context, "height", &[table]).await {
                Ok(Value::Num(n)) if n == 1.0 => Ok(()),
                other => Err(format!("height {other:?}")),
            },
            Err(err) => Err(err),
        },
    ));
    results.push((
        "readmatrix",
        async {
            call(context, "writelines", &[Value::from("1,2"), at("in/m.csv")]).await?;
            let matrix = call(context, "readmatrix", &[at("in/m.csv")]).await?;
            let size = call(context, "numel", &[matrix]).await?;
            (size == Value::Num(2.0))
                .then_some(())
                .ok_or(format!("numel {size:?}"))
        }
        .await,
    ));
    results.push((
        "readcell",
        call(context, "readcell", &[at("in/data.csv")])
            .await
            .map(|_| ()),
    ));
    results.push((
        "writematrix",
        async {
            let matrix =
                Value::Tensor(runmat_value::Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
            call(context, "writematrix", &[matrix, at("out/m.csv")]).await?;
            let value = call(context, "fileread", &[at("out/m.csv")]).await?;
            expect(Value::from(text(&value).replace("\r\n", "\n")), "1,2\n")
        }
        .await,
    ));
    results.push((
        "writetable",
        async {
            let table = call(context, "readtable", &[at("in/data.csv")]).await?;
            call(context, "writetable", &[table, at("out/t.csv")]).await?;
            let value = call(context, "fileread", &[at("out/t.csv")]).await?;
            expect(
                Value::from(text(&value).replace("\r\n", "\n")),
                "x,y\n1,2\n",
            )
        }
        .await,
    ));
    results.push((
        "writecell",
        async {
            let cell = call(context, "readcell", &[at("in/data.csv")]).await?;
            call(context, "writecell", &[cell, at("out/c.csv")])
                .await
                .map(|_| ())
        }
        .await,
    ));
    results.push((
        "fopen+fprintf+fgetl",
        async {
            let fid = call(context, "fopen", &[at("out/f.txt"), Value::from("w")]).await?;
            call(context, "fprintf", &[fid.clone(), Value::from("hello\n")]).await?;
            call(context, "fclose", &[fid]).await?;
            let fid = call(context, "fopen", &[at("out/f.txt"), Value::from("r")]).await?;
            let line = call(context, "fgetl", &[fid.clone()]).await?;
            call(context, "fclose", &[fid]).await?;
            expect(line, "hello")
        }
        .await,
    ));
    results.push((
        "dir",
        match call(context, "dir", &[at("in")]).await {
            Ok(Value::Struct(entry))
                if entry.fields.get("name").map(text).as_deref() == Some("data.csv") =>
            {
                Ok(())
            }
            Ok(Value::StructArray(array))
                if array.clone().into_elements().iter().any(|entry| {
                    entry.fields.get("name").map(text).as_deref() == Some("data.csv")
                }) =>
            {
                Ok(())
            }
            other => Err(format!("got {other:?}")),
        },
    ));
    results.push((
        "copyfile",
        async {
            call(
                context,
                "copyfile",
                &[at("in/data.csv"), at("copy/data.csv")],
            )
            .await?;
            let value = call(context, "fileread", &[at("copy/data.csv")]).await?;
            expect(value, "x,y\n1,2\n")
        }
        .await,
    ));
    results.push((
        "movefile",
        async {
            call(context, "movefile", &[at("copy/data.csv"), at("moved.csv")]).await?;
            match call(context, "isfile", &[at("copy/data.csv")]).await? {
                Value::Bool(false) => Ok(()),
                other => Err(format!("source still there: {other:?}")),
            }
        }
        .await,
    ));
    results.push((
        "delete",
        async {
            call(context, "delete", &[at("moved.csv")]).await?;
            match call(context, "isfile", &[at("moved.csv")]).await? {
                Value::Bool(false) => Ok(()),
                other => Err(format!("still there: {other:?}")),
            }
        }
        .await,
    ));
    results.push((
        "rmdir",
        call(
            context,
            "rmdir",
            &[Value::from(base.to_owned()), Value::from("s")],
        )
        .await
        .map(|_| ()),
    ));
    results
}

/// Functions that do not pass in the browser yet (see
/// design-coord/073/lanes/objstore.md, round 3). Their checks still run.
const BROWSER_GAPS: &[&str] = &[];

#[wasm_bindgen_test]
async fn runmat_server_file_functions_in_the_browser() {
    let Some(server) = SERVER else {
        return;
    };
    let _local = vfs::replace_provider(Arc::new(MemoryFsProvider::new()));
    set_remote_setting("RUNMAT_SERVER_URL", Some(server.to_owned()));
    set_remote_setting("RUNMAT_API_KEY", Some("test-token".into()));
    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let base = format!(
        "runmat-server://acme/wing/browser-{}",
        js_sys::Date::now() as u64
    );
    let results = exercise(&context, &base).await;
    let mut unexpected = Vec::new();
    for (label, outcome) in &results {
        wasm_bindgen_test::console_log!("{label}: {outcome:?}");
        if let Err(message) = outcome {
            if !BROWSER_GAPS.contains(label) {
                unexpected.push(format!("{label}: {message}"));
            }
        }
    }
    // An unknown project is reported as missing.
    let missing = vfs::read_async("runmat-server://acme/nope/a.csv")
        .await
        .unwrap_err();
    assert_eq!(missing.kind(), std::io::ErrorKind::NotFound, "{missing}");
    assert!(
        unexpected.is_empty(),
        "failures:\n{}",
        unexpected.join("\n")
    );
}

/// Run every check against `base`; the failures, labelled.
async fn failures(context: &RuntimeContext, base: &str) -> Vec<String> {
    let mut unexpected = Vec::new();
    for (label, outcome) in exercise(context, base).await {
        wasm_bindgen_test::console_log!("{base} {label}: {outcome:?}");
        if let Err(message) = outcome {
            unexpected.push(format!("{base} {label}: {message}"));
        }
    }
    unexpected
}

/// The shared object contract (`remote_location::contract`), the same checks
/// the native transport runs on emulators, through the browser transport.
async fn contract(
    base: &str,
) -> Result<runmat_filesystem::remote_location::contract::Skipped, String> {
    let (provider, _) = runmat_filesystem::remote_location::route(std::path::Path::new(base))
        .ok_or_else(|| format!("{base} is not a remote location"))?
        .map_err(|err| err.to_string())?;
    let skipped = runmat_filesystem::remote_location::contract::run(provider.as_ref(), base)
        .await
        .map_err(|failure| format!("{base} contract: {failure}"))?;
    wasm_bindgen_test::console_log!("{base} contract passed; skipped {skipped:?}");
    Ok(skipped)
}

/// The objects of a folder, pinned by ETag, as the host lists run inputs.
async fn pinned_listing(base: &str) -> Result<(), String> {
    vfs::write_async(format!("{base}/pin/a.csv"), b"1,2\n")
        .await
        .map_err(|err| err.to_string())?;
    vfs::write_async(format!("{base}/pin/b.csv"), b"3,4\n")
        .await
        .map_err(|err| err.to_string())?;
    let entries = runmat_filesystem::pinned::remote_input_entries(&format!("{base}/pin/*.csv"))
        .await
        .map_err(|err| err.to_string())?;
    let rendered = format!("{entries:?}");
    if entries.len() != 2 || !rendered.contains("etag:") {
        return Err(format!("unexpected entries: {rendered}"));
    }
    vfs::remove_dir_all_async(format!("{base}/pin"))
        .await
        .map_err(|err| err.to_string())
}

#[wasm_bindgen_test]
async fn signed_object_storage_in_the_browser() {
    let (Some(server), Some(token), Some(project)) = (SIGN_SERVER, SIGN_TOKEN, SIGN_PROJECT) else {
        return;
    };
    let _local = vfs::replace_provider(Arc::new(MemoryFsProvider::new()));
    set_remote_setting("RUNMAT_SERVER_URL", Some(server.to_owned()));
    set_remote_setting("RUNMAT_API_KEY", Some(token.to_owned()));
    set_remote_setting("RUNMAT_STORAGE_PROJECT", Some(project.to_owned()));
    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let stamp = js_sys::Date::now() as u64;
    let mut unexpected = Vec::new();
    for scheme in ["s3", "gs"] {
        let base = format!("{scheme}://rmtest/browser-{stamp}");
        unexpected.extend(failures(&context, &base).await);
        match contract(&format!("{scheme}://rmtest/contract-{stamp}")).await {
            // The emulators expose no ETag to the page, so pinning is skipped
            // with the message that names the CORS rule; gs:// cannot create
            // only if absent in the browser.
            Ok(skipped) => {
                if let Some(message) = &skipped.pinned_reads {
                    if !message.contains("is ETag an exposed CORS header?") {
                        unexpected.push(format!("{scheme} contract pinning: {message}"));
                    }
                }
                if scheme == "s3" && skipped.atomic_create.is_some() {
                    unexpected.push(format!("s3 contract: {:?}", skipped.atomic_create));
                }
            }
            Err(message) => unexpected.push(message),
        }
    }
    // Pinning needs the ETag header exposed by the bucket's CORS rule. The S3
    // emulator answers preflights but sends no Access-Control-Expose-Headers,
    // so there the listing must fail with the message that names the rule
    // (Azurite applies the rule; see the wasbs test).
    if let Err(message) = pinned_listing(&format!("s3://rmtest/browser-{stamp}")).await {
        if !message.contains("is ETag an exposed CORS header?") {
            unexpected.push(format!("s3 pinned listing: {message}"));
        }
    }
    // A read-only connection signs reads but refuses writes; a bucket without
    // a connection is refused.
    let denied = vfs::write_async("s3://rmro/x.txt", b"x").await.unwrap_err();
    assert_eq!(
        denied.kind(),
        std::io::ErrorKind::PermissionDenied,
        "{denied}"
    );
    assert!(denied.to_string().contains("read-only"), "{denied}");
    let unknown = vfs::read_async("s3://unconnected/x.txt").await.unwrap_err();
    assert!(
        unknown.to_string().contains("storage connection"),
        "{unknown}"
    );
    assert!(
        unexpected.is_empty(),
        "failures:\n{}",
        unexpected.join("\n")
    );
}

#[wasm_bindgen_test]
async fn azure_blob_storage_with_a_sas_token_in_the_browser() {
    let (Some(endpoint), Some(sas)) = (AZURE_ENDPOINT, AZURE_SAS) else {
        return;
    };
    let _local = vfs::replace_provider(Arc::new(MemoryFsProvider::new()));
    set_remote_setting("AZURE_STORAGE_BLOB_ENDPOINT", Some(endpoint.to_owned()));
    set_remote_setting("AZURE_STORAGE_SAS_TOKEN", Some(sas.to_owned()));
    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let stamp = js_sys::Date::now() as u64;
    let base = format!("wasbs://rmtest@devstoreaccount1/browser-{stamp}");
    let mut unexpected = failures(&context, &base).await;
    match contract(&format!("wasbs://rmtest@devstoreaccount1/contract-{stamp}")).await {
        Ok(skipped) if skipped == Default::default() => {}
        Ok(skipped) => unexpected.push(format!("wasbs contract skipped {skipped:?}")),
        Err(message) => unexpected.push(message),
    }
    if let Err(message) = pinned_listing(&base).await {
        unexpected.push(format!("wasbs pinned listing: {message}"));
    }
    // A blob above the 8 MiB block size uploads as blocks.
    let big: Vec<u8> = (0..9 * 1024 * 1024).map(|i| (i % 251) as u8).collect();
    let path = format!("{base}-big.bin");
    vfs::write_async(&path, &big).await.unwrap();
    assert_eq!(vfs::read_async(&path).await.unwrap(), big);
    vfs::remove_file_async(&path).await.unwrap();
    // Without a token the location is refused with the setting to use.
    set_remote_setting("AZURE_STORAGE_SAS_TOKEN", None);
    let missing = vfs::read_async("wasbs://other@devstoreaccount1/a.csv")
        .await
        .unwrap_err();
    assert!(
        missing.to_string().contains("AZURE_STORAGE_SAS_TOKEN"),
        "{missing}"
    );
    assert!(
        unexpected.is_empty(),
        "failures:\n{}",
        unexpected.join("\n")
    );
}

fn js_object(fields: &[(&str, &str)]) -> wasm_bindgen::JsValue {
    let object = js_sys::Object::new();
    for (key, value) in fields {
        js_sys::Reflect::set(&object, &(*key).into(), &(*value).into()).expect("set field");
    }
    object.into()
}

fn js_error_text(error: wasm_bindgen::JsValue) -> String {
    if let Some(text) = error.as_string() {
        return text;
    }
    js_sys::Reflect::get(&error, &"message".into())
        .ok()
        .and_then(|message| message.as_string())
        .unwrap_or_else(|| format!("{error:?}"))
}

/// A session with `remoteLocations` set as the web app's runtime worker sets
/// them, with GPU and telemetry off.
async fn session(remote: &[(&str, &str)]) -> runmat_wasm::RunMatWasm {
    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &"enableGpu".into(), &false.into()).unwrap();
    js_sys::Reflect::set(&options, &"telemetryConsent".into(), &false.into()).unwrap();
    js_sys::Reflect::set(&options, &"remoteLocations".into(), &js_object(remote)).unwrap();
    runmat_wasm::init_runmat(options.into())
        .await
        .map_err(js_error_text)
        .expect("initialize the browser runtime")
}

/// The execution error of a text program run with `manifest`, if any.
async fn run_with_inputs(
    runtime: &runmat_wasm::RunMatWasm,
    manifest: &serde_json::Value,
    program: &str,
) -> Option<String> {
    let request = serde_json::json!({
        "source": { "kind": "text", "name": "remote_inputs.m", "text": program },
        "inputManifest": manifest,
    });
    let request = request
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .unwrap();
    let payload = runtime
        .execute_request_js(request)
        .await
        .map_err(js_error_text)
        .expect("execute request");
    let error = js_sys::Reflect::get(&payload, &"error".into()).unwrap();
    if error.is_null() || error.is_undefined() {
        return None;
    }
    Some(js_error_text(error))
}

/// Lists a folder and a wildcard through `remoteInputEntries` (overlapping, so
/// duplicates are dropped), runs a program that reads the pinned files, then
/// changes one file: the next run with the same inventory refuses to read it.
async fn remote_inputs_round_trip(
    runtime: &runmat_wasm::RunMatWasm,
    base: &str,
) -> Result<(), String> {
    let io = |err: std::io::Error| err.to_string();
    vfs::write_async(format!("{base}/in/a.csv"), b"1,2\n")
        .await
        .map_err(io)?;
    vfs::write_async(format!("{base}/in/b.csv"), b"3,4\n")
        .await
        .map_err(io)?;
    vfs::write_async(format!("{base}/in/sub/c.csv"), b"5,6\n")
        .await
        .map_err(io)?;
    let locations = vec![format!("{base}/in/*.csv"), format!("{base}/in")];
    let listed = runtime
        .remote_input_entries_js(
            locations
                .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
                .unwrap(),
        )
        .await
        .map_err(js_error_text)?;
    let entries: Vec<runmat_filesystem::pinned::PinnedEntry> =
        serde_wasm_bindgen::from_value(listed).map_err(|err| err.to_string())?;
    let paths: Vec<&str> = entries.iter().map(|entry| entry.path.as_str()).collect();
    let expected = [
        format!("{base}/in/a.csv"),
        format!("{base}/in/b.csv"),
        format!("{base}/in/sub/c.csv"),
    ];
    if paths != expected.iter().map(String::as_str).collect::<Vec<_>>() {
        return Err(format!("listed {paths:?}"));
    }
    let manifest = serde_json::json!({ "snapshotId": "remote-inputs-browser", "entries": entries });
    let read = format!(
        "a = strtrim(fileread('{base}/in/a.csv')); c = strtrim(fileread('{base}/in/sub/c.csv'));\n\
         assert(strcmp(a, '1,2') && strcmp(c, '5,6'));"
    );
    if let Some(error) = run_with_inputs(runtime, &manifest, &read).await {
        return Err(format!("pinned read: {error}"));
    }
    vfs::write_async(format!("{base}/in/a.csv"), b"9,9\n")
        .await
        .map_err(io)?;
    match run_with_inputs(runtime, &manifest, &read).await {
        Some(error) if error.contains("changed after this run pinned it") => {}
        other => return Err(format!("read of a changed input: {other:?}")),
    }
    vfs::remove_dir_all_async(format!("{base}/in"))
        .await
        .map_err(io)?;
    // A failing location is named in the rejection.
    let missing = format!("{base}/none/*.csv");
    let refused = runtime
        .remote_input_entries_js(
            vec![missing.clone()]
                .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
                .unwrap(),
        )
        .await
        .map_err(js_error_text)
        .err()
        .unwrap_or_default();
    if !refused.starts_with(&format!("{missing}: ")) {
        return Err(format!("missing location: {refused:?}"));
    }
    Ok(())
}

#[wasm_bindgen_test]
async fn remote_inputs_list_and_read_in_the_browser() {
    let stamp = js_sys::Date::now() as u64;
    let mut unexpected = Vec::new();
    let mut ran = Vec::new();
    if let (Some(endpoint), Some(sas)) = (AZURE_ENDPOINT, AZURE_SAS) {
        set_remote_setting("AZURE_STORAGE_BLOB_ENDPOINT", Some(endpoint.to_owned()));
        let runtime = session(&[("azureSasToken", sas)]).await;
        let base = format!("wasbs://rmtest@devstoreaccount1/inputs-{stamp}");
        if let Err(message) = remote_inputs_round_trip(&runtime, &base).await {
            unexpected.push(format!("wasbs: {message}"));
        }
        // Clearing the settings clears the SAS token: listing then names it.
        runtime
            .set_remote_locations_js(wasm_bindgen::JsValue::NULL)
            .unwrap();
        let cleared = remote_inputs_round_trip(&runtime, &format!("{base}-cleared")).await;
        if !matches!(&cleared, Err(message) if message.contains("AZURE_STORAGE_SAS_TOKEN")) {
            unexpected.push(format!("wasbs after clearing: {cleared:?}"));
        }
        ran.push("wasbs");
    }
    if let (Some(server), Some(token), Some(project)) = (SIGN_SERVER, SIGN_TOKEN, SIGN_PROJECT) {
        let runtime = session(&[
            ("serverUrl", server),
            ("token", token),
            ("projectId", project),
        ])
        .await;
        let outcome =
            remote_inputs_round_trip(&runtime, &format!("s3://rmtest/inputs-{stamp}")).await;
        match (&outcome, S3_EXPOSES_ETAG.is_some()) {
            (Ok(()), _) => {}
            (Err(message), false) if message.contains("is ETag an exposed CORS header?") => {}
            (Err(message), _) => unexpected.push(format!("s3: {message}")),
        }
        wasm_bindgen_test::console_log!("s3 remote inputs: {outcome:?}");
        ran.push("s3");
    }
    wasm_bindgen_test::console_log!("remote inputs ran on {ran:?}");
    assert!(
        unexpected.is_empty(),
        "failures:\n{}",
        unexpected.join("\n")
    );
}
