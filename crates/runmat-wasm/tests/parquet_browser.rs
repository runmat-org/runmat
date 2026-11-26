//! Parquet and the remaining remote locations in the browser (worker,
//! synchronous requests).
//!
//! - Local files: parquetwrite (every codec), parquetread, parquetinfo and
//!   parquetDatastore with tall, always.
//! - `wasbs://`, and the same container through its `https://` object URL:
//!   when `RUNMAT_TEST_BROWSER_AZURE_ENDPOINT` and `…_AZURE_SAS` name a
//!   CORS-enabled account with container `rmtest` (as in
//!   `remote_location_browser`).
//! - `s3://` through the RunMat signing server: with the `…_SIGN_*` settings.
//! - Internet `http(s)://` locations: when `RUNMAT_TEST_BROWSER_WEB_URL` names
//!   a CORS-enabled web server that serves `a.parquet` and `b.parquet` (rows
//!   3 and 2), such as the folder `remote_location_builtins::
//!   internet_parquet_locations` writes with `RUNMAT_TEST_WEB_FIXTURE_OUT`.
//! - `hdfs://` over WebHDFS: when `RUNMAT_TEST_BROWSER_WEBHDFS_URL` names a
//!   CORS-enabled name node HTTP address with a writable `/data`, and
//!   `RUNMAT_TEST_BROWSER_HDFS_USER` the user.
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

const SIGN_SERVER: Option<&str> = option_env!("RUNMAT_TEST_BROWSER_SIGN_SERVER_URL");
const SIGN_TOKEN: Option<&str> = option_env!("RUNMAT_TEST_BROWSER_SIGN_TOKEN");
const SIGN_PROJECT: Option<&str> = option_env!("RUNMAT_TEST_BROWSER_SIGN_PROJECT");
const AZURE_ENDPOINT: Option<&str> = option_env!("RUNMAT_TEST_BROWSER_AZURE_ENDPOINT");
const AZURE_SAS: Option<&str> = option_env!("RUNMAT_TEST_BROWSER_AZURE_SAS");
const WEB_URL: Option<&str> = option_env!("RUNMAT_TEST_BROWSER_WEB_URL");
const WEBHDFS_URL: Option<&str> = option_env!("RUNMAT_TEST_BROWSER_WEBHDFS_URL");
const HDFS_USER: Option<&str> = option_env!("RUNMAT_TEST_BROWSER_HDFS_USER");

async fn call(context: &RuntimeContext, name: &str, args: &[Value]) -> Result<Value, String> {
    runmat_runtime::call_builtin_async_in_context(context, name, args)
        .await
        .map(|value| value.value().clone())
        .map_err(|err| {
            let mut text = format!("{name}: {}", err.message());
            let mut source = std::error::Error::source(&err);
            while let Some(cause) = source {
                text.push_str(&format!(" <- {cause}"));
                source = cause.source();
            }
            text
        })
}

async fn height(context: &RuntimeContext, table: Value) -> Result<f64, String> {
    match call(context, "height", &[table]).await? {
        Value::Num(n) => Ok(n),
        other => Err(format!("height returned {other:?}")),
    }
}

/// A table with `rows` rows: x = 1..rows, y = 10*x.
async fn table(context: &RuntimeContext, rows: usize) -> Result<Value, String> {
    let data: Vec<f64> = (1..=rows)
        .map(|x| x as f64)
        .chain((1..=rows).map(|x| 10.0 * x as f64))
        .collect();
    let matrix = Value::Tensor(
        runmat_value::Tensor::new(data, vec![rows, 2]).map_err(|err| err.to_string())?,
    );
    let names = Value::Cell(
        runmat_value::CellArray::new(vec![Value::from("x"), Value::from("y")], 1, 2)
            .map_err(|err| err.to_string())?,
    );
    call(
        context,
        "array2table",
        &[matrix, Value::from("VariableNames"), names],
    )
    .await
}

/// parquetwrite, parquetread and parquetinfo on one location.
async fn round_trip(
    context: &RuntimeContext,
    location: &str,
    rows: usize,
    codec: &str,
) -> Result<(), String> {
    let written = table(context, rows).await?;
    call(
        context,
        "parquetwrite",
        &[
            Value::from(location.to_owned()),
            written.clone(),
            Value::from("VariableCompression"),
            Value::from(codec.to_owned()),
        ],
    )
    .await?;
    let read = call(context, "parquetread", &[Value::from(location.to_owned())]).await?;
    match call(context, "isequal", &[read, written]).await? {
        Value::Bool(true) => {}
        other => {
            return Err(format!(
                "{location} ({codec}): read back differs ({other:?})"
            ))
        }
    }
    let info = call(context, "parquetinfo", &[Value::from(location.to_owned())]).await?;
    match call(context, "getfield", &[info, Value::from("NumRows")]).await? {
        Value::Num(n) if n == rows as f64 => Ok(()),
        other => Err(format!("{location}: NumRows {other:?}")),
    }
}

#[wasm_bindgen_test]
async fn parquet_on_local_files_in_the_browser() {
    let _local = vfs::replace_provider(Arc::new(MemoryFsProvider::new()));
    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    vfs::create_dir_all_async("/pq").await.unwrap();
    let mut failures = Vec::new();
    for (index, codec) in ["snappy", "gzip", "brotli", "zstd", "uncompressed"]
        .iter()
        .enumerate()
    {
        if let Err(message) =
            round_trip(&context, &format!("/pq/c{index}.parquet"), index + 1, codec).await
        {
            failures.push(message);
        }
    }
    // 1 + 2 + 3 + 4 + 5 rows in five files.
    let datastore = async {
        let ds = call(&context, "parquetDatastore", &[Value::from("/pq")]).await?;
        let tall = call(&context, "tall", &[ds.clone()]).await?;
        let gathered = call(&context, "gather", &[tall]).await?;
        let rows = height(&context, gathered).await?;
        let all = call(&context, "readall", &[ds.clone()]).await?;
        let all_rows = height(&context, all).await?;
        call(&context, "reset", &[ds.clone()]).await?;
        let first = call(&context, "read", &[ds.clone()]).await?;
        let first_rows = height(&context, first).await?;
        match (rows, all_rows, first_rows) {
            (15.0, 15.0, 1.0) => Ok(()),
            other => Err(format!("datastore rows {other:?}")),
        }
    };
    if let Err(message) = datastore.await {
        failures.push(message);
    }
    assert!(failures.is_empty(), "failures:\n{}", failures.join("\n"));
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

/// A session with `remoteLocations`, as the web app's runtime worker makes.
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

/// List `locations` as the host lists run inputs, then run `program` with
/// that inventory; the run's error, if any.
async fn run_pinned(
    runtime: &runmat_wasm::RunMatWasm,
    locations: &[String],
    program: &str,
) -> Result<(), String> {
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
    let request = serde_json::json!({
        "source": { "kind": "text", "name": "parquet_inputs.m", "text": program },
        "inputManifest": { "snapshotId": "parquet-browser", "entries": entries },
    });
    let request = request
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .unwrap();
    let payload = runtime
        .execute_request_js(request)
        .await
        .map_err(js_error_text)?;
    let error = js_sys::Reflect::get(&payload, &"error".into()).unwrap();
    if error.is_null() || error.is_undefined() {
        Ok(())
    } else {
        Err(js_error_text(error))
    }
}

/// A program that checks parquetDatastore + tall over `locations` (a
/// MATLAB expression) has `rows` rows.
fn datastore_program(locations: &str, rows: usize) -> String {
    format!(
        "ds = parquetDatastore({locations});\n\
         t = gather(tall(ds));\n\
         assert(height(t) == {rows});\n\
         assert(height(readall(ds)) == {rows});"
    )
}

/// Parquet on a remote folder: direct calls write and read, and a pinned
/// run reads the folder through parquetDatastore and tall.
async fn remote_parquet(
    context: &RuntimeContext,
    runtime: &runmat_wasm::RunMatWasm,
    folder: &str,
    other_spelling: Option<&str>,
) -> Result<(), String> {
    round_trip(context, &format!("{folder}/a.parquet"), 3, "snappy").await?;
    let b = format!("{}/b.parquet", other_spelling.unwrap_or(folder));
    round_trip(context, &b, 2, "zstd").await?;
    run_pinned(
        runtime,
        &[folder.to_owned()],
        &datastore_program(&format!("'{folder}'"), 5),
    )
    .await
    .map_err(|err| format!("{folder} datastore: {err}"))?;
    vfs::remove_dir_all_async(folder)
        .await
        .map_err(|err| err.to_string())
}

#[wasm_bindgen_test]
async fn parquet_on_remote_storage_in_the_browser() {
    let _local = vfs::replace_provider(Arc::new(MemoryFsProvider::new()));
    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let stamp = js_sys::Date::now() as u64;
    let mut failures = Vec::new();
    let mut ran = Vec::new();
    if let (Some(endpoint), Some(sas)) = (AZURE_ENDPOINT, AZURE_SAS) {
        set_remote_setting("AZURE_STORAGE_BLOB_ENDPOINT", Some(endpoint.to_owned()));
        set_remote_setting("AZURE_STORAGE_SAS_TOKEN", Some(sas.to_owned()));
        let runtime = session(&[("azureSasToken", sas)]).await;
        // The second file is written through the https:// object URL of the
        // same container.
        let folder = format!("wasbs://rmtest@devstoreaccount1.blob.core.windows.net/pq-{stamp}");
        let url = format!("https://devstoreaccount1.blob.core.windows.net/rmtest/pq-{stamp}");
        if let Err(message) = remote_parquet(&context, &runtime, &folder, Some(&url)).await {
            failures.push(format!("wasbs: {message}"));
        }
        ran.push("wasbs");
    }
    if let (Some(server), Some(token), Some(project)) = (SIGN_SERVER, SIGN_TOKEN, SIGN_PROJECT) {
        set_remote_setting("RUNMAT_SERVER_URL", Some(server.to_owned()));
        set_remote_setting("RUNMAT_API_KEY", Some(token.to_owned()));
        set_remote_setting("RUNMAT_STORAGE_PROJECT", Some(project.to_owned()));
        let runtime = session(&[
            ("serverUrl", server),
            ("token", token),
            ("projectId", project),
        ])
        .await;
        let folder = format!("s3://rmtest/pq-{stamp}");
        if let Err(message) = remote_parquet(&context, &runtime, &folder, None).await {
            failures.push(format!("s3: {message}"));
        }
        ran.push("s3");
    }
    wasm_bindgen_test::console_log!("remote parquet ran on {ran:?}");
    assert!(failures.is_empty(), "failures:\n{}", failures.join("\n"));
}

#[wasm_bindgen_test]
async fn internet_locations_in_the_browser() {
    let Some(web) = WEB_URL else {
        return;
    };
    let _local = vfs::replace_provider(Arc::new(MemoryFsProvider::new()));
    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let (a, b) = (format!("{web}/a.parquet"), format!("{web}/b.parquet"));
    let mut failures = Vec::new();
    let read = async {
        let table = call(&context, "parquetread", &[Value::from(a.clone())]).await?;
        let rows = height(&context, table.clone()).await?;
        let info = call(&context, "parquetinfo", &[Value::from(b.clone())]).await?;
        let info_rows = call(&context, "getfield", &[info, Value::from("NumRows")]).await?;
        let refused = call(
            &context,
            "parquetwrite",
            &[Value::from(format!("{web}/c.parquet")), table],
        )
        .await;
        match (rows, info_rows, refused) {
            (3.0, Value::Num(2.0), Err(message)) if message.contains("read only") => Ok(()),
            other => Err(format!("got {other:?}")),
        }
    };
    if let Err(message) = read.await {
        failures.push(format!("direct reads: {message}"));
    }
    let runtime = session(&[]).await;
    if let Err(message) = run_pinned(
        &runtime,
        &[a.clone(), b.clone()],
        &datastore_program(&format!("{{'{a}', '{b}'}}"), 5),
    )
    .await
    {
        failures.push(format!("datastore: {message}"));
    }
    assert!(failures.is_empty(), "failures:\n{}", failures.join("\n"));
}

#[wasm_bindgen_test]
async fn hdfs_over_webhdfs_in_the_browser() {
    let Some(webhdfs) = WEBHDFS_URL else {
        return;
    };
    let _local = vfs::replace_provider(Arc::new(MemoryFsProvider::new()));
    set_remote_setting("RUNMAT_WEBHDFS_URL", Some(webhdfs.to_owned()));
    set_remote_setting("HADOOP_USER_NAME", HDFS_USER.map(str::to_owned));
    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let stamp = js_sys::Date::now() as u64;
    let mut failures = Vec::new();

    // The shared object contract, as on every other transport.
    let base = format!("hdfs:///data/contract-{stamp}");
    match runmat_filesystem::remote_location::route(std::path::Path::new(&base)) {
        Some(Ok((provider, _))) => {
            match runmat_filesystem::remote_location::contract::run(provider.as_ref(), &base).await
            {
                Ok(skipped) => {
                    wasm_bindgen_test::console_log!("hdfs contract passed; skipped {skipped:?}")
                }
                Err(failure) => failures.push(format!("contract: {failure}")),
            }
        }
        other => failures.push(format!("route: {:?}", other.map(|r| r.map(|_| ())))),
    }

    // File functions and Parquet.
    let folder = format!("hdfs:///data/pq-{stamp}");
    let files = async {
        call(&context, "mkdir", &[Value::from(folder.clone())]).await?;
        let lines = Value::from("x,y\n1,2\n");
        call(
            &context,
            "writelines",
            &[lines, Value::from(format!("{folder}/in.csv"))],
        )
        .await?;
        let text = call(
            &context,
            "fileread",
            &[Value::from(format!("{folder}/in.csv"))],
        )
        .await?;
        if String::try_from(&text).unwrap_or_default().trim() != "x,y\n1,2" {
            return Err(format!("fileread {text:?}"));
        }
        vfs::remove_file_async(format!("{folder}/in.csv"))
            .await
            .map_err(|err| err.to_string())
    };
    if let Err(message) = files.await {
        failures.push(format!("file functions: {message}"));
    }
    let runtime = session(&[]).await;
    if let Err(message) = remote_parquet(&context, &runtime, &folder, None).await {
        failures.push(format!("parquet: {message}"));
    }
    assert!(failures.is_empty(), "failures:\n{}", failures.join("\n"));
}
