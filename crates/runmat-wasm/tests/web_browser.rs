#![cfg(target_arch = "wasm32")]
//! Browser coverage for R2026a `web`: the page host bridge receives validated
//! external addresses, reports its status through `stat`, and unsafe schemes
//! never reach it.

use serde::Deserialize;
use wasm_bindgen::JsValue;
use wasm_bindgen_test::wasm_bindgen_test;

wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ExecPayload {
    error: Option<ExecError>,
}

/// Read through `Debug` in failure messages.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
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

async fn expect_success(runtime: &runmat_wasm::RunMatWasm, name: &str, program: &str) {
    let payload = execute(runtime, name, program).await;
    assert!(
        payload.error.is_none(),
        "{name} failed: {:?}",
        payload.error
    );
}

fn recorded_launches() -> Vec<String> {
    let urls = js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("__runmatWebUrls"))
        .expect("recorded launches");
    if urls.is_undefined() {
        return Vec::new();
    }
    serde_wasm_bindgen::from_value(urls).expect("launch list")
}

fn recording_handler(reply: &str) -> js_sys::Function {
    js_sys::Function::new_with_args(
        "url, signal",
        &format!(
            "(globalThis.__runmatWebUrls = globalThis.__runmatWebUrls || []).push(String(url)); \
             return String(url).includes('offline') ? 'no_browser' : '{reply}';"
        ),
    )
}

/// `web(url)`, `web(url,'-browser')` and `[stat,h,url] = web(...)` hand the
/// validated address to the page host bridge; its reply selects `stat`.
#[wasm_bindgen_test(async)]
async fn web_opens_addresses_through_the_page_host_bridge() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    runtime
        .set_external_web_handler(recording_handler("opened").into())
        .expect("install the external web handler");
    let before = recorded_launches().len();
    expect_success(
        &runtime,
        "web_browser.m",
        r#"
        web('https://example.com/docs?page=2#top')
        stat = web('https://example.com/b', '-browser');
        assert(stat == 0);
        [stat, h, url] = web('https://example.com/c', '-browser', '-new');
        assert(stat == 0);
        assert(isempty(h));
        assert(ischar(url) && isempty(url));
        stat = web('https://offline.example.com/', '-browser');
        assert(stat == 1);
        web('mailto:support@example.com')
        "#,
    )
    .await;
    assert_eq!(
        recorded_launches()[before..],
        [
            "https://example.com/docs?page=2#top",
            "https://example.com/b",
            "https://example.com/c",
            "https://offline.example.com/",
            "mailto:support@example.com",
        ]
    );
}

/// Script and command schemes fail before the page host sees them.
#[wasm_bindgen_test(async)]
async fn web_rejects_executable_schemes_before_the_host() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    runtime
        .set_external_web_handler(recording_handler("opened").into())
        .expect("install the external web handler");
    let before = recorded_launches().len();
    for address in [
        "javascript:alert(1)",
        "data:text/html,hello",
        "vbscript:msgbox(1)",
        "ftp://example.com/file",
    ] {
        let payload = execute(
            &runtime,
            "web_reject.m",
            &format!("web('{address}', '-browser')"),
        )
        .await;
        let error = payload.error.expect("unsafe scheme must fail");
        assert_eq!(
            error.identifier.as_deref(),
            Some("RunMat:web:InvalidExternalAddress"),
            "{address}: {error:?}"
        );
    }
    let payload = execute(
        &runtime,
        "web_bad_option.m",
        "web('https://example.com', '-x')",
    )
    .await;
    assert!(payload.error.is_some(), "unknown option must fail");
    assert_eq!(recorded_launches().len(), before);
}
