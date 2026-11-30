#![cfg(target_arch = "wasm32")]

//! Browser coverage for checkcode and codeIssues (Live Scripts, typed issue
//! columns, fixes) and the `save -v7.3` refusal. These tests select a browser
//! filesystem provider, so they run in their own test binary: the provider is
//! process-wide and would change the filesystem-free profsave expectation in
//! devtools_family_browser.

use serde::Deserialize;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_test::wasm_bindgen_test;

wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

#[path = "support/symptom_regressions_shared.rs"]
#[allow(dead_code)]
mod shared;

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

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// A stored (uncompressed) zip package holding one `matlab/document.xml`.
fn live_script_package(paragraphs: &[(&str, &str)]) -> Vec<u8> {
    let mut body = String::new();
    for (style, text) in paragraphs {
        body.push_str(&format!(
            "<w:p><w:pPr><w:pStyle w:val=\"{style}\"/></w:pPr><w:r><w:t>{text}</w:t></w:r></w:p>"
        ));
    }
    let xml = format!(
        "<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body>{body}</w:body></w:document>"
    );
    let name = b"matlab/document.xml";
    let data = xml.as_bytes();
    let crc = crc32(data);
    let size = data.len() as u32;
    let mut out = Vec::new();
    let header = |out: &mut Vec<u8>, central: bool| {
        if central {
            out.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes());
        } else {
            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        }
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        if central {
            // comment length, disk number, internal attributes
            out.extend_from_slice(&[0; 6]);
            // external attributes, local header offset
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        out.extend_from_slice(name);
    };
    header(&mut out, false);
    out.extend_from_slice(data);
    let central_start = out.len() as u32;
    header(&mut out, true);
    let central_size = out.len() as u32 - central_start;
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&central_size.to_le_bytes());
    out.extend_from_slice(&central_start.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

/// R2026a checkcode and codeIssues in the browser: `.m` files and Live
/// Scripts, typed issue columns, fixes on `.m` only (published through the
/// provider's workspace contract). `save -v7.3` reports
/// that the browser build has no HDF5 library.
#[wasm_bindgen_test(async)]
async fn checkcode_code_issues_live_scripts_and_v73_refusal_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    let provider = shared::test_workspace_fs_provider();
    runtime
        .set_fs_provider(provider.clone())
        .expect("select the browser filesystem");
    write_browser_file(&provider, "/check_sample.m", b"answer = 3\nother = 4;\n").await;
    write_browser_file(
        &provider,
        "/check_grow.m",
        b"total = [];\nfor k = 1:3\n    total = [total k];\nend\n",
    )
    .await;
    write_browser_file(
        &provider,
        "/check_pargrow.m",
        b"found = [];\nparfor k = 1:3\n    found = [found k];\n    sliced(k) = k;\nend\n",
    )
    .await;
    write_browser_file(
        &provider,
        "/check_long.m",
        b"value = 1234567890 + 1234567890;\n",
    )
    .await;
    write_browser_file(
        &provider,
        "/legacy.txt",
        b"% RunMat Code Analyzer settings\nLLMNC = 20\n",
    )
    .await;
    write_browser_file(&provider, "/legacy-bad.txt", b"LLMNC: twenty\n").await;
    write_browser_file(
        &provider,
        "/multiline.json",
        br#"{"baseConfiguration":"factory","checks":{"LLMNC":{"enabled":true,"limit":20,"messageText":"Line is too long.\nSplit it."}}}"#,
    )
    .await;
    write_browser_file(
        &provider,
        "/check_live.mlx",
        &live_script_package(&[("text", "Measured values"), ("code", "measurement = 17")]),
    )
    .await;
    expect_success(
        &runtime,
        "check_browser.m",
        r#"
        msgs = checkcode('/check_sample.m', '-fullpath', '-id', '-config=factory');
        assert(numel(msgs) == 1 && strcmp(msgs.id, 'NOPTS') && msgs.line == 1, sprintf('step 1 n=%d', numel(msgs)));
        live = checkcode('/check_live.mlx', '-fullpath', '-id', '-config=factory');
        assert(numel(live) == 1 && strcmp(live.id, 'NOPTS') && live.line == 2, sprintf('step 2 n=%d', numel(live)));
        text = checkcode('/check_sample.m', '-fullpath', '-string', '-config=factory');
        assert(startsWith(text, 'L 1 (C '), text);
        report = codeIssues({'/check_sample.m', '/check_live.mlx'}, CodeAnalyzerConfiguration='factory');
        issues = report.Issues;
        assert(height(issues) == 2, sprintf('step 4 n=%d', height(issues)));
        assert(iscategorical(issues.Severity) && iscategorical(issues.Fixability) && iscategorical(issues.CheckID), 'step 5');
        assert(isstring(issues.Location) && isstring(issues.Description) && isa(issues.LineStart, 'double'), 'step 6');
        assert(all(issues.CheckID == 'NOPTS') && all(issues.Fixability == 'auto'), 'step 7');
        assert(issues.LineStart(issues.Location == "check_live.mlx") == 2, 'step 8');
        % The provider publishes the .m edit through its workspace
        % capture/publish contract; the Live Script row is refused.
        [~, results] = fix(report, 'NOPTS');
        assert(height(results) == 2, 'step 9');
        live = results.FullFilename == "/check_live.mlx";
        assert(sum(live) == 1 && ~results.Success(live), 'step 10');
        assert(results.ErrorID(live) == "RunMat:CodeAnalyzer:PackagedSourceFix", 'step 11');
        if ~results.Success(~live)
            disp(results);
            error('step 12: the .m fix did not publish');
        end
        fixed = fileread('/check_sample.m');
        assert(strcmp(fixed, sprintf('answer = 3;\nother = 4;\n')), fixed);
        again = checkcode('/check_sample.m', '-id', '-config=factory');
        assert(isempty(again), 'step 13');
        % A second fix on the stale report finds the source changed.
        [~, stale] = fix(report, 'NOPTS');
        source = stale.FullFilename == "/check_sample.m";
        assert(~stale.Success(source) && stale.ErrorID(source) == "RunMat:CodeAnalyzer:StaleSource", 'step 14');
        % AGROW: reported as a manual issue that fix leaves unchanged.
        grown = codeIssues('/check_grow.m', CodeAnalyzerConfiguration='factory');
        assert(height(grown.Issues) == 1 && grown.Issues.CheckID == 'AGROW' && grown.Issues.LineStart == 3, 'step 15');
        assert(grown.Issues.Fixability == 'manual', 'step 16');
        [~, growResult] = fix(grown, grown.Issues);
        assert(~growResult.Success && growResult.ErrorID == "MATLAB:codeanalyzer:CheckIDHasNoFix", 'step 17');
        % AGROW in parfor: concatenation grows; a sliced output does not.
        pargrown = codeIssues('/check_pargrow.m', CodeAnalyzerConfiguration='factory');
        % Other checks (for example unused values) may report on this file too;
        % exactly one AGROW issue, on the concatenation line, is the contract.
        paragrow = (pargrown.Issues.CheckID == 'AGROW');
        assert(sum(paragrow) == 1 && pargrown.Issues.LineStart(paragrow) == 3, 'step 18');
        % RunMat's .txt settings: CHECKID = on/off/limit. An unreadable
        % file warns and the factory rules apply.
        legacy = checkcode('/check_long.m', '-fullpath', '-string', '-id', '-config=/legacy.txt');
        assert(contains(legacy, 'LLMNC'), legacy);
        bad = checkcode('/check_long.m', '-fullpath', '-string', '-id', '-config=/legacy-bad.txt');
        assert(~contains(bad, 'LLMNC'), bad);
        % A multiline message: continuation lines follow the first line.
        multi = splitlines(string(checkcode('/check_long.m', '-fullpath', '-string', '-config=/multiline.json')));
        first = find(endsWith(multi, ': Line is too long.'), 1);
        assert(~isempty(first) && startsWith(multi(first), 'L 1 (C '), 'step 19');
        assert(multi(first + 1) == "Split it.", 'step 20');
        multiIssues = codeIssues('/check_long.m', CodeAnalyzerConfiguration='/multiline.json');
        assert(multiIssues.Issues.Description(1) == sprintf("Line is too long.\nSplit it."), 'step 21');
        x = 1;
        try
            save('/browser_v73.mat', 'x', '-v7.3');
            error('expected the version 7.3 refusal');
        catch err
            assert(contains(err.message, 'no HDF5 library'), err.message);
        end
        "#,
    )
    .await;
}
