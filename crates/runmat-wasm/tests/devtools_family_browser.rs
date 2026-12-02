#![cfg(target_arch = "wasm32")]

//! Browser coverage for the 0.7.3 developer-tooling family: mtree parse
//! trees, settings display and layers, and ismember on the text sets that
//! mtree recipes pass it.

use serde::Deserialize;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_test::wasm_bindgen_test;

#[path = "support/symptom_regressions_shared.rs"]
#[allow(dead_code)]
mod shared;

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

#[wasm_bindgen_test(async)]
async fn mtree_parse_trees_match_the_published_recipes_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    expect_success(
        &runtime,
        "mtree_blocks.m",
        r#"
        str = ["function func1(x,y)", " ", " disp(x) ", " disp(y) ", " ", "end ", " ", ...
               "function func2(z) ", " ", " ", "end ", " ", "function func3(z) ", " ", ...
               " disp(z) ", " ", "end "];
        T = mtree(strjoin(str, newline));
        fnSet = T.mtfind('Kind', 'FUNCTION');
        kset = fnSet.indices;
        firstLine = zeros(1, fnSet.count);
        lastLine = zeros(1, fnSet.count);
        for k = 1:fnSet.count
            fn = fnSet.select(kset(k));
            firstLine(k) = fn.lineno;
            lastLine(k) = fn.lastone;
        end
        assert(isequal(firstLine, [1 8 13]));
        assert(isequal(lastLine, [6 11 17]));
        "#,
    )
    .await;
    expect_success(
        &runtime,
        "mtree_rename.m",
        r#"
        fstr = 'f = @(x, yyz) strrep(x, ''x'', yyz)';
        tree = mtree(fstr);
        [isrep, whichrep] = ismember(tree.strings, {'x', 'yyz'});
        toreplace = strcmp(tree.kinds, 'ANONID') & isrep(:);
        reps = {'str', 'reps'};
        whichrep = reps(whichrep(toreplace));
        varloc = tree.position;
        starts = varloc(toreplace);
        names = tree.strings;
        lens = cellfun(@numel, names(toreplace));
        splits = [starts(:)'; starts(:)' + lens(:)'];
        fsplit = mat2cell(fstr, 1, diff([1; splits(:); numel(fstr) + 1]));
        fsplit(2:2:end) = whichrep;
        out = [fsplit{:}];
        assert(strcmp(out, 'f = @(str, reps) strrep(str, ''x'', reps)'));
        ids = mtree(sprintf('%% comment\ny = sin(x) + 1;')).mtfind('Kind', 'ID');
        assert(isequal(ids.strings, {'y'; 'sin'; 'x'}));
        assert(strcmp(mtree('x = (1 + ').kind, 'ERR'));
        "#,
    )
    .await;
}

#[wasm_bindgen_test(async)]
async fn settings_display_layers_and_installation_authority_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    expect_success(
        &runtime,
        "settings_display.m",
        r#"
        s = settings();
        if hasGroup(s, 'browserlane')
            removeGroup(s, 'browserlane');
        end
        g = addGroup(s, 'browserlane');
        addGroup(g, 'zeta');
        x = addSetting(g, 'MaxWidth', 'PersonalValue', 75);
        addSetting(g, 'Secret', 'Hidden', true, 'PersonalValue', 1);
        x.TemporaryValue = 80;
        shown = evalc('s.browserlane.MaxWidth');
        assert(contains(shown, "Setting 'browserlane.MaxWidth' with properties:"));
        assert(contains(shown, "          ActiveValue: 80"));
        assert(contains(shown, "       TemporaryValue: 80"));
        assert(contains(shown, "        PersonalValue: 75"));
        assert(contains(shown, "    InstallationValue: <no value>"));
        assert(contains(shown, "         FactoryValue: <no value>"));
        listed = evalc('disp(g)');
        assert(contains(listed, "SettingsGroup 'browserlane' with properties:"));
        assert(strfind(listed, 'zeta') < strfind(listed, 'MaxWidth'));
        assert(~contains(listed, 'Secret'));
        assert(isequal(fieldnames(g), {'zeta'; 'MaxWidth'}));
        assert(contains(evalc('disp(g.zeta)'), "SettingsGroup 'browserlane.zeta' with no properties."));
        assert(~hasInstallationValue(x));
        assert(~hasFactoryValue(x));
        caught = false;
        try
            x.InstallationValue = 1;
        catch err
            caught = contains(err.message, 'installation settings are not writable');
        end
        assert(caught);
        caught = false;
        try
            addSetting(s, 'Loose');
        catch
            caught = true;
        end
        assert(caught);
        clearTemporaryValue(x);
        assert(x.ActiveValue == 75);
        removeGroup(s, 'browserlane');
        assert(~hasGroup(s, 'browserlane'));
        "#,
    )
    .await;
}

#[wasm_bindgen_test(async)]
async fn profile_info_viewer_and_profsave_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    expect_success(
        &runtime,
        "profile_info.m",
        r#"
        profile on
        y = prof_main(3);
        p = profile('info');
        assert(isequal(fieldnames(p)', {'FunctionTable','FunctionHistory','ClockPrecision','ClockSpeed','Name','Overhead'}));
        ft = p.FunctionTable;
        assert(isequal(fieldnames(ft)', {'CompleteName','FunctionName','FileName','Type','NumCalls','TotalTime','TotalRecursiveTime','Children','Parents','ExecutedLines','IsRecursive','PartialData'}));
        m = find(strcmp({ft.FunctionName}, 'prof_main'));
        assert(isscalar(m) && ft(m).NumCalls == 1);
        c = ft(m).Children;
        assert(numel(c) == 1 && c.NumCalls == 1);
        assert(ft(c.Index).Parents.Index == m);
        assert(size(ft(m).ExecutedLines, 2) == 3);
        assert(size(p.FunctionHistory, 1) == 4 && size(p.FunctionHistory, 2) == 4);
        assert(p.ClockPrecision > 0);
        s = profile('status');
        assert(strcmp(s.ProfilerStatus, 'off'));
        profile on -history -timer real
        prof_main(1);
        p = profile('info');
        assert(size(p.FunctionHistory, 1) == 2);
        % The browser session's default filesystem holds the report:
        % file0.html is the summary, fileK.html is FunctionTable row K.
        profsave(p, 'browser_profile');
        html = fileread(fullfile('browser_profile', 'file0.html'));
        assert(contains(html, 'Profile Summary') && contains(html, 'prof_main'), html);
        row = fileread(fullfile('browser_profile', 'file1.html'));
        assert(~isempty(row));
        function y = prof_main(n)
            y = 0;
            for k = 1:n
                y = y + k;
            end
            y = y + prof_child(n);
        end
        function r = prof_child(x)
            r = x * 2;
        end
        "#,
    )
    .await;
}

/// R2026a matlab.commandwindow, matlab.general, matlab.fonts and
/// matlab.editor settings pages: factory layer, format in both directions,
/// rng default and the browser editor settings.
#[wasm_bindgen_test(async)]
async fn product_settings_factory_format_and_rng_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    expect_success(
        &runtime,
        "product_settings.m",
        r#"
        s = settings();
        names = fieldnames(s);
        assert(strcmp(names{1}, 'matlab'));
        assert(isequal(fieldnames(s.matlab), {'fonts'; 'general'; 'commandwindow'; 'editor'}));
        cw = s.matlab.commandwindow;
        assert(isequal(cw.NumericFormat.FactoryValue, 'short'));
        assert(hasFactoryValue(cw.NumericFormat));
        format long
        assert(isequal(cw.NumericFormat.ActiveValue, 'long'));
        format
        assert(~hasTemporaryValue(cw.NumericFormat));
        cw.NumericFormat.TemporaryValue = 'shortE';
        assert(contains(evalc('disp(pi)'), 'e+00'));
        clearTemporaryValue(cw.NumericFormat);
        assert(~contains(evalc('disp(pi)'), 'e+00'));
        r = s.matlab.general.randomnumbers;
        r.DefaultSeed.TemporaryValue = 7;
        rng default
        a = rand(1, 2);
        rng(7, 'twister');
        assert(isequal(a, rand(1, 2)));
        clearTemporaryValue(r.DefaultSeed);
        e = s.matlab.editor;
        assert(e.tab.TabSize.ActiveValue == 4);
        e.tab.TabSize.PersonalValue = 2;
        assert(e.tab.TabSize.ActiveValue == 2);
        clearPersonalValue(e.tab.TabSize);
        assert(isequal(s.matlab.fonts.editor.code.Name.ActiveValue, 'Monospaced'));
        caught = false;
        try
            e.tab.TabSize.TemporaryValue = -1;
        catch err
            caught = strcmp(err.identifier, 'RunMat:settings:InvalidValue');
        end
        assert(caught);
        "#,
    )
    .await;
}

/// R2026a `demo` in the browser: the session's external web handler receives
/// the featured examples address and each product's R2026a examples page.
#[wasm_bindgen_test(async)]
async fn demo_opens_examples_through_the_session_browser_handler() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    let handler = js_sys::Function::new_with_args(
        "url, signal",
        "(globalThis.__runmatDemoUrls = globalThis.__runmatDemoUrls || []).push(String(url)); return 'opened';",
    );
    runtime
        .set_external_web_handler(handler.into())
        .expect("install the external web handler");
    expect_success(
        &runtime,
        "demo_browser.m",
        r#"
        demo
        demo matlab
        demo toolbox stats
        demo('simulink', "slcontrol")
        demo blockset mcb
        caught = '';
        try
            demo('toolbox', 'Statistics and Machine Learning Toolbox')
        catch err
            caught = err.identifier;
        end
        assert(strcmp(caught, 'RunMat:demo:ExamplesUnavailable'), caught);
        caught = '';
        try
            demo toolbox
        catch err
            caught = err.identifier;
        end
        assert(strcmp(caught, 'RunMat:demo:InvalidArgument'), caught);
        "#,
    )
    .await;
    let urls = js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("__runmatDemoUrls"))
        .expect("recorded launches");
    let urls: Vec<String> = serde_wasm_bindgen::from_value(urls).expect("launch list");
    let base = "https://www.mathworks.com/help/releases/R2026a";
    assert_eq!(
        urls,
        [
            "https://github.com/runmat-org/runmat-examples".to_owned(),
            format!("{base}/matlab/examples.html"),
            format!("{base}/stats/examples.html"),
            format!("{base}/slcontrol/examples.html"),
            format!("{base}/mcb/examples.html"),
        ]
    );
}

/// R2026a `details` in the browser: a registered command that prints a
/// report and returns nothing.
#[wasm_bindgen_test(async)]
async fn details_reports_arrays_and_exceptions_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    expect_success(
        &runtime,
        "details_browser.m",
        r#"
        text = evalc('details(struct(''solver'', ''cg''))');
        assert(contains(text, 'solver') && contains(text, 'cg'), text);
        text = evalc('details(zeros(0, 3))');
        assert(contains(text, [sprintf('0%s3', char(215)) ' empty double matrix']), text);
        text = evalc('details(MException(''demo:bad'', ''Bad value %d'', 3))');
        assert(contains(text, 'Bad value 3') && contains(text, 'demo:bad'), text);
        caught = '';
        try
            details(1, 2);
        catch err
            caught = err.identifier;
        end
        assert(strcmp(caught, 'RunMat:details:ArgumentCount'), caught);
        caught = '';
        try
            x = details(1); %#ok<NASGU>
        catch err
            caught = err.identifier;
        end
        assert(strcmp(caught, 'RunMat:details:TooManyOutputs'), caught);
        "#,
    )
    .await;
}

fn path_request(path: &str) -> JsValue {
    let source = js_sys::Object::new();
    for (key, value) in [("kind", "path"), ("path", path)] {
        js_sys::Reflect::set(&source, &JsValue::from_str(key), &JsValue::from_str(value))
            .expect("set source field");
    }
    let request = js_sys::Object::new();
    js_sys::Reflect::set(&request, &JsValue::from_str("source"), source.as_ref())
        .expect("set source request");
    request.into()
}

async fn write_browser_file(provider: &JsValue, path: &str, contents: &str) {
    let write: js_sys::Function = js_sys::Reflect::get(provider, &JsValue::from_str("writeFile"))
        .expect("browser filesystem writeFile")
        .dyn_into()
        .expect("writeFile is a function");
    let pending = write
        .call2(
            provider,
            &JsValue::from_str(path),
            &js_sys::Uint8Array::from(contents.as_bytes()).into(),
        )
        .expect("write through the browser filesystem");
    JsFuture::from(js_sys::Promise::resolve(&pending))
        .await
        .expect("browser file saved");
}

/// `details` on the value kinds that have their own display owner: an
/// event listener (live and deleted) on a handle class read from a class
/// file. A parfeval future needs physical Web Workers, which this harness does not start;
/// the native details unit test covers futures.
#[wasm_bindgen_test(async)]
async fn details_reports_listeners_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    let provider = shared::test_fs_provider();
    runtime
        .set_fs_provider(provider.clone())
        .expect("select the browser filesystem");
    write_browser_file(
        &provider,
        "/detailscase/DetailsSource.m",
        "classdef DetailsSource < handle\nevents\n    Changed\nend\nend\n",
    )
    .await;
    write_browser_file(
        &provider,
        "/detailscase/details_kinds.m",
        r#"
        s = DetailsSource();
        l = addlistener(s, 'Changed', @(~, ~) disp('changed'));
        text = evalc('details(l)');
        assert(contains(text, 'event.listener with properties:'), text);
        assert(contains(text, 'EventName') && contains(text, 'Changed'), text);
        assert(contains(text, 'Enabled') && ~contains(text, '0x'), text);
        assert(contains(text, '@(~,~)disp(''changed'')'), text);
        assert(contains(text, 'Recursive'), text);
        assert(strcmp(func2str(l.Callback), '@(~,~)disp(''changed'')'));
        assert(nargin(l.Callback) == 2 && nargout(l.Callback) == -1);
        delete(l);
        text = evalc('details(l)');
        assert(contains(text, 'handle to deleted event.listener'), text);
        assert(~isvalid(l));
        "#,
    )
    .await;
    let payload: ExecPayload = serde_wasm_bindgen::from_value(
        runtime
            .execute_request_js(path_request("/detailscase/details_kinds.m"))
            .await
            .expect("execute browser path request"),
    )
    .expect("decode browser execution payload");
    assert!(
        payload.error.is_none(),
        "details_kinds.m failed: {:?}",
        payload.error
    );
}

/// `bench` in the browser session: six task times from a private workspace,
/// the comparison table and figure, and `bench(0)`.
#[wasm_bindgen_test(async)]
async fn bench_runs_six_tasks_and_shows_the_comparison_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    expect_success(
        &runtime,
        "bench_browser.m",
        r#"
        lu = 7;
        t = bench(1);
        assert(isa(t, 'double'), class(t));
        assert(isequal(size(t), [1 6]), mat2str(size(t)));
        assert(all(isfinite(t)), 'finite');
        assert(all(t >= 0), 'nonnegative');
        assert(lu == 7 && ~exist('A', 'var') && ~exist('spectrum', 'var'), 'private workspace');
        text = evalc('bench(1)');
        assert(contains(text, 'This computer') && contains(text, 'Sparse') && contains(text, '3-D'), text);
        assert(strcmp(get(gcf, 'Name'), 'Computer Type Comparison'), 'comparison figure');
        text = evalc('bench(0)');
        assert(~contains(text, 'This computer') && contains(text, 'Linux cloud VM'), text);
        z = bench(0);
        assert(isequal(size(z), [0 6]), 'bench(0)');
        caught = '';
        try
            bench(-2);
        catch err
            caught = err.identifier;
        end
        assert(strcmp(caught, 'RunMat:bench:InvalidCount'), caught);
        close all;
        "#,
    )
    .await;
}
