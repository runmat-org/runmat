#![cfg(target_arch = "wasm32")]

//! Browser coverage for the 0.7.3 data, tables and text family: every portable
//! catalog example of each API runs in the wasm runtime, plus the tall and
//! selector forms that the catalog examples do not exercise.

use runmat_builtins::{
    builtin_catalog_entry_by_name, BuiltinExampleFixture, BuiltinExampleHarness,
    BuiltinExampleVerification,
};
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

async fn execute(runtime: &runmat_wasm::RunMatWasm, name: &str, program: &str) -> ExecPayload {
    serde_wasm_bindgen::from_value(
        runtime
            .execute_request_js(text_request(name, program))
            .await
            .expect("execute browser program"),
    )
    .expect("decode browser execution payload")
}

const FAMILY: &[&str] = &[
    "clip",
    "count",
    "istabular",
    "isMATLABReleaseOlderThan",
    "matlabRelease",
    "nweekdate",
    "tail",
    "struct2array",
    "ratioSentimentScores",
    "summary",
    "ismember",
    "paddata",
    "extract",
];

#[wasm_bindgen_test(async)]
async fn portable_data_family_catalog_examples_execute_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    for name in FAMILY {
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
            match example.verification {
                BuiltinExampleVerification::Succeeds => {
                    let payload = execute(&runtime, &file, example.program).await;
                    assert!(
                        payload.error.is_none(),
                        "{name} example {} failed: {:?}",
                        example.id,
                        payload.error
                    );
                }
                BuiltinExampleVerification::Assertions { source } => {
                    let program = format!("{}\n{}\n", example.program, source);
                    let payload = execute(&runtime, &file, &program).await;
                    assert!(
                        payload.error.is_none(),
                        "{name} example {} failed: {:?}",
                        example.id,
                        payload.error
                    );
                }
                BuiltinExampleVerification::ExpectedError { identifier } => {
                    let payload = execute(&runtime, &file, example.program).await;
                    let error = payload
                        .error
                        .unwrap_or_else(|| panic!("{name} example {} must fail", example.id));
                    assert_eq!(
                        error.identifier.as_deref(),
                        Some(identifier),
                        "{name} example {}: {}",
                        example.id,
                        error.message
                    );
                }
                _ => continue,
            }
            ran += 1;
        }
        assert!(
            ran > 0,
            "{name} has no portable example to run in the browser"
        );
    }
}

#[wasm_bindgen_test(async)]
async fn data_family_selector_and_tall_forms_execute_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    let programs: &[(&str, &str)] = &[
        (
            "clip_table_selector.m",
            "T = table([1;5;10], [0;3;9], 'VariableNames', {'a1','b'});\n\
             C = clip(T, 2, 8, 'DataVariables', 'a' + digitsPattern);\n\
             assert(isequal(C.a1, [2;5;8]));\n\
             assert(isequal(C.b, [0;3;9]));",
        ),
        (
            "count_patterns.m",
            "assert(isequal(count([\"ab12 c3\", \"x\"], digitsPattern), [2 0]));\n\
             assert(count(\"AbAB\", \"ab\", 'IgnoreCase', true) == 2);\n\
             assert(count(\"a1b22\", regexpPattern(\"\\d+\")) == 2);\n\
             assert(count(\"ab12\", lettersPattern + digitsPattern) == 1);",
        ),
        (
            "count_tall.m",
            "t = tall([\"ab ab\"; \"ab\"; \"x\"]);\n\
             n = count(t, \"ab\");\n\
             assert(isequal(gather(n), [2;1;0]));",
        ),
        (
            "istabular_forms.m",
            "assert(istabular(table(1)));\n\
             assert(istabular(timetable(seconds(1), 2)));\n\
             assert(~istabular([1 2 3]));\n\
             tt = tall(table([1;2]));\n\
             r = istabular(tt);\n\
             assert(gather(r));\n\
             assert(~gather(istabular(tall([1;2]))));",
        ),
    ];
    for (name, program) in programs {
        let payload = execute(&runtime, name, program).await;
        assert!(
            payload.error.is_none(),
            "{name} failed: {:?}",
            payload.error
        );
    }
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

// The native executor tests run the same programs
// (runmat-core `tests/data_family_forms.rs`).
#[allow(dead_code)]
mod data_family_programs {
    include!("../../runmat-core/src/tests/data_family_programs.rs");
}

/// Every documented paddata, extract and writestruct form, and the duration
/// arithmetic they rely on, as the native suite runs them.
#[wasm_bindgen_test(async)]
async fn data_family_documented_forms_execute_in_browser() {
    use data_family_programs::*;
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    runtime
        .set_fs_provider(shared::test_fs_provider())
        .expect("select the browser filesystem");
    let programs: &[(&str, &str)] = &[
        ("paddata_arrays.m", PADDATA_ARRAYS),
        ("paddata_patterns.m", PADDATA_PATTERNS),
        ("paddata_containers.m", PADDATA_CONTAINERS),
        ("paddata_tables.m", PADDATA_TABLES),
        ("paddata_row_axes.m", PADDATA_ROW_AXES),
        ("paddata_nested_zoned.m", PADDATA_NESTED_ZONED),
        ("extract_forms.m", EXTRACT_FORMS),
        ("extract_missing.m", EXTRACT_MISSING),
        ("writestruct_forms.m", WRITESTRUCT_FORMS),
        ("data_defects_round_four.m", DATA_DEFECTS_ROUND_FOUR),
        ("duration_forms.m", DURATION_FORMS),
        ("zoned_datetime_forms.m", ZONED_DATETIME_FORMS),
    ];
    let mut failures = Vec::new();
    for (name, program) in programs {
        let program = program.replace("@DIR@", "/");
        let payload = execute(&runtime, name, &program).await;
        if let Some(error) = payload.error {
            failures.push(format!("{name}: {error:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[wasm_bindgen_test(async)]
async fn data_family_text_set_and_enumeration_forms_execute_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    let provider = shared::test_fs_provider();
    runtime
        .set_fs_provider(provider.clone())
        .expect("select the browser filesystem");
    let programs: &[(&str, &str)] = &[
        (
            "ismember_cellstr.m",
            "assert(isequal(ismember({'a','b','c'}, {'c','a'}), [true false true]));\n\
             assert(ismember('b', {'a','b'}) && ~ismember('ab', {'a','b'}));\n\
             [tf, loc] = ismember({'z','b'}, [\"a\" \"b\"]);\n\
             assert(isequal(tf, [false true]) && isequal(loc, [0 2]));\n\
             assert(isequal(ismember([\"b\" \"q\"], {'a','b'}), [true false]));\n\
             try\n    ismember({'a', 1}, {'a'});\n    error('expected a type error');\n\
             catch err\n    assert(strcmp(err.identifier, 'RunMat:ismember:UnsupportedInputType'), err.identifier);\nend",
        ),
    ];
    for (name, program) in programs {
        let payload = execute(&runtime, name, program).await;
        assert!(
            payload.error.is_none(),
            "{name} failed: {:?}",
            payload.error
        );
    }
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

// The native executor tests run the same programs
// (runmat-core `tests/data_family_forms.rs`).
#[allow(dead_code)]
mod data_family_programs {
    include!("../../runmat-core/src/tests/data_family_programs.rs");
}

/// Every documented paddata, extract and writestruct form, and the duration
/// arithmetic they rely on, as the native suite runs them.
#[wasm_bindgen_test(async)]
async fn data_family_documented_forms_execute_in_browser() {
    use data_family_programs::*;
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    runtime
        .set_fs_provider(shared::test_fs_provider())
        .expect("select the browser filesystem");
    let programs: &[(&str, &str)] = &[
        ("paddata_arrays.m", PADDATA_ARRAYS),
        ("paddata_patterns.m", PADDATA_PATTERNS),
        ("paddata_containers.m", PADDATA_CONTAINERS),
        ("paddata_tables.m", PADDATA_TABLES),
        ("paddata_row_axes.m", PADDATA_ROW_AXES),
        ("paddata_nested_zoned.m", PADDATA_NESTED_ZONED),
        ("extract_forms.m", EXTRACT_FORMS),
        ("extract_missing.m", EXTRACT_MISSING),
        ("writestruct_forms.m", WRITESTRUCT_FORMS),
        ("data_defects_round_four.m", DATA_DEFECTS_ROUND_FOUR),
        ("duration_forms.m", DURATION_FORMS),
        ("zoned_datetime_forms.m", ZONED_DATETIME_FORMS),
    ];
    let mut failures = Vec::new();
    for (name, program) in programs {
        let program = program.replace("@DIR@", "/");
        let payload = execute(&runtime, name, &program).await;
        if let Some(error) = payload.error {
            failures.push(format!("{name}: {error:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[wasm_bindgen_test(async)]
async fn data_family_text_set_and_enumeration_forms_execute_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    let provider = shared::test_fs_provider();
    runtime
        .set_fs_provider(provider.clone())
        .expect("select the browser filesystem");
    let programs: &[(&str, &str)] = &[
        (
            "ismember_cellstr.m",
            "assert(isequal(ismember({'a','b','c'}, {'c','a'}), [true false true]));\n\
             assert(ismember('b', {'a','b'}) && ~ismember('ab', {'a','b'}));\n\
             [tf, loc] = ismember({'z','b'}, [\"a\" \"b\"]);\n\
             assert(isequal(tf, [false true]) && isequal(loc, [0 2]));\n\
             assert(isequal(ismember([\"b\" \"q\"], {'a','b'}), [true false]));\n\
             try\n    ismember({'a', 1}, {'a'});\n    error('expected a type error');\n\
             catch err\n    assert(strcmp(err.identifier, 'RunMat:ismember:UnsupportedInputType'), err.identifier);\nend",
        ),
        (
            "paddata_forms.m",
            "assert(isequal(paddata([1 2 3], 5, Side=\"both\", Pattern=\"edge\"), [1 1 2 3 3]));\n\
             assert(isequal(paddata([1 2; 3 4], [3 3], FillValue=9), [1 2 9; 3 4 9; 9 9 9]));\n\
             S = paddata([\"ab\" \"c\"], 3);\n\
             assert(isequal(size(S), [1 3]) && S(2) == \"c\" && ismissing(S(3)));\n\
             assert(isequal(size(paddata(\"ab\", 3)), [3 1]));\n\
             T = table([1;2], 'RowNames', {'r1','r2'});\n\
             P = paddata(T, 3, Side=\"leading\");\n\
             assert(height(P) == 3 && isequal(P.Var1, [0;1;2]));\n\
             TT = timetable(datetime(2024, 1, 1) + hours((0:2)'), [1; 2; 3]);\n\
             Q = paddata(TT, 4);\n\
             assert(abs(datenum(Q.Properties.RowTimes(4)) - datenum(datetime(2024, 1, 1, 3, 0, 0))) < 1e-9);",
        ),
        (
            "writestruct_roundtrip.m",
            "S = struct('Ensemble', struct('Music', 'Jazz', 'Instrument', struct('typeAttribute', 'wind', 'Text', 'Trumpet')));\n\
             writestruct(S, '/band.xml');\n\
             x = fileread('/band.xml');\n\
             assert(contains(x, '<Instrument type=\"wind\">') && contains(x, '<Music>Jazz</Music>'), x);\n\
             R = readstruct('/band.xml');\n\
             assert(strcmp(R.Ensemble.Music, \"Jazz\"));\n\
             J = struct('name', \"Trio\", 'v', [5 NaN]);\n\
             writestruct(J, '/j.json', PrettyPrint=false);\n\
             j = fileread('/j.json');\n\
             assert(contains(j, '\"name\":\"Trio\"') && contains(j, 'NaN'), j);",
        ),
        (
            "extract_patterns.m",
            "assert(isequal(extract(\"abc 12 de 345\", digitsPattern), [\"12\"; \"345\"]));\n\
             assert(isequal(extract([\"x1\"; \"y2\"], digitsPattern), [\"1\"; \"2\"]));\n\
             assert(isequal(extract(\"RunMat\", 4), \"M\"));\n\
             assert(isequal(extract({'a:b'}, \":\"), {':'}));\n\
             r = extract([\"a1\"; missing], digitsPattern);\n\
             assert(r(1) == \"1\" && ismissing(r(2)));",
        ),
    ];
    for (name, program) in programs {
        let payload = execute(&runtime, name, program).await;
        assert!(
            payload.error.is_none(),
            "{name} failed: {:?}",
            payload.error
        );
    }
    // Class files resolve from the folder of a path request, as they do for a
    // script run from a file. A text request has no folder, so it does not
    // see Level.m (see the lane notes).
    write_browser_file(
        &provider,
        "/enumcase/Level.m",
        "classdef Level\nenumeration\n    Low, Mid, High\nend\nend\n",
    )
    .await;
    write_browser_file(
        &provider,
        "/enumcase/OtherLevel.m",
        "classdef OtherLevel\nenumeration\n    Low\nend\nend\n",
    )
    .await;
    write_browser_file(
        &provider,
        "/enumcase/eq_enum.m",
        "assert(Level.Low == Level.Low && ~(Level.Low == Level.High));\n\
         assert(Level.Low ~= Level.High && ne(Level.High, Level.Low));\n\
         e = [Level.Low, Level.High, Level.Low];\n\
         assert(isequal(e == Level.Low, [true false true]));\n\
         assert(Level.Mid == 'Mid' && Level.Mid == \"Mid\" && ~(Level.Mid == \"mid\"));\n\
         assert(isequal(e == {'Low', 'Low', 'High'}, [true false false]));\n\
         assert(~(Level.Low == OtherLevel.Low));\n",
    )
    .await;
    let payload: ExecPayload = serde_wasm_bindgen::from_value(
        runtime
            .execute_request_js(path_request("/enumcase/eq_enum.m"))
            .await
            .expect("execute browser path request"),
    )
    .expect("decode browser execution payload");
    assert!(
        payload.error.is_none(),
        "eq_enum.m failed: {:?}",
        payload.error
    );
}
