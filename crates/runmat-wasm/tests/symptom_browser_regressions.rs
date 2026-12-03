#![cfg(target_arch = "wasm32")]

use serde::Deserialize;
use wasm_bindgen::closure::Closure;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_test::wasm_bindgen_test;

#[path = "support/symptom_regressions_shared.rs"]
mod shared;
#[path = "support/selected_dialog_browser.rs"]
mod selected_dialog_browser;
#[path = "support/session_input_browser.rs"]
mod session_input_browser;
#[path = "support/question_dialog_examples_browser.rs"]
mod question_dialog_examples_browser;
#[path = "support/debugger_browser.rs"]
mod debugger_browser;
#[path = "support/pinned_input_browser.rs"]
mod pinned_input_browser;
#[path = "support/browser_canvas.rs"]
mod browser_canvas;

use browser_canvas::*;

wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

#[wasm_bindgen_test(async)]
async fn test_worker_executes_class_fixture_group_in_one_browser_session() {
    use runmat_test::discovery::{FrozenTestRunSnapshot, SavedRunSource};
    use runmat_test::result::AttemptResult;

    let content = r#"classdef BrowserGroupedTest < matlab.unittest.TestCase
    properties
        State = 0
    end
    methods (TestClassSetup)
        function prepare(testCase)
            assert(testCase.State == 0);
            testCase.State = 8;
            disp('browser-class-setup');
        end
    end
    methods (Test)
        function testFirst(testCase)
            assert(testCase.State == 8);
            testCase.State = 99;
        end
        function testSecond(testCase)
            assert(testCase.State == 8);
        end
    end
    methods (TestClassTeardown)
        function finish(testCase)
            assert(testCase.State == 8);
            disp('browser-class-teardown');
        end
    end
end"#;
    let digest = |input: &str| runmat_execution::Digest::sha256(input).to_string();
    let snapshot = FrozenTestRunSnapshot::freeze(
        digest("browser-class-graph"),
        digest("browser-class-sources"),
        runmat_core::program_environment(runmat_core::CompatMode::Matlab),
        digest("browser-class-config"),
        vec![SavedRunSource {
            owner_identity: "path:workspace".into(),
            relative_path: "BrowserGroupedTest.m".into(),
            content: content.into(),
        }],
        Vec::new(),
    )
    .expect("freeze class source");
    let plan = runmat_core::RunMatSession::with_options(false, false)
        .expect("class planner")
        .prepare_tests(&snapshot, &Default::default())
        .expect("discover class fixture group")
        .plan;
    let group = &plan.suites[0].fixture_groups[0];
    assert_eq!(group.tests.len(), 2);
    assert!(group.requires_class_owned_attempt());
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let single = serde_json::json!({
        "snapshot": &snapshot,
        "plan": &plan,
        "testId": &group.tests[0].id,
        "attempt": 1
    });
    let serializer = serde_wasm_bindgen::Serializer::new().serialize_maps_as_objects(true);
    use serde::Serialize;
    assert!(runtime
        .execute_test_attempt_js(single.serialize(&serializer).unwrap())
        .await
        .is_err());
    let selected = serde_json::json!({
        "snapshot": &snapshot,
        "plan": &plan,
        "groupId": &group.id,
        "attempt": 2
    });
    let value = runtime
        .execute_test_class_group_js(selected.serialize(&serializer).unwrap())
        .await
        .expect("settle one class fixture group");
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct GroupReceipt {
        run_id: runmat_test::identity::RunId,
        group_id: runmat_test::identity::FixtureGroupId,
        attempt: u32,
        results: Vec<AttemptResult>,
    }
    let receipt: GroupReceipt = serde_wasm_bindgen::from_value(value).expect("class group receipt");
    assert_eq!(receipt.run_id, plan.run_id);
    assert_eq!(receipt.group_id, group.id);
    assert_eq!(receipt.attempt, 2);
    assert_eq!(receipt.results.len(), group.tests.len());
    for (result, test) in receipt.results.iter().zip(&group.tests) {
        assert_eq!(result.test_id, test.id);
        assert_eq!(result.attempt, 2);
        assert!(result.state.is_success(), "{:?}", result.diagnostics);
    }
    for marker in ["browser-class-setup", "browser-class-teardown"] {
        assert_eq!(
            receipt
                .results
                .iter()
                .map(|result| result.output.matches(marker).count())
                .sum::<usize>(),
            1
        );
    }
}

#[wasm_bindgen_test(async)]
async fn testrunner_presets_execute_saved_suite_in_browser_session() {
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let provider = shared::test_fs_provider();
    let write: js_sys::Function = js_sys::Reflect::get(&provider, &JsValue::from_str("writeFile"))
        .unwrap()
        .dyn_into()
        .unwrap();
    let fixture = br#"function tests = browserRunnerTest()
    tests = functiontests(localfunctions);
end

function testFailure(testCase)
    testCase.log('Terse', 'browser diagnostic');
    testCase.onFailure(@() disp('browser failure context'));
    testCase.verifyEqual(1, 2, 'browser comparison failed');
    testCase.verifyTrue(true);
end
"#;
    let write_result = write
        .call2(
            &provider,
            &JsValue::from_str("/browserRunnerTest.m"),
            &js_sys::Uint8Array::from(fixture.as_slice()).into(),
        )
        .expect("write fixture through the browser filesystem");
    JsFuture::from(js_sys::Promise::resolve(&write_result))
        .await
        .expect("fixture saved");
    runtime
        .set_fs_provider(provider.clone())
        .expect("select the filesystem containing the saved suite");

    let recorded = shared::execute_script_with_runtime(
        &runtime,
        r#"
suite = testsuite('/browserRunnerTest.m', 'ProcedureName', 'testFailure');
runner = testrunner(OutputDetail="None");
results = runner.run(suite);
records = results.Details.DiagnosticRecord;
assert(results.Failed && ~results.Incomplete, 'Verification failure stays complete');
assert(isfinite(results.Duration) && results.Duration >= 0, 'The browser host reports the elapsed time');
assert(numel(records) == 2, 'Default recorder keeps the log and failed verification');
assert(strcmp(records(1).Event, 'DiagnosticLogged'), 'Log precedes verification');
assert(strcmp(records(1).LoggedDiagnosticResult.DiagnosticText, 'browser diagnostic'));
assert(records(1).Stack.line == 6, 'Log comes from the saved source line');
assert(isdatetime(records(1).Timestamp) && ~isnat(records(1).Timestamp) && year(records(1).Timestamp) >= 2026, 'The browser host stamps records with the wall clock');
assert(strcmp(records(2).Event, 'VerificationFailed'));
assert(strcmp(records(2).TestDiagnosticResults.DiagnosticText, 'browser comparison failed'));
assert(records(2).Stack.line == 8, 'Qualification comes from the saved source line');
assert(contains(records(2).AdditionalDiagnosticResults.DiagnosticText, 'browser failure context'));
direct = runtests('/browserRunnerTest.m', OutputDetail=0, LoggingLevel="None");
kept = direct.Details.DiagnosticRecord;
assert(direct.Failed && numel(kept) == 1);
assert(strcmp(kept.Event, 'VerificationFailed'));
"#,
    )
    .await;
    assert!(recorded.error.is_none(), "{:?}", recorded.error);
    assert!(shared::stdout_text(&recorded).is_empty());

    let default_run = shared::execute_script_with_runtime(
        &runtime,
        r#"
direct = run(suite);
dotted = suite.run();
assert(direct.Failed && dotted.Failed && ~direct.Incomplete && ~dotted.Incomplete);
assert(numel(direct.Details.DiagnosticRecord) == 2);
assert(numel(dotted.Details.DiagnosticRecord) == 2);
"#,
    )
    .await;
    assert!(default_run.error.is_none(), "{:?}", default_run.error);

    let printed = shared::execute_script_with_runtime(
        &runtime,
        r#"
runner = testrunner("textoutput", LoggingLevel="Terse");
results = run(runner, [suite suite]);
assert(numel(results) == 2 && results(1).Failed && results(2).Failed);
assert(isempty(fieldnames(results(1).Details)) && isempty(fieldnames(results(2).Details)));
"#,
    )
    .await;
    assert!(printed.error.is_none(), "{:?}", printed.error);
    assert_eq!(
        shared::stdout_text(&printed)
            .matches("browser diagnostic")
            .count(),
        2
    );

    let minimal = shared::execute_script_with_runtime(
        &runtime,
        r#"
runner = testrunner("minimal", OutputDetail="Verbose", LoggingLevel=4);
plugin = matlab.unittest.plugins.XMLPlugin.producingJUnitFormat('/browser-results.xml');
ans = 89;
runner.addPlugin(plugin)
assert(ans == 89 && numel(runner.Plugins) == 1);
results = runner.run(suite);
assert(results.Failed && isempty(fieldnames(results.Details)));
xml = fileread('/browser-results.xml');
assert(contains(xml, 'name="testFailure"') && contains(xml, '<failure '));
assert(contains(xml, 'browser comparison failed') && contains(xml, 'browser failure context'));
assert(~contains(xml, 'browser diagnostic'));
"#,
    )
    .await;
    assert!(minimal.error.is_none(), "{:?}", minimal.error);
    assert!(shared::stdout_text(&minimal).is_empty());
    let explicit = shared::execute_script_with_runtime(
        &runtime,
        r#"
runner = testrunner("minimal");
plugin = matlab.unittest.plugins.DiagnosticsRecordingPlugin( ...
    IncludingPassingDiagnostics=true, LoggingLevel=0, OutputDetail="None");
ans = 97;
addPlugin(runner, plugin)
assert(ans == 97 && numel(runner.Plugins) == 1);
result = runner.run(suite);
records = result.Details.DiagnosticRecord;
assert(numel(records) == 2);
passing = records.selectPassed();
assert(strcmp(passing.Event, 'VerificationPassed') && isempty(passing.Report));
"#,
    )
    .await;
    assert!(explicit.error.is_none(), "{:?}", explicit.error);
    assert!(shared::stdout_text(&explicit).is_empty());
    let figure_fixture = br#"function tests = browserFigureDiagnosticTest()
    tests = functiontests(localfunctions);
end
function testFigureDiagnostic(testCase)
    f = uifigure('Visible', 'off');
    testCase.addTeardown(@close, f);
    d = matlab.unittest.diagnostics.FigureDiagnostic(f, Prefix="Browser_", Formats="fig");
    testCase.onFailure(d);
    testCase.verifyEqual(4, 5, 'original failure');
end
"#;
    let saved = write
        .call2(
            &provider,
            &JsValue::from_str("/browserFigureDiagnosticTest.m"),
            &js_sys::Uint8Array::from(figure_fixture.as_slice()).into(),
        )
        .unwrap();
    JsFuture::from(js_sys::Promise::resolve(&saved))
        .await
        .unwrap();
    let figure = shared::execute_script_with_runtime(
        &runtime,
        r#"
suite = testsuite('/browserFigureDiagnosticTest.m');
runner = testrunner(OutputDetail=0);
runner.ArtifactsRootFolder = "/";
result = runner.run(suite);
assert(result.Failed && ~result.Incomplete);
record = result.Details.DiagnosticRecord;
assert(strcmp(record.TestDiagnosticResults.DiagnosticText, 'original failure'));
artifact = record.AdditionalDiagnosticResults.Artifacts;
assert(startsWith(artifact.Name, 'Browser_') && endsWith(artifact.Name, '.fig'));
disp(artifact.FullPath);
"#,
    )
    .await;
    assert!(figure.error.is_none(), "{:?}", figure.error);
    let path = shared::stdout_text(&figure);
    let read: js_sys::Function = js_sys::Reflect::get(&provider, &JsValue::from_str("readFile"))
        .unwrap()
        .dyn_into()
        .unwrap();
    let bytes = read
        .call1(&provider, &JsValue::from_str(path.trim()))
        .unwrap();
    let bytes = JsFuture::from(js_sys::Promise::resolve(&bytes))
        .await
        .unwrap();
    assert!(js_sys::Uint8Array::new(&bytes)
        .to_vec()
        .starts_with(b"RUNMAT-FIGURE-ARCHIVE-V2\n"));
    runtime.dispose();
}

#[wasm_bindgen_test(async)]
async fn grouped_arrays_and_graph_paths_execute_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let payload = shared::execute_script_with_runtime(
        &runtime,
        r#"
startupMode = batchStartupOptionUsed();
assert(islogical(startupMode) && ~startupMode, 'Browser sessions use standard startup');
g = digraph([1 2 1], [2 3 3], [3 -2 5]);
[ids, d] = nearest(g, 3, Inf, 'Direction', 'incoming');
assert(isequal(ids, [2;1]), 'Directed nearest node order');
assert(isequal(d, [-2;1]), 'Directed nearest signed distances');
group = [1;2;1;2];
[sums, keys] = grouptransform([3;10;7;14], group, @sum);
assert(isequal(sums, [10;24;10;24]), 'Grouped scalar callback result');
assert(isequal(keys, group), 'Output grouping keys in input order');
dates = datetime([2017 3 4; 2017 3 7; 2017 4 1; 2017 3 11]);
profit = [3;1;4;2];
T = table(dates, profit, 'VariableNames', {'Date', 'Profit'});
TT = timetable(dates, profit, 'VariableNames', {'Profit'});
assert(isequal(istabular(T), true), 'Table is tabular');
assert(isequal(istabular(TT), true), 'Timetable is tabular');
assert(isequal(istabular(profit), false), 'Numeric input is not tabular');
assert(isa(T, "tabular") && isa(TT, 'tabular'), 'Both classes inherit tabular');
assert(~isa(profit, "tabular"), 'Numeric input does not inherit tabular');
mustBeA(T, "tabular");
mustBeA(TT, "tabular");
clipInput = table([-2;8], [-3;9], [-4;10], 'VariableNames', {'Var1','Var2','Var12'});
clipAppend = clip(clipInput, 0, 5, 'DataVariables', "Var"+digitsPattern(1), 'ReplaceValues', false);
assert(isequal(clipAppend.Var1, [-2;8]) && isequal(clipAppend.Var12, [-4;10]));
assert(isequal(clipAppend.Var1_clipped, [0;5]) && isequal(clipAppend.Var2_clipped, [0;5]));
assert(size(clipAppend, 2) == 5, 'Append only whole-name matches');
clipReplace = clip(clipInput, 0, 5, 'DataVariables', regexpPattern("Var1|Var12"));
assert(isequal(clipReplace.Var1, [0;5]) && isequal(clipReplace.Var12, [0;5]));
assert(isequal(clipReplace.Var2, [-3;9]), 'Preserve the unselected variable');
R = grouptransform(T, 'Date', {'dayname', 'monthname'}, 'meancenter');
assert(isequal(R.Date, dates), 'Source datetime preserved');
assert(isequal(R.Profit, [0.5;0;0;-0.5]), 'Centered combined month and day groups');
assert(iscategorical(R.dayname_Date), 'Day bins are categorical');
assert(iscategorical(R.monthname_Date), 'Month bins are categorical');
language = corpusLanguage(["Die Ergebnisse der Untersuchung sind eindeutig."; "Die Temperatur ist über Nacht gestiegen."]);
assert(ischar(language) && strcmp(language, 'de'), 'Local German corpus classification');
"#,
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    runtime.dispose();
}

/// An authored classdef loaded from the browser file system displays its
/// documented property section, the same as on the CLI.
#[wasm_bindgen_test(async)]
async fn authored_classdef_displays_its_property_section_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let payload = shared::execute_script_with_runtime(
        &runtime,
        r#"
fid = fopen(fullfile(pwd, 'BrowserShowPoint.m'), 'w');
fprintf(fid, 'classdef BrowserShowPoint\n  properties\n    X = 1\n    LongerName = "text"\n  end\n  properties (Hidden)\n    Secret = 3\n  end\nend\n');
fclose(fid);
p = BrowserShowPoint()
"#,
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    let stdout = shared::stdout_text(&payload);
    assert!(
        stdout.contains(
            "p =\n  BrowserShowPoint with properties:\n\n             X: 1\n    LongerName: \"text\""
        ),
        "{stdout:?}"
    );
    assert!(!stdout.contains("Secret"), "{stdout:?}");
    runtime.dispose();
}

/// A bare name that is a function only after `cd` resolves when the
/// statement runs (MATLAB R2026a), and a truly undefined name reports
/// MATLAB's error.
#[wasm_bindgen_test(async)]
async fn bare_name_resolves_after_cd_when_the_statement_runs_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let payload = shared::execute_script_with_runtime(
        &runtime,
        r#"
home = pwd;
mkdir(fullfile(home, 'bare_name_sub'));
fid = fopen(fullfile(home, 'bare_name_sub', 'bare_name_fn.m'), 'w');
fprintf(fid, 'function y = bare_name_fn()\n  y = 42;\nend\n');
fclose(fid);
cd(fullfile(home, 'bare_name_sub'));
a = bare_name_fn;
cd(home);
try
  b = bare_name_undefined_thing;
catch err
  fprintf('%s|%s\n', err.identifier, err.message);
end
disp(a)
"#,
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    let stdout = shared::stdout_text(&payload);
    assert!(
        stdout.contains(
            "MATLAB:UndefinedFunction|Unrecognized function or variable 'bare_name_undefined_thing'."
        ),
        "{stdout:?}"
    );
    assert!(stdout.contains("42"), "{stdout:?}");
    runtime.dispose();
}

/// Array property defaults, the static `empty` method, the struct statement
/// header and bracketed nested object members in the browser.
#[wasm_bindgen_test(async)]
async fn classdef_array_defaults_empty_and_struct_display_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let payload = shared::execute_script_with_runtime(
        &runtime,
        r#"
fid = fopen(fullfile(pwd, 'BrowserDefaults8.m'), 'w');
fprintf(fid, 'classdef BrowserDefaults8\n  properties\n    B = [1 2 3]\n    D = {}\n    E = [true false]\n    G = 1:3\n  end\nend\n');
fclose(fid);
fid = fopen(fullfile(pwd, 'BrowserHolder8.m'), 'w');
fprintf(fid, 'classdef BrowserHolder8\n  properties\n    Child\n  end\n  methods\n    function obj = BrowserHolder8()\n      obj.Child = BrowserDefaults8();\n    end\n  end\nend\n');
fclose(fid);
d = BrowserDefaults8();
assert(isequal(d.B, [1 2 3]) && iscell(d.D) && islogical(d.E) && isequal(d.G, 1:3));
e = BrowserDefaults8.empty(0, 2);
assert(isa(e, 'BrowserDefaults8') && isequal(size(e), [0 2]));
s.a = 1;
s
u.id = 1;
u.label = {};
u
h = BrowserHolder8()
"#,
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    let stdout = shared::stdout_text(&payload);
    assert!(
        stdout.contains("s =\n  struct with fields:\n\n    a: 1"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("u =\n  struct with fields:\n\n       id: 1\n    label: {0×0 cell}"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains(
            "h =\n  BrowserHolder8 with properties:\n\n    Child: [1×1 BrowserDefaults8]"
        ),
        "{stdout:?}"
    );
    runtime.dispose();
}

#[wasm_bindgen_test(async)]
async fn thread_gpu_and_cluster_queries_follow_documented_forms_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let payload = shared::execute_script_with_runtime(
        &runtime,
        r#"
tf = canUseGPU;
assert(islogical(tf) && isscalar(tf), 'canUseGPU returns a logical scalar');
assert(~tf, 'No GPU is enabled in this session');
n = gpuDeviceCount;
assert(isa(n, 'double') && isscalar(n) && n == 0, 'No adapters are registered');
[n, indx] = gpuDeviceCount('all');
assert(n == 0 && isempty(indx));
[n, indx] = gpuDeviceCount("supported");
assert(n == 0 && isempty(indx));
[n, indx] = gpuDeviceCount('available');
assert(n == 0 && isempty(indx));
cluster = getCurrentCluster;
assert(isa(cluster, 'double') && isempty(cluster), 'The client has no current cluster');
folder = getAttachedFilesFolder;
assert(ischar(folder) && isempty(folder), 'The client has no attached files folder');
folder = getAttachedFilesFolder('data.csv');
assert(ischar(folder) && isempty(folder));
folder = getAttachedFilesFolder("data.csv");
assert(ischar(folder) && isempty(folder));
threads = maxNumCompThreads;
assert(isscalar(threads) && threads >= 1 && threads == round(threads));
previous = maxNumCompThreads(1);
assert(previous == threads && maxNumCompThreads == 1);
assert(maxNumCompThreads('automatic') == 1 && maxNumCompThreads == threads);
% Script and expression jobs are not yet available in the browser.
for form = {{'x = 1;'}, {'x = 1;', 'Workspace', struct('y', 2)}, {parcluster, 'x = 1;'}}
  args = form{1};
  caught = '';
  message = '';
  try
    job = batch(args{:});
  catch err
    caught = err.identifier;
    message = err.message;
  end
  assert(strcmp(caught, 'RunMat:batch:UnsupportedSignature'), caught);
  assert(contains(message, 'not yet available in the browser in this release'), message);
end
% Task hooks: browser workers have no AdditionalPaths folders or
% installation folder, so the option is refused.
caught = '';
try
  job = batch(@plus, 1, {1, 2}, 'AdditionalPaths', '/hooks');
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'RunMat:batch:UnsupportedSignature'), caught);
assert(strcmp(parallel.defaultProfile, 'Processes'), 'factory default profile');
caught = '';
try
  parallel.defaultProfile('NoSuchProfile');
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'RunMat:parallel:defaultProfile:UnknownProfile'), caught);
c = parcluster;
assert(isa(c, 'parallel.cluster.Local') && c.NumWorkers >= 1);
assert(iscell(c.Jobs) && isempty(c.Jobs), 'a new browser session has no jobs');
caught = '';
try
  j = createJob(42);
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'RunMat:createJob:InvalidCluster'), caught);
"#,
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    runtime.dispose();
}

// Browser jobs run on the session's browser worker. The CLI tests
// `independent_jobs_create_submit_wait_and_fetch` and the batch function-job
// tests cover the same statements natively.
#[wasm_bindgen_test(async)]
async fn batch_and_independent_jobs_run_on_the_browser_worker() {
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let payload = shared::execute_script_with_runtime(
        &runtime,
        r#"
j = batch(@plus, 1, {2, 3});
wait(j);
assert(strcmp(j.State, 'finished'), j.State);
out = fetchOutputs(j);
assert(iscell(out) && isequal(size(out), [1 1]) && out{1} == 5);
again = fetchOutputs(j);
assert(again{1} == 5, 'fetchOutputs reads a finished job again');
two = batch(@max, 2, {[4 9 1]});
assert(wait(two, 'finished', 60));
wait(two, 'running');
assert(wait(two, 'running', 0), 'a finished job ran');
r = fetchOutputs(two);
assert(r{1} == 9 && r{2} == 2);
c = parcluster;
jobs = c.Jobs;
assert(iscell(jobs) && isequal(size(jobs), [2 1]));
assert(strcmp(jobs{1}.ID, j.ID) && strcmp(jobs{2}.ID, two.ID));
caught = '';
try
  bad = batch(@error, 0, {'Demo:fail', 'job failed'});
  wait(bad);
  fetchOutputs(bad);
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'Demo:fail'), caught);
job = createJob(c);
createTask(job, @plus, 1, {1, 1});
createTask(job, @times, 1, {3, 4});
assert(strcmp(job.State, 'pending'));
submit(job);
wait(job);
assert(strcmp(job.State, 'finished'), job.State);
results = fetchOutputs(job);
assert(isequal(size(results), [2 1]) && results{1} == 2 && results{2} == 12);
assert(numel(c.Jobs) == 5, 'each submitted task job is in the cluster');
"#,
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    runtime.dispose();
}

// MATLAB R2026a parallel.Cluster settable properties in the browser. The CLI
// test `cluster_settable_properties_reach_jobs_pools_and_stores` covers them
// natively.
#[wasm_bindgen_test(async)]
async fn cluster_settable_properties_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let payload = shared::execute_script_with_runtime(
        &runtime,
        r#"
c = parcluster;
assert(c.NumThreads == 1 && ~c.Modified, 'one browser worker has one thread');
c.NumThreads = 1;
assert(c.NumThreads == 1 && c.Modified);
caught = '';
try
  c.NumThreads = 2;
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'RunMat:parcluster:InvalidNumThreads'), caught);
j = batch(c, @plus, 1, {1, 2});
wait(j);
out = fetchOutputs(j);
assert(out{1} == 3, 'jobs run on a cluster with NumThreads set');
c.PreferredPoolNumWorkers = 1;
assert(c.PreferredPoolNumWorkers == 1);
caught = '';
try
  c.PreferredPoolNumWorkers = 0;
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'RunMat:parcluster:InvalidPreferredPoolNumWorkers'), caught);
p = parpool(c);
assert(p.NumWorkers == 1, 'parpool(c) starts PreferredPoolNumWorkers workers');
delete(p);
caught = '';
try
  parpool(c, c.NumWorkers + 1);
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'RunMat:parpool:InvalidInput'), caught);
assert(isempty(c.JobStorageLocation), 'browser jobs live in the session');
caught = '';
try
  c.JobStorageLocation = '/jobs';
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'RunMat:parcluster:JobStorageUnavailable'), caught);
"#,
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    runtime.dispose();
}

// The serial browser worker runs parfeval graph programs in process. The CLI
// test `unassigned_parallel_calls_set_ans` covers the same statements natively.
#[wasm_bindgen_test(async)]
async fn fetch_outputs_statement_runs_at_nargout_zero_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let payload = shared::execute_script_with_runtime(
        &runtime,
        r#"
ans = 11;
z = parfeval(@pause, 0, 0);
fetchOutputs(z);
assert(ans == 11, 'fetchOutputs on a zero-output future returns nothing');
g = parfeval(@plus, 1, 3, 4);
fetchOutputs(g);
assert(ans == 7, 'suppressed fetchOutputs assigns its first output to ans');
"#,
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    runtime.dispose();
}

#[wasm_bindgen_test(async)]
async fn figure_theme_round_trips_through_browser_runtime() {
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let payload = shared::execute_script_with_runtime(
        &runtime,
        r#"
first = figure('Visible', 'off');
second = figure('Visible', 'off');
dark = theme(first, 'dark');
assert(strcmp(dark.Name, 'Dark Theme'));
assert(strcmp(dark.BaseColorStyle, 'dark'));
assert(strcmp(get(first, 'ThemeMode'), 'manual'));
theme([first;second], dark);
assert(strcmp(theme(second).BaseColorStyle, 'dark'));
set(first, 'ThemeMode', 'auto');
assert(strcmp(get(first, 'ThemeMode'), 'auto'));
assert(strcmp(theme(second).BaseColorStyle, 'dark'));
"#,
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    runtime.dispose();
}

#[wasm_bindgen_test(async)]
async fn figure_theme_changed_fcn_runs_in_the_browser_session() {
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let payload = shared::execute_script_with_runtime(
        &runtime,
        r#"
f = figure('Visible', 'off', 'Theme', 'light');
f.UserData = {};
f.ThemeChangedFcn = @(src, event) set(src.Number, 'UserData', [src.UserData, ...
    {sprintf('%s|%s|%s>%s', class(event), event.EventName, ...
    event.PreviousTheme.BaseColorStyle, event.Theme.BaseColorStyle)}]);
theme(f, 'dark');
assert(isequal(f.UserData, {'matlab.ui.eventdata.ThemeChangedData|ThemeChanged|light>dark'}));
theme(f, 'dark');
f.Theme = 'light';
set(f, 'Theme', 'dark');
assert(numel(f.UserData) == 3);
assert(strcmp(f.UserData{3}(end-9:end), 'light>dark'));
f.ThemeChangedFcn = '';
theme(f, 'light');
assert(numel(f.UserData) == 3);
"#,
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    runtime.dispose();
}

#[wasm_bindgen_test(async)]
async fn figure_theme_changed_fcn_runs_when_the_browser_host_palette_changes() {
    use runmat_plot::styling::{PlotThemeConfig, ThemeVariant};
    let original = runmat_runtime::builtins::plotting::web::current_plot_theme_config();
    let publish = |variant: ThemeVariant| {
        let config = PlotThemeConfig {
            variant,
            ..original.clone()
        };
        runmat_wasm::set_plot_theme_config(serde_wasm_bindgen::to_value(&config).unwrap())
            .expect("the host palette is published");
    };
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct FigureExecution {
        error: Option<shared::ExecError>,
        figures_touched: Vec<u32>,
    }
    publish(ThemeVariant::ModernDark);
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let created: FigureExecution =
        shared::execute_script_payload(&runtime, "f = figure('Visible', 'off');").await;
    assert!(created.error.is_none(), "{:?}", created.error);
    let [handle] = created.figures_touched.as_slice() else {
        panic!("expected one figure, got {:?}", created.figures_touched);
    };
    // The canvas attached to the session is the browser graphics host: it
    // owns the callback queue that carries host palette changes.
    let canvas = create_canvas(320, 240);
    let surface = runmat_wasm::create_plot_surface(canvas.clone().into())
        .await
        .expect("acceptance requires a canvas-compatible WebGPU adapter");
    runmat_wasm::bind_surface_to_figure(surface, *handle).expect("bind the auto Figure");
    runtime
        .attach_graphics_surface(surface)
        .expect("the canvas is the session's browser graphics host");
    let payload = shared::execute_script_with_runtime(
        &runtime,
        r#"
assert(strcmp(f.ThemeMode, 'auto'));
assert(strcmp(theme(f).BaseColorStyle, 'dark'));
f.UserData = {};
f.ThemeChangedFcn = @(src, event) set(src.Number, 'UserData', [src.UserData, ...
    {sprintf('%s|%s>%s', class(event), ...
    event.PreviousTheme.BaseColorStyle, event.Theme.BaseColorStyle)}]);
m = figure('Visible', 'off', 'Theme', 'dark');
m.UserData = 0;
m.ThemeChangedFcn = @(src, event) set(src.Number, 'UserData', src.UserData + 1);
"#,
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    // The host switches to a light palette while the session is idle; the
    // queued request runs the auto Figure's callback once.
    publish(ThemeVariant::ClassicLight);
    let payload = shared::execute_script_with_runtime(
        &runtime,
        r#"
drawnow;
assert(isequal(f.UserData, {'matlab.ui.eventdata.ThemeChangedData|dark>light'}), 'auto Figure runs on a host change');
assert(strcmp(theme(f).BaseColorStyle, 'light'));
assert(m.UserData == 0, 'a manual Figure ignores the host palette');
f.ThemeChangedFcn = '';
"#,
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    publish(ThemeVariant::ModernDark);
    let payload = shared::execute_script_with_runtime(
        &runtime,
        "drawnow; assert(numel(f.UserData) == 1, 'a cleared callback does not run');",
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    runmat_wasm::set_plot_theme_config(serde_wasm_bindgen::to_value(&original).unwrap()).unwrap();
    runtime.dispose();
    runmat_wasm::destroy_plot_surface(surface);
}

#[wasm_bindgen_test(async)]
async fn figure_theme_changed_fcn_runs_on_a_host_palette_change_without_a_canvas() {
    use runmat_plot::styling::{PlotThemeConfig, ThemeVariant};
    let original = runmat_runtime::builtins::plotting::web::current_plot_theme_config();
    let publish = |variant: ThemeVariant| {
        let config = PlotThemeConfig {
            variant,
            ..original.clone()
        };
        runmat_wasm::set_plot_theme_config(serde_wasm_bindgen::to_value(&config).unwrap())
            .expect("the host palette is published");
    };
    publish(ThemeVariant::ModernDark);
    // No canvas is attached: the session's own callback queue carries the
    // host palette change, and drawnow drains it through the headless flush.
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let payload = shared::execute_script_with_runtime(
        &runtime,
        r#"
f = figure('Visible', 'off');
assert(strcmp(f.ThemeMode, 'auto'));
assert(strcmp(theme(f).BaseColorStyle, 'dark'));
f.UserData = {};
f.ThemeChangedFcn = @(src, event) set(src.Number, 'UserData', [src.UserData, ...
    {[class(event) '|' sprintf('%s>%s', event.PreviousTheme.BaseColorStyle, ...
    event.Theme.BaseColorStyle)]}]);
m = figure('Visible', 'off', 'Theme', 'dark');
m.UserData = 0;
m.ThemeChangedFcn = @(src, event) set(src.Number, 'UserData', src.UserData + 1);
"#,
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    publish(ThemeVariant::ClassicLight);
    let payload = shared::execute_script_with_runtime(
        &runtime,
        r#"
drawnow;
assert(isequal(f.UserData, {'matlab.ui.eventdata.ThemeChangedData|dark>light'}), 'auto Figure runs on a host change without a canvas');
assert(strcmp(theme(f).BaseColorStyle, 'light'));
assert(m.UserData == 0, 'a manual Figure ignores the host palette');
"#,
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    // Detaching (with or without a canvas) keeps a session queue, and the
    // callback set earlier moves to it.
    runtime
        .detach_graphics_surface()
        .expect("detach keeps a session callback queue");
    publish(ThemeVariant::ModernDark);
    let payload = shared::execute_script_with_runtime(
        &runtime,
        r#"
drawnow;
assert(numel(f.UserData) == 2, 'the callback still runs after detach');
assert(strcmp(f.UserData{2}, 'matlab.ui.eventdata.ThemeChangedData|light>dark'));
f.ThemeChangedFcn = '';
"#,
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    publish(ThemeVariant::ClassicLight);
    let payload = shared::execute_script_with_runtime(
        &runtime,
        "drawnow; assert(numel(f.UserData) == 2, 'a cleared callback does not run');",
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    runmat_wasm::set_plot_theme_config(serde_wasm_bindgen::to_value(&original).unwrap()).unwrap();
    runtime.dispose();
}

#[wasm_bindgen_test(async)]
async fn app_axes_keep_their_class_parent_and_plot_policy_in_a_browser_session() {
    use runmat_plot::plots::figure::{AxesNextPlot, AxesPresentation, FigureKind};
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct FigureExecution {
        error: Option<shared::ExecError>,
        figures_touched: Vec<u32>,
    }
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let created: FigureExecution = shared::execute_script_payload(
        &runtime,
        r#"
fig = uifigure('Name', 'Browser app', 'Visible', 'off');
assert(isempty(get(fig, 'CurrentAxes')), 'App figure starts without axes');
ax = uiaxes(fig, 'YLim', [-2 6], 'OuterPosition', [20 25 240 180]);
assert(isvalid(ax), 'New UIAxes handle is live');
assert(strcmp(class(ax), 'matlab.ui.control.UIAxes'), 'Exact UIAxes class');
ans = 314;
setappdata(fig, 'scale', 2)
assert(ans == 314, 'setappdata has no output');
setappdata(ax, "scale", {int16([2;3]), true});
"#,
    )
    .await;
    assert!(created.error.is_none(), "{:?}", created.error);
    let [handle] = created.figures_touched.as_slice() else {
        panic!("expected one app figure, got {:?}", created.figures_touched);
    };
    let canvas = create_canvas(640, 480);
    let surface = runmat_wasm::create_plot_surface(canvas.clone().into())
        .await
        .expect("acceptance requires a canvas-compatible WebGPU adapter");
    assert!(
        runtime.attach_graphics_surface(surface).is_err(),
        "an installed but unbound canvas cannot select a Figure implicitly"
    );
    runmat_wasm::bind_surface_to_figure(surface, *handle).expect("bind the actual app Figure");
    runtime
        .attach_graphics_surface(surface)
        .expect("explicit same-worker selected presentation owner");
    let updated = shared::execute_script_with_runtime(
        &runtime,
        r#"
parent = get(ax, 'Parent');
set(parent, 'Name', 'Selected browser app');
assert(strcmp(get(fig, 'Name'), 'Selected browser app'), 'Parent selects the originating figure');
assert(getappdata(parent, "scale") == 2, 'Exact Figure receiver across Browser runs');
settings = getappdata(ax);
assert(isequal(settings.scale, {int16([2;3]), true}), 'Exact axes data and class');
assert(isequal(getappdata(ax, 'scale'), settings.scale), 'AppData forms agree');
assert(isempty(getappdata(ax, 'Scale')), 'Names are case sensitive');
setappdata(ax, 'scale', int16([5;6]));
assert(strcmp(get(ax, 'NextPlot'), 'replacechildren'), 'App axes replacement default');
set(ax, 'Units', 'inches');
assert(all(abs(get(ax, 'Position') * 96 - [20 25 240 180]) < 1e-10), 'Unit conversion preserves geometry');
set(ax, 'Units', 'pixels');
plot(ax, [1 2 3], [1 2 3], 'HandleVisibility', 'off');
plot(ax, [1 2 3], [2 4 2]);
plot(ax, [1 2 3], [3 2 3]);
assert(isequal(get(ax, 'YLim'), [-2 6]), 'Replacement keeps the configured limits');
"#,
    )
    .await;
    assert!(updated.error.is_none(), "{:?}", updated.error);
    let exported = runtime
        .export_figure_scene(*handle, None)
        .await
        .expect("export app figure scene")
        .expect("app figure scene");
    let replayed = runmat_runtime::replay::import_figure_scene_payload_async(&exported)
        .await
        .expect("decode app figure scene")
        .into_figure()
        .expect("rebuild app figure");
    assert_eq!(replayed.kind(), FigureKind::Ui);
    assert_eq!(replayed.len(), 2, "hidden line and last visible line");
    assert_eq!(replayed.plot_axes_indices(), &[0, 0]);
    let axes = replayed.axes_metadata(0).expect("replayed axes");
    assert_eq!(axes.presentation, AxesPresentation::Ui);
    assert_eq!(axes.next_plot, Some(AxesNextPlot::ReplaceChildren));
    assert_eq!(axes.y_limits, Some((-2.0, 6.0)));

    // Complete the actual same-worker render path, rather than accepting a
    // numeric routing acknowledgement or a legacy timeout-as-unit result.
    let visible = shared::execute_script_with_runtime(
        &runtime,
        r#"
set(fig, 'Visible', 'on');
drawnow nocallbacks;
compute_refused = false;
try
    gpuArray(single([1;2]));
catch err
    compute_refused = strcmp(err.identifier, 'RunMat:gpuArray:NoProvider');
end
assert(compute_refused, 'Canvas rendering must not select a compute provider');
"#,
    )
    .await;
    assert!(visible.error.is_none(), "{:?}", visible.error);
    let compute: GpuStatusPayload =
        serde_wasm_bindgen::from_value(runtime.gpu_status().expect("compute status"))
            .expect("compute status payload");
    assert!(
        !compute.requested && !compute.active,
        "selected surface rendering did not enable compute: {compute:?}"
    );
    let original_epoch = runtime.capture_app_graphics_pointer_epoch(surface).unwrap();
    assert!(runtime
        .read_app_figure_inspector(surface, original_epoch)
        .is_ok());
    runtime
        .detach_graphics_surface()
        .expect("retire the language session attachment before selecting the receipt fixture");
    {
        use runmat_runtime::context::{
            FigureInspectorEdit, GraphicsCallbackPolicy, GraphicsCallbackReceipt,
            GraphicsFlushDisposition, GraphicsFlushRate, GraphicsFlushRequest,
            GraphicsInspectorValue, GraphicsPresentation, RuntimeContext,
            RuntimeGraphicsCallbackQueue, RuntimeGraphicsPresentationService, RuntimeGraphicsScene,
            WebGraphicsAttachment,
        };
        use std::{num::NonZeroUsize, rc::Rc};
        let selected = RuntimeContext::new(Rc::new(
            runmat_runtime::execution::RuntimeExecutionService::new(),
        ));
        let gui = runmat_config::runtime::GuiConfig::default();
        let callbacks = RuntimeGraphicsCallbackQueue::new_for_selected(
            &selected,
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(1).unwrap(),
        );
        let port = runmat_runtime::builtins::plotting::web::capture_surface_presentation_port(
            &selected, surface,
        )
        .expect("capture the existing exact surface/Figure binding");
        let receiver = port.receiver().expect("exact bound Figure receiver");
        let presentation = Rc::new(
            WebGraphicsAttachment::new(
                &selected,
                port,
                callbacks.downgrade(),
                gui.maximum_snapshot_bytes,
            )
            .expect("real selected service for terminal receipt observation"),
        );
        let ports = selected
            .service_ports()
            .clone()
            .with_graphics_presentation(presentation.clone());
        let selected = selected.with_service_ports(ports);
        let request = GraphicsFlushRequest {
            rate: GraphicsFlushRate::Immediate,
            callbacks: GraphicsCallbackPolicy::Defer,
        };
        let mut foreign_attempt = presentation
            .prepare_flush_in_context(&selected, request)
            .expect("prepare against the original surface owner");
        let foreign = RuntimeContext::new(Rc::new(
            runmat_runtime::execution::RuntimeExecutionService::new(),
        ));
        let refused = {
            let _scope = foreign.enter();
            let mut poll_context = std::task::Context::from_waker(std::task::Waker::noop());
            std::future::Future::poll(foreign_attempt.as_mut(), &mut poll_context)
        };
        let std::task::Poll::Ready(Err(error)) = refused else {
            panic!("foreign Runtime must be refused before rendering");
        };
        assert_eq!(error.identifier(), Some("RunMat:graphics:WebSurfaceScope"));
        assert_eq!(
            foreign_attempt.disposition(),
            GraphicsFlushDisposition::NotPublished
        );

        let mut operation = presentation
            .prepare_flush_in_context(&selected, request)
            .expect("prepare the exact retained frame");
        assert_eq!(
            operation.disposition(),
            GraphicsFlushDisposition::NotPublished
        );
        let receipt = operation
            .as_mut()
            .await
            .expect("actual canvas presentation");
        assert_eq!(receipt.presentation, GraphicsPresentation::Presented);
        assert_eq!(receipt.callbacks, GraphicsCallbackReceipt::Deferred);
        assert_eq!(operation.disposition(), GraphicsFlushDisposition::Published);
        // Encode before yielding: the canvas holds the frame only until
        // the presenting task ends.
        let (nonzero, colors) = rendered_pixel_stats(&canvas).await;
        assert!(nonzero > 0, "real canvas received a frame");
        assert!(colors > 1, "real plotted scene, not only a blank canvas");

        let (mut panel, initial) = selected.open_figure_inspector(&receiver).unwrap();
        assert_eq!(initial.name(), "Selected browser app");
        assert!(initial.visible());
        let stale = panel.refresh(&selected).unwrap();
        let foreign_edit = panel.refresh(&selected).unwrap();
        let foreign_ports = foreign
            .service_ports()
            .clone()
            .with_graphics_presentation(presentation.clone());
        let foreign = foreign.with_service_ports(foreign_ports);
        assert_eq!(
            foreign_edit
                .apply(&foreign, FigureInspectorEdit::Visible(false))
                .await
                .unwrap_err()
                .identifier(),
            Some("RunMat:inspect:SelectionUnavailable")
        );
        initial
            .apply(
                &selected,
                FigureInspectorEdit::Name("Edited in selected inspector".into()),
            )
            .await
            .expect("normal selected property mutation and canvas receipt");
        assert!(
            stale
                .apply(&selected, FigureInspectorEdit::Name("stale edit".into()))
                .await
                .is_err(),
            "an older pane must not edit a replacement scene"
        );
        let before_reselect = panel.refresh(&selected).unwrap();
        let forged =
            runmat_value::GraphicsReceiverRef::issued(receiver.kind(), receiver.generation());
        assert!(selected.open_figure_inspector(&forged).is_err());
        assert!(panel.reselect(&selected, &forged).is_err());
        assert_eq!(
            panel.refresh(&selected).unwrap().name(),
            "Edited in selected inspector"
        );

        let scene = RuntimeGraphicsScene::capture_visible_figure(&receiver).unwrap();
        let axes = runmat_runtime::builtins::plotting::axes_graphics_receiver_for_scene(
            scene.receiver(),
            scene.scene(),
            0,
        )
        .unwrap()
        .expect("exact typed UIAxes from the already presented app scene");
        let subjects = [receiver.clone(), axes.clone()];
        let common = panel.reselect_objects(&selected, &subjects).unwrap();
        assert_eq!(common.object_count(), 2);
        assert!(common.can_edit_visible());
        assert_eq!(common.visible(), GraphicsInspectorValue::Uniform(true));
        assert_eq!(common.name(), None, "a Figure-only property is not shared");
        assert_eq!(common.number_title(), None);
        assert!(
            panel.refresh(&selected).is_err(),
            "a group issues no scalar edit"
        );
        let forged_axes = runmat_value::GraphicsReceiverRef::issued(axes.kind(), axes.generation());
        assert!(panel
            .reselect_objects(&selected, &[receiver.clone(), forged_axes])
            .is_err());
        assert_eq!(
            panel.refresh_objects(&selected).unwrap().object_count(),
            2,
            "refusal leaves the originally admitted group selected",
        );
        assert_eq!(
            before_reselect
                .apply(&selected, FigureInspectorEdit::Visible(false))
                .await
                .unwrap_err()
                .identifier(),
            Some("RunMat:inspect:SelectionUnavailable"),
            "selecting a group revokes the old Figure edit even with the same scene"
        );
        // A real Figure + UIAxes edit commits one successor through the
        // selected renderer, leaving no intermediate partially edited scene.
        let scene = || {
            runmat_runtime::builtins::plotting::capture_figure_persistence_snapshot(
                &[runmat_runtime::builtins::plotting::FigureHandle::from(
                    *handle,
                )],
                1,
                gui.maximum_snapshot_bytes.get(),
            )
            .unwrap()
            .entries
            .pop()
            .unwrap()
        };
        let before = scene();
        let stale_group = panel.refresh_objects(&selected).unwrap();
        common
            .apply_visible(&selected, false)
            .await
            .expect("publish one combined Figure and UIAxes visibility update");
        let hidden = scene();
        assert_eq!(hidden.revision, before.revision.wrapping_add(1));
        assert!(!hidden.scene_lease.shares_lease(&before.scene_lease));
        assert!(!hidden.figure.visible);
        assert!(!hidden.figure.axes_metadata(0).unwrap().axes_style.visible);
        assert!(stale_group.apply_visible(&selected, true).await.is_err());

        let old_group = panel.refresh_objects(&selected).unwrap();
        assert_eq!(old_group.visible(), GraphicsInspectorValue::Uniform(false));
        let current_group = panel.reselect_objects(&selected, &subjects).unwrap();
        assert_eq!(
            old_group
                .apply_visible(&selected, true)
                .await
                .unwrap_err()
                .identifier(),
            Some("RunMat:inspect:SelectionUnavailable"),
            "group reselection revokes a receipt without changing the scene",
        );
        assert!(scene().scene_lease.shares_lease(&hidden.scene_lease));
        current_group.apply_visible(&selected, true).await.unwrap();
        let shown = scene();
        assert_eq!(shown.revision, hidden.revision.wrapping_add(1));
        assert!(shown.figure.visible);
        assert!(shown.figure.axes_metadata(0).unwrap().axes_style.visible);

        assert_eq!(
            panel.reselect(&selected, &receiver).unwrap().name(),
            "Edited in selected inspector"
        );
        let before_reopen = panel.refresh(&selected).unwrap();
        let (replacement, reopened) = selected.open_figure_inspector(&receiver).unwrap();
        assert!(panel.refresh(&selected).is_err());
        assert!(before_reopen
            .apply(&selected, FigureInspectorEdit::Visible(false))
            .await
            .is_err());
        drop(panel); // retiring an older panel cannot revoke its successor
        assert!(replacement.refresh(&selected).unwrap().visible());

        let before_cancel = reopened.apply(&selected, FigureInspectorEdit::Visible(false));
        let replacement_token = runmat_execution::cancellation::CancellationSource::new();
        let token_scope = selected.scoped_cancellation_token(replacement_token.token());
        assert_eq!(
            before_cancel.await.unwrap_err().identifier(),
            // Cancellation inside a runtime context carries the session's
            // error namespace (`error_namespace`, "RunMat" by default).
            Some("RunMat:Cancelled"),
        );
        drop(token_scope);
        drop(
            replacement
                .refresh(&selected)
                .unwrap()
                .apply(&selected, FigureInspectorEdit::Visible(false)),
        );
        assert!(replacement.refresh(&selected).unwrap().visible());
        let edit = replacement
            .refresh(&selected)
            .unwrap()
            .apply(&selected, FigureInspectorEdit::Visible(false));
        replacement.close();
        assert_eq!(
            edit.await.unwrap_err().identifier(),
            Some("RunMat:inspect:SelectionUnavailable"),
        );

        let (panel, snapshot) = selected.open_figure_inspector(&receiver).unwrap();
        assert!(
            snapshot.visible(),
            "retiring a pane must not edit its Figure"
        );
        drop(panel);
        assert!(snapshot
            .apply(&selected, FigureInspectorEdit::Visible(false))
            .await
            .is_err());

        let (objects, common) = selected.open_graphics_inspector(&subjects).unwrap();
        assert_eq!(common.object_count(), 2);
        assert_eq!(
            objects.refresh_objects(&selected).unwrap().visible(),
            GraphicsInspectorValue::Uniform(true)
        );
        objects.close();
        presentation.retire();
        assert!(presentation
            .prepare_flush_in_context(&selected, request)
            .is_err());
        assert!(selected.open_figure_inspector(&receiver).is_err());
        assert!(selected.open_graphics_inspector(&subjects).is_err());
        callbacks.close();
    }
    runtime
        .attach_graphics_surface(surface)
        .expect("explicitly restore the language owner for close/reset checks");
    let replacement_epoch = runtime.capture_app_graphics_pointer_epoch(surface).unwrap();
    assert_ne!(replacement_epoch, original_epoch);
    assert!(
        runtime
            .read_app_figure_inspector(surface, original_epoch)
            .is_err(),
        "the same canvas and Figure after reattach are not the original inspector authority"
    );
    assert!(
        runtime
            .read_app_figure_inspector(surface, replacement_epoch)
            .is_err(),
        "the replacement must present its own frame before the inspector can read it"
    );
    let hover = serde::Serialize::serialize(
        &serde_json::json!({"kind": "mouseMove", "x": 12, "y": 20}),
        &serde_wasm_bindgen::Serializer::json_compatible(),
    )
    .unwrap();
    assert!(
        runtime
            .handle_app_graphics_pointer(surface, replacement_epoch, hover)
            .await
            .is_err(),
        "passive hover also requires a frame presented by the replacement"
    );

    let table_written = shared::execute_script_with_runtime(
        &runtime,
        r#"
dataTable = uitable(fig, 'Data', [1 2; 3 4]);
assert(isgraphics(dataTable), 'UITable must belong to the live Figure');
setappdata(dataTable, 'scale', int16([12; 34]));
assert(isequal(getappdata(dataTable, 'scale'), int16([12; 34])));
assert(isequal(getappdata(ax, 'scale'), int16([5; 6])), 'Table write changed the axes');
"#,
    )
    .await;
    assert!(table_written.error.is_none(), "{:?}", table_written.error);

    let closed = shared::execute_script_with_runtime(
        &runtime,
        r#"
stored = getappdata(dataTable);
assert(isequal(stored.scale, int16([12; 34])), 'Retained UITable data lost its type or shape');
assert(isequal(getappdata(dataTable, 'scale'), stored.scale));
cla(ax, 'reset');
assert(isvalid(ax), 'Reset preserves the axes handle');
assert(isequal(getappdata(ax, 'scale'), int16([5;6])), 'Reset preserves axes AppData');
assert(strcmp(get(ax, 'NextPlot'), 'replace'), 'Reset selects replacement');
assert(all(abs(get(ax, 'Position') - [20 25 240 180]) < 1e-10), 'Reset keeps the axes rectangle');
close(fig);
assert(~isvalid(fig), 'Closing typed app Figure retires its exact receiver');
assert(~isvalid(ax), 'Closing the exact parent retires the axes');
retiredAppData = false;
try
    ignored = getappdata(ax);
catch
    retiredAppData = true;
end
assert(retiredAppData, 'Retired axes cannot expose AppData');
assert(~isgraphics(dataTable), 'Closing a Figure must retire its UITable handle');
retiredTableData = false;
try
    ignored = getappdata(dataTable);
catch err
    retiredTableData = strcmp(err.identifier, 'RunMat:graphics:ReceiverRetired');
end
assert(retiredTableData, 'Closing a Figure must retire its UITable AppData');
"#,
    )
    .await;
    assert!(closed.error.is_none(), "{:?}", closed.error);
    runtime.dispose();
    runmat_wasm::destroy_plot_surface(surface);
}

#[wasm_bindgen_test(async)]
async fn visible_uifigure_mounts_the_selected_canvas_during_its_original_run() {
    use futures::channel::oneshot;
    use serde::Serialize;
    use std::{cell::Cell, cell::RefCell, rc::Rc};

    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct FigureExecution {
        error: Option<shared::ExecError>,
        figures_touched: Vec<u32>,
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct PointerSelection {
        run_generation: u32,
        surface_epoch: u32,
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct InspectorSnapshot {
        name: String,
        number_title: bool,
        visible: bool,
    }

    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let surface = runmat_wasm::create_plot_surface(create_canvas(640, 480).into())
        .await
        .expect("acceptance requires a canvas-compatible WebGPU adapter");
    let committed = Rc::new(Cell::new(None));
    let published = Closure::<dyn FnMut(u32)>::new({
        let committed = committed.clone();
        move |figure| {
            assert!(committed.replace(Some(figure)).is_none());
        }
    });
    let mount = js_sys::Object::new();
    js_sys::Reflect::set(&mount, &"surfaceId".into(), &surface.into()).unwrap();
    js_sys::Reflect::set(&mount, &"published".into(), published.as_ref()).unwrap();
    let request = Rc::new(RefCell::new(None));
    let opener = Closure::<dyn FnMut(JsValue) -> JsValue>::new({
        let request = request.clone();
        move |signal: JsValue| {
            assert!(request
                .replace(Some(signal.dyn_into::<web_sys::AbortSignal>().unwrap()))
                .is_none());
            mount.clone().into()
        }
    });
    runtime
        .set_app_graphics_surface_opener(opener.as_ref().clone())
        .expect("select the dormant owner before executing the language");
    assert!(runtime.capture_app_graphics_pointer_epoch(surface).is_err());

    let suspend = || {
        let (reached, waiting) = oneshot::channel();
        let (release, suspended) = oneshot::channel();
        let input = Closure::<dyn FnMut(JsValue) -> JsValue>::new({
            let mut reached = Some(reached);
            let mut suspended = Some(suspended);
            move |_| {
                reached.take().unwrap().send(()).unwrap();
                let suspended = suspended.take().unwrap();
                wasm_bindgen_futures::future_to_promise(async move {
                    suspended
                        .await
                        .map_err(|_| JsValue::from_str("acceptance input dropped"))?;
                    Ok(JsValue::from_str("resume"))
                })
                .into()
            }
        });
        (input, waiting, release)
    };
    let (input, waiting, release) = suspend();
    runtime.set_input_handler(input.as_ref().clone()).unwrap();
    assert!(runtime
        .capture_active_app_graphics_pointer_selection(surface)
        .is_err());
    let script = r#"
hidden = uifigure('Visible', 'off');
close(hidden);
fig = uifigure('Name', 'Selected app', 'NumberTitle', 'off');
ax = uiaxes(fig);
plot(ax, 1:3, [1 3 2]);
drawnow nocallbacks;
assert(strcmp(input('Run is suspended: ', 's'), 'resume'));
assert(isvalid(fig) && isvalid(ax), 'Original app figure and axes remain live');
"#;
    let execution_request = serde_json::json!({
        "source": {"kind": "text", "name": "<app-input-acceptance>", "text": script},
        "allowActiveAppGraphicsInput": true,
    })
    .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
    .unwrap();
    let hover = serde_json::json!({"kind": "mouseMove", "x": 12, "y": 20})
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .unwrap();
    let pressed_move = serde_json::json!({"kind": "mouseMove", "x": 12, "y": 20, "buttons": 1})
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .unwrap();
    let execution = std::pin::pin!(runtime.execute_request_js(execution_request));
    let execution = match futures::future::select(execution, waiting).await {
        futures::future::Either::Right((reached, execution)) => {
            reached.expect("run did not reach the suspended input");
            execution
        }
        futures::future::Either::Left((ended, _)) => {
            panic!("run completed before the suspended input: {ended:?}");
        }
    };
    let selection = {
        assert!(runtime.capture_app_graphics_pointer_epoch(surface).is_err());
        assert!(runtime.detach_graphics_surface().is_err());
        let selection: PointerSelection = serde_wasm_bindgen::from_value(
            runtime
                .capture_active_app_graphics_pointer_selection(surface)
                .unwrap(),
        )
        .unwrap();
        assert!(runtime
            .begin_active_app_graphics_editor(
                surface,
                selection.run_generation + 1,
                selection.surface_epoch,
                12.0,
                20.0,
            )
            .is_err());
        assert!(runtime
            .begin_active_app_graphics_editor(
                surface,
                selection.run_generation,
                selection.surface_epoch + 1,
                12.0,
                20.0,
            )
            .is_err());
        assert!(
            runtime
                .begin_active_app_graphics_editor(
                    surface,
                    selection.run_generation,
                    selection.surface_epoch,
                    12.0,
                    20.0,
                )
                .unwrap()
                .is_null(),
            "a real surface without an editor grants no focus"
        );
        let busy_read = runtime
            .read_app_figure_inspector(surface, selection.surface_epoch)
            .expect_err("the exact frame cannot be inspected during foreground execution");
        assert_eq!(
            busy_read.as_string().as_deref(),
            Some("RunMat session already has an in-flight request"),
        );
        assert!(runtime
            .handle_active_app_graphics_pointer(
                surface,
                selection.run_generation + 1,
                selection.surface_epoch,
                hover.clone(),
            )
            .await
            .is_err());
        assert!(runtime
            .handle_active_app_graphics_pointer(
                surface,
                selection.run_generation,
                selection.surface_epoch + 1,
                hover.clone(),
            )
            .await
            .is_err());
        assert!(!runtime
            .handle_active_app_graphics_pointer(
                surface,
                selection.run_generation,
                selection.surface_epoch,
                hover.clone(),
            )
            .await
            .unwrap());
        assert!(
            runtime
                .handle_active_app_graphics_pointer(
                    surface,
                    selection.run_generation,
                    selection.surface_epoch,
                    pressed_move,
                )
                .await
                .is_err(),
            "a control-free selected Figure admits passive hover, not a drag"
        );
        release.send(()).unwrap();
        selection
    };
    let created: FigureExecution =
        serde_wasm_bindgen::from_value(execution.await.unwrap()).unwrap();
    assert!(created.error.is_none(), "{:?}", created.error);
    assert!(runtime
        .capture_active_app_graphics_pointer_selection(surface)
        .is_err());
    assert!(runtime
        .begin_active_app_graphics_editor(
            surface,
            selection.run_generation,
            selection.surface_epoch,
            12.0,
            20.0,
        )
        .is_err());
    assert!(runtime
        .handle_active_app_graphics_pointer(
            surface,
            selection.run_generation,
            selection.surface_epoch,
            hover.clone(),
        )
        .await
        .is_err());
    let figure = committed
        .get()
        .expect("owner received the committed Figure");
    assert!(created.figures_touched.contains(&figure));
    assert!(!request.borrow().as_ref().unwrap().aborted());
    let epoch = runtime.capture_app_graphics_pointer_epoch(surface).unwrap();
    let theme = runmat_runtime::builtins::plotting::web::current_plot_theme_config();
    runmat_wasm::set_plot_theme_config(serde_wasm_bindgen::to_value(&theme).unwrap())
        .expect("theme redraw keeps the current selected frame on its original canvas");
    assert!(
        !runtime
            .handle_app_graphics_pointer(surface, epoch, hover.clone())
            .await
            .unwrap(),
        "passive hover still works after redraw without invoking a control"
    );
    let snapshot: InspectorSnapshot =
        serde_wasm_bindgen::from_value(runtime.read_app_figure_inspector(surface, epoch).unwrap())
            .expect("selected read-only inspector fields");
    assert_eq!(snapshot.name, "Selected app");
    assert!(!snapshot.number_title);
    assert!(snapshot.visible);
    assert!(runtime
        .read_app_figure_inspector(surface.wrapping_add(1), epoch)
        .is_err());

    for opted_in in [false, true] {
        let (input, waiting, release) = suspend();
        runtime.set_input_handler(input.as_ref().clone()).unwrap();
        let request = serde_json::json!({
            "source": {
                "kind": "text",
                "name": "<retained-app-input-acceptance>",
                "text": "assert(isvalid(fig)); assert(strcmp(input('Next run: ', 's'), 'resume'));",
            },
            "retainFigures": true,
            "allowActiveAppGraphicsInput": opted_in,
        })
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .unwrap();
        let execution = std::pin::pin!(runtime.execute_request_js(request));
        let execution = match futures::future::select(execution, waiting).await {
            futures::future::Either::Right((reached, execution)) => {
                reached.expect("the later run reached its own suspended input");
                execution
            }
            futures::future::Either::Left((ended, _)) => {
                panic!("later run completed before suspended input: {ended:?}");
            }
        };
        assert!(runtime.capture_app_graphics_pointer_epoch(surface).is_err());
        assert!(
            runtime
                .handle_active_app_graphics_pointer(
                    surface,
                    selection.run_generation,
                    epoch,
                    hover.clone()
                )
                .await
                .is_err(),
            "the mounting run's input can never replay"
        );
        let current = runtime.capture_active_app_graphics_pointer_selection(surface);
        if opted_in {
            let current: PointerSelection =
                serde_wasm_bindgen::from_value(current.unwrap()).unwrap();
            assert_ne!(current.run_generation, selection.run_generation);
            assert_eq!(current.surface_epoch, epoch, "no remount or new attachment");
            assert!(runtime
                .capture_active_app_graphics_pointer_selection(surface.wrapping_add(1))
                .is_err());
            assert!(
                !runtime
                    .handle_active_app_graphics_pointer(
                        surface,
                        current.run_generation,
                        current.surface_epoch,
                        hover.clone()
                    )
                    .await
                    .unwrap(),
                "passive hover can render without claiming a callback"
            );
        } else {
            assert!(
                current.is_err(),
                "no foreground lease without explicit opt-in"
            );
        }
        release.send(()).unwrap();
        let completed: FigureExecution =
            serde_wasm_bindgen::from_value(execution.await.unwrap()).unwrap();
        assert!(completed.error.is_none(), "{:?}", completed.error);
        assert!(runtime
            .capture_active_app_graphics_pointer_selection(surface)
            .is_err());
        assert_eq!(
            runtime.capture_app_graphics_pointer_epoch(surface).unwrap(),
            epoch
        );
    }
    assert_eq!(committed.get(), Some(figure));
    assert!(!request.borrow().as_ref().unwrap().aborted());
    let exported = runtime
        .export_figure_scene(figure, None)
        .await
        .expect("export the selected Figure")
        .expect("selected Figure has a scene");
    let scene = runmat_runtime::replay::import_figure_scene_payload_async(&exported)
        .await
        .expect("decode selected Figure")
        .into_figure()
        .expect("rebuild selected Figure");
    assert_eq!(scene.name.as_deref(), Some("Selected app"));
    assert_eq!(scene.len(), 1);
    runtime
        .detach_graphics_surface()
        .expect("retire the same mount");
    assert!(request.borrow().as_ref().unwrap().aborted());
    assert!(runtime.read_app_figure_inspector(surface, epoch).is_err());
    runtime.dispose();
    runmat_wasm::destroy_plot_surface(surface);
}

/// MATLAB R2026a: a call statement runs with nargout = 0, displayed or
/// suppressed; ans takes the first output the callee assigned, and a
/// no-output callee runs without error. periodogram plots at nargout 0.
/// https://www.mathworks.com/help/matlab/ref/nargout.html (Tips),
/// https://www.mathworks.com/help/matlab/ref/ans.html,
/// https://www.mathworks.com/help/signal/ref/periodogram.html
#[wasm_bindgen_test(async)]
async fn statement_calls_run_at_nargout_zero_in_browser() {
    #[derive(serde::Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct StatementExecution {
        error: Option<shared::ExecError>,
        figures_touched: Vec<u32>,
    }
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let executed: StatementExecution = shared::execute_script_payload(
        &runtime,
        r#"
twice(4);
assert(ans == 8, 'suppressed call sets ans');
seen()
assert(ans == 0, 'callee sees nargout 0');
ans = 5;
noout();
noout
h = @noout;
h();
maybe(0);
assert(ans == 5, 'unassigned first output leaves ans');
k = @() 9;
k();
assert(ans == 9, 'anonymous statement value is ans');
max([1 9 3]);
assert(ans == 9, 'builtin statement sets ans');
periodogram(sin(2*pi*4*(0:63)/32));
function noout()
end
function r = twice(x)
r = 2 * x;
end
function r = maybe(x)
if x
r = 1;
end
end
function r = seen()
r = nargout;
end
"#,
    )
    .await;
    assert!(executed.error.is_none(), "{:?}", executed.error);
    assert_eq!(executed.figures_touched.len(), 1, "periodogram plots once");
}

#[wasm_bindgen_test(async)]
async fn impedance_loop_executes_without_runtime_error() {
    shared::assert_impedance_loop_executes_without_runtime_error().await;
}

#[wasm_bindgen_test(async)]
async fn slice_end_arithmetic_executes_without_runtime_error() {
    shared::assert_slice_end_arithmetic_executes_without_runtime_error().await;
}

#[wasm_bindgen_test(async)]
async fn tic_toc_loop_executes_without_runtime_error() {
    shared::assert_tic_toc_loop_executes_without_runtime_error().await;
}

#[wasm_bindgen_test(async)]
async fn symbolic_limit_workflow_executes_without_runtime_error() {
    shared::assert_symbolic_limit_workflow_executes_without_runtime_error().await;
}

#[wasm_bindgen_test(async)]
async fn signal_compatibility_harness_executes_without_runtime_error() {
    shared::assert_signal_compatibility_harness_executes_without_runtime_error().await;
}
