//! The documented `matlab.unittest.selectors` examples (R2026a HasTag,
//! HasBaseFolder and HasName pages), the TestTask `Selector` property,
//! `table(results)`, a TestResult saved to a MAT-file and loaded in a new
//! session, and FileCollection arrays with one element per path.

use std::path::Path;
use std::process::Command;

fn run(project: &Path, arguments: &[&str]) -> (bool, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_runmat"))
        .current_dir(project)
        .env("RUNMAT_PACKAGE_CACHE_DIR", project.join("package-cache"))
        .env("NO_GUI", "1")
        .args(["--color", "never", "--no-jit", "--offline"])
        .args(arguments)
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    (output.status.success(), text)
}

fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

const EXAMPLE_TEST: &str = r#"classdef ExampleTest < matlab.unittest.TestCase
    methods (Test)
        function testA(testCase)
            testCase.verifyFail("Not yet implemented.")
        end
    end
    methods (Test, TestTags={'Unit'})
        function testB(testCase)
            testCase.verifyFail("Not yet implemented.")
        end
        function testC(testCase)
            testCase.verifyFail("Not yet implemented.")
        end
    end
    methods (Test, TestTags={'Unit','FeatureA'})
        function testD(testCase)
            testCase.verifyFail("Not yet implemented.")
        end
    end
    methods (Test, TestTags={'System','FeatureB'})
        function testE(testCase)
            testCase.verifyFail("Not yet implemented.")
        end
    end
end
"#;

fn feature_test(name: &str) -> String {
    format!(
        r#"classdef {name} < matlab.unittest.TestCase
    methods (Test)
        function defaultBehavior(testCase)
            testCase.verifyFail("Add code to test default behavior.")
        end
        function otherBehavior(testCase)
            testCase.verifyFail("Add code to test nondefault behavior.")
        end
    end
end
"#
    )
}

#[test]
fn documented_selector_examples_select_tests() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path();
    write(&project.join("ExampleTest.m"), EXAMPLE_TEST);
    write(
        &project
            .join("myTests")
            .join("feature1")
            .join("Feature1Test.m"),
        &feature_test("Feature1Test"),
    );
    write(
        &project
            .join("myTests")
            .join("feature2")
            .join("Feature2Test.m"),
        &feature_test("Feature2Test"),
    );
    write(
        &project.join("selectors.m"),
        r#"import matlab.unittest.TestSuite
import matlab.unittest.selectors.HasTag
import matlab.unittest.selectors.HasBaseFolder
import matlab.unittest.selectors.HasName
import matlab.unittest.selectors.HasProcedureName
import matlab.unittest.constraints.StartsWithSubstring
import matlab.unittest.constraints.ContainsSubstring

% HasTag page
suite = testsuite("ExampleTest");
assert(numel(suite) == 5, 'five tests');
suite1 = suite.selectIf(HasTag("Unit"));
assert(numel(suite1) == 3, 'three Unit tests');
assert(all(ismember(string({suite1.ProcedureName}), ["testB" "testC" "testD"])), 'Unit names');
suite2 = suite.selectIf(~HasTag);
assert(numel(suite2) == 1 && strcmp(suite2.ProcedureName, 'testA'), 'untagged');
suite3 = TestSuite.fromClass(?ExampleTest, HasTag(StartsWithSubstring("Feature")));
assert(numel(suite3) == 2, 'Feature tags');
results = run(suite3);
assert(numel(results) == 2 && all([results.Failed]), 'two verification failures');
assert(isa(HasTag("Unit") & HasName("ExampleTest/testD"), 'matlab.unittest.selectors.AndSelector'), 'and');
assert(isa(HasTag("Unit") | HasTag("System"), 'matlab.unittest.selectors.OrSelector'), 'or');
assert(isa(~HasTag, 'matlab.unittest.selectors.NotSelector'), 'not');
both = suite.selectIf(HasTag("Unit") & HasProcedureName("testD"));
assert(numel(both) == 1, 'and selects one');
either = suite.selectIf(HasTag("System") | HasProcedureName("testA"));
assert(numel(either) == 2, 'or selects two');

% HasBaseFolder page
suite = testsuite("myTests","IncludeSubfolders",true);
assert(numel(suite) == 4, 'four folder tests');
suite1 = suite.selectIf(HasBaseFolder(fullfile(pwd,"myTests","feature1")));
assert(numel(suite1) == 2 && all(startsWith(string({suite1.Name}), "Feature1Test")), 'feature1');
suite2 = suite.selectIf(~HasBaseFolder(fullfile(pwd,"myTests","feature1")));
assert(numel(suite2) == 2 && all(startsWith(string({suite2.Name}), "Feature2Test")), 'not feature1');
% The base folder is a full path under a random temp folder, which may itself hold a "2".
suite3 = TestSuite.fromFolder("myTests", HasBaseFolder(ContainsSubstring("feature2")), "IncludingSubfolders",true);
assert(numel(suite3) == 2 && all(startsWith(string({suite3.Name}), "Feature2Test")), 'contains 2');
results = run(suite3);
assert(numel(results) == 2, 'ran feature2');

% HasName page
suite = testsuite("myTests","IncludeSubfolders",true);
one = suite.selectIf(HasName("Feature1Test/defaultBehavior"));
assert(numel(one) == 1, 'full name');
named = suite.selectIf(HasName(ContainsSubstring("default")) | HasName(ContainsSubstring("other")));
assert(numel(named) == 4, 'either substring');
byValue = suite.selectIf("ProcedureName", "default*");
assert(numel(byValue) == 2, 'name-value wildcard');

% Matches and IsSubsetOf constraints (their MATLAB pages' semantics)
import matlab.unittest.constraints.Matches
import matlab.unittest.constraints.IsSubsetOf
m = Matches("^som", IgnoringCase=true);
assert(isa(m, 'matlab.unittest.constraints.Matches') && m.IgnoreCase && m.Expression == "^som", 'Matches properties');
anchored = suite.selectIf(HasName(Matches("^Feature1Test/")));
assert(numel(anchored) == 2 && all(startsWith(string({anchored.Name}), "Feature1Test")), 'anchored Matches');
pattern = suite.selectIf(HasProcedureName(Matches("[dD]efault")));
assert(numel(pattern) == 2, 'unanchored Matches');
assert(isempty(suite.selectIf(HasName(Matches("^feature")))), 'case-sensitive Matches');
assert(numel(suite.selectIf(HasName(Matches("^feature", IgnoringCase=true)))) == 4, 'IgnoringCase Matches');
notOther = suite.selectIf(~HasProcedureName(Matches("^other")));
assert(numel(notOther) == 2, 'negated Matches');
tagged = testsuite("ExampleTest");
subset = tagged.selectIf(HasTag(IsSubsetOf(["System" "FeatureA"])));
assert(numel(subset) == 2 && all(ismember(string({subset.ProcedureName}), ["testD" "testE"])), 'IsSubsetOf tags');
s = IsSubsetOf({'c','a','b'});
assert(isa(s, 'matlab.unittest.constraints.IsSubsetOf') && isequal(s.Superset, {'c','a','b'}), 'IsSubsetOf property');
assert(numel(suite.selectIf(HasProcedureName(IsSubsetOf({'otherBehavior'})))) == 2, 'IsSubsetOf cell');
try
    Matches("(");
    error('fixture:noerror', 'an invalid expression must fail');
catch err
    assert(~strcmp(err.identifier, 'fixture:noerror'), err.message);
end

% table(results) and a saved TestResult
results = runtests("ExampleTest");
rt = table(results);
assert(istable(rt) && height(rt) == 5, 'table rows');
assert(isequal(rt.Properties.VariableNames, {'Name','Passed','Failed','Incomplete','Duration','Details'}), 'table variables');
assert(all(rt.Failed), 'failed column');
save("results.mat", "results");
disp('SELECTORS_OK')
"#,
    );
    let (ok, text) = run(project, &["run", "selectors.m"]);
    assert!(ok && text.contains("SELECTORS_OK"), "{text}");

    write(
        &project.join("reload.m"),
        r#"loaded = load("results.mat");
assert(isa(loaded.results, 'matlab.unittest.TestResult'), 'class');
assert(numel(loaded.results) == 5 && all([loaded.results.Failed]), 'values');
disp('RELOAD_OK')
"#,
    );
    let (ok, text) = run(project, &["run", "reload.m"]);
    assert!(ok && text.contains("RELOAD_OK"), "{text}");
}

#[test]
fn test_task_selector_runs_only_selected_tests() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path();
    write(&project.join("tests").join("ExampleTest.m"), EXAMPLE_TEST);
    write(
        &project.join("feature1").join("Feature1Test.m"),
        &feature_test("Feature1Test"),
    );
    write(
        &project.join("buildfile.m"),
        r#"function plan = buildfile
import matlab.buildtool.tasks.TestTask
import matlab.unittest.selectors.*
import matlab.unittest.constraints.ContainsSubstring
plan = buildplan;
plan("unit") = TestTask("tests", Selector=HasTag("Unit") & ~HasTag("FeatureA"));
plan("both") = TestTask("tests", Tag="Unit", Selector=matlab.unittest.selectors.HasTag("FeatureA"));
plan("folder") = TestTask(Selector= ...
    HasBaseFolder(fullfile(pwd,"feature1")) & HasName(ContainsSubstring("default")));
end
"#,
    );
    write(
        &project.join("inspect.m"),
        r#"plan = buildfile;
t = plan("unit");
assert(isa(t.Selector, 'matlab.unittest.selectors.AndSelector'), 'Selector property');
disp('INSPECT_OK')
"#,
    );
    let (ok, text) = run(project, &["run", "inspect.m"]);
    assert!(ok && text.contains("INSPECT_OK"), "{text}");
    // testB and testC are Unit without FeatureA; both fail (verifyFail).
    let (_, text) = run(project, &["buildtool", "unit"]);
    assert!(text.contains("2 of 2 tests failed"), "{text}");
    // Tag and Selector both apply: testD only.
    let (_, text) = run(project, &["buildtool", "both"]);
    assert!(text.contains("1 of 1 tests failed"), "{text}");
    let (_, text) = run(project, &["buildtool", "folder"]);
    assert!(text.contains("1 of 1 tests failed"), "{text}");
}

#[test]
fn file_collections_hold_one_element_per_path() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path();
    write(&project.join("src").join("a.m"), "x = 1;\n");
    write(
        &project.join("collections.m"),
        r#"fc = matlab.buildtool.io.FileCollection.fromPaths(["a.m" "b.m"]);
assert(isequal(size(fc), [1 2]), 'one element per path');
assert(isa(fc, 'matlab.buildtool.io.File') && isa(fc, 'matlab.buildtool.io.FileCollection'), 'File elements');
g = matlab.buildtool.io.FileCollection.fromPaths("src/*.m");
assert(isa(g, 'matlab.buildtool.io.Glob') && isscalar(g), 'Glob element');
assert(isscalar(g.paths) && endsWith(g.paths, "a.m"), 'glob paths');
mixed = [g fc];
assert(isequal(size(mixed), [1 3]), 'concatenation');
assert(strcmp(class(mixed), 'matlab.buildtool.io.FileCollection'), 'heterogeneous class');
assert(isequal(paths(fc), ["a.m" "b.m"]), 'paths of a File array');
assert(isequal(fc.paths, ["a.m" "b.m"]), 'fc.paths of a File array');
assert(isequal(replace(fc, ".m", ".p").paths, ["a.p" "b.p"]), 'replace of a File array');
assert(numel(paths(mixed)) == 3, 'paths of a mixed array');
fc
disp('COLLECTIONS_OK')
"#,
    );
    let (ok, text) = run(project, &["run", "collections.m"]);
    assert!(ok && text.contains("COLLECTIONS_OK"), "{text}");
    // MATLAB's display of a nonscalar built-in class array.
    assert!(
        text.contains("  1×2 File array with no properties."),
        "{text}"
    );
    assert!(
        !text.contains("1x2 matlab.buildtool.io.File array"),
        "{text}"
    );
}

/// Inside a running task, `context.Plan` and `matlab.buildtool.Plan.load`
/// list group members inside their TaskGroup, as the Plan the BuildFile
/// returns does.
#[test]
fn task_context_plan_lists_groups_as_the_build_file_returns_them() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path();
    write(
        &project.join("buildfile.m"),
        r#"function plan = buildfile
plan = buildplan(localfunctions);
plan("g:x") = matlab.buildtool.Task(Actions=@showPlan);
plan("g:y") = matlab.buildtool.Task(Actions=@(~) disp("y ran"));
end
function showPlan(context)
p = context.Plan;
names = string({p.Tasks.Name});
assert(isequal(names, ["hello" "g"]), strjoin(names, ","));
g = p.Tasks(names == "g");
assert(isa(g, 'matlab.buildtool.TaskGroup'), class(g));
members = string({g.Tasks.Name});
assert(isequal(members, ["g:x" "g:y"]), strjoin(members, ","));
assert(strcmp(context.Task.Name, "g:x"), context.Task.Name);
loaded = matlab.buildtool.Plan.load(p.RootFolder);
assert(isa(loaded, 'matlab.buildtool.Plan'), class(loaded));
loadedNames = string({loaded.Tasks.Name});
assert(isequal(loadedNames, names), strjoin(loadedNames, ","));
lg = loaded.Tasks(loadedNames == "g");
assert(isa(lg, 'matlab.buildtool.TaskGroup'), class(lg));
assert(isequal(string({lg.Tasks.Name}), members), 'Plan.load groups');
disp('CONTEXT_PLAN_OK')
end
function helloTask(~)
end
"#,
    );
    write(&project.join("go.m"), "buildtool g:x\n");
    let (ok, text) = run(project, &["run", "go.m"]);
    assert!(ok && text.contains("CONTEXT_PLAN_OK"), "{text}");
}
