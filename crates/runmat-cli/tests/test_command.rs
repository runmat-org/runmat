use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("test-command")
}

fn run(arguments: &[&str], report_dir: &Path) -> Output {
    let workspace = tempfile::tempdir().expect("temporary test workspace");
    copy_tree(&fixture(), workspace.path());
    let cache = workspace.path().join(".runmat-package-cache");
    Command::new(env!("CARGO_BIN_EXE_runmat"))
        .current_dir(workspace.path())
        .env("RUNMAT_PACKAGE_CACHE_DIR", cache)
        .args([
            "--color",
            "never",
            "--no-jit",
            "--plot-mode",
            "headless",
            "test",
        ])
        .args(arguments)
        .arg("--report-dir")
        .arg(report_dir)
        .output()
        .expect("runmat test command")
}

fn copy_tree(source: &Path, destination: &Path) {
    std::fs::create_dir_all(destination).expect("create fixture directory");
    for entry in std::fs::read_dir(source).expect("read fixture directory") {
        let entry = entry.expect("fixture entry");
        let target = destination.join(entry.file_name());
        if entry.file_type().expect("fixture metadata").is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).expect("copy fixture file");
        }
    }
}

/// `buildtool -tasks` pads every name to one width before " - "; check that
/// the listing has `name - description` lines for each entry and that the
/// separators of all lines with a description share one column.
fn listed_task(listing: &str, name: &str, description: &str) -> bool {
    let column = listing
        .lines()
        .filter(|line| {
            line.chars()
                .next()
                .is_some_and(|first| first.is_ascii_alphabetic())
        })
        .filter_map(|line| line.find(" - "))
        .collect::<std::collections::BTreeSet<_>>();
    column.len() == 1
        && listing.lines().any(|line| {
            line.strip_prefix(name).is_some_and(|rest| {
                rest.trim_start() == format!("- {description}")
                    && line.find(" - ").is_some_and(|at| at >= name.len())
            })
        })
}

#[test]
fn buildtool_lists_and_runs_the_nearest_selected_buildfile() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path().join("project");
    let nested = project.join("nested");
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::write(
        workspace.path().join("buildfile.m"),
        "error('wrong BuildFile');",
    )
    .unwrap();
    let buildfile = project.join("buildfile.m");
    let buildfile_source = r#"
function plan = buildfile()
plan = buildplan(localfunctions);
% AUTHOR_PROJECT
plan.DefaultTasks = "make";
plan("make").Dependencies = "prepare";
plan("consume").Dependencies = ["prepare" "guard"];
plan("blocked").Dependencies = "fail";
plan("cascade").Dependencies = "blocked";
plan("argOne").Dependencies = "argPrerequisite";
plan("argTwo").Dependencies = "argPrerequisite";
end
function prepareTask(context)
assert(strcmp(context.Task.Name,'prepare'));
fid = fopen('marker.txt','a');
assert(fid >= 0);
fprintf(fid,'prepare ');
fclose(fid);
end
function makeTask(context)
% Produce the fixture marker.
% TASK_PROJECT
assert(strcmp(context.Task.Name,'make'));
assert(strcmp(fileread('marker.txt'),'prepare '));
fid = fopen('marker.txt','a');
assert(fid >= 0);
fprintf(fid,'make');
fclose(fid);
end
function failTask(context)
assert(strcmp(context.Task.Name,'fail'));
error('RunMat:BuildToolFixture:Failure','fixture task failure');
end
function guardTask(context)
error('this fixture task should only be reached when not skipped');
end
function blockedTask(context)
fid = fopen('blocked.txt','a');
assert(fid >= 0);
fprintf(fid,'%s ',context.Task.Name);
fclose(fid);
end
function cascadeTask(context)
blockedTask(context);
end
function consumeTask(context)
assert(strcmp(context.Task.Name,'consume'));
fid = fopen('consumed.txt','w');
assert(fid >= 0);
fprintf(fid,'consumer ran');
fclose(fid);
end
function argPrerequisiteTask(context)
assert(strcmp(context.Task.Name,'argPrerequisite'));
fid = fopen('arguments.txt','a');
assert(fid >= 0);
fprintf(fid,'prerequisite ');
fclose(fid);
end
function argOneTask(context,value)
assert(strcmp(context.Task.Name,'argOne') && isa(value,'uint16'));
fid = fopen('arguments.txt','a');
assert(fid >= 0);
fprintf(fid,'one:%d ',value);
fclose(fid);
end
function argTwoTask(context,value)
assert(strcmp(context.Task.Name,'argTwo') && isa(value,'char'));
fid = fopen('arguments.txt','a');
assert(fid >= 0);
fprintf(fid,'two:%s ',value);
fclose(fid);
end
"#;
    std::fs::write(&buildfile, buildfile_source).unwrap();
    let run = |arguments: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_runmat"))
            .current_dir(&nested)
            .env(
                "RUNMAT_PACKAGE_CACHE_DIR",
                workspace.path().join("package-cache"),
            )
            .args(["--color", "never", "--no-jit", "buildtool"])
            .args(arguments)
            .output()
            .unwrap()
    };
    let marker = project.join("marker.txt");
    let help = run(&["--help"]);
    assert!(help.status.success(), "{help:#?}");
    assert!(String::from_utf8_lossy(&help.stdout).contains("--build-file"));
    let list = run(&["--tasks"]);
    assert!(list.status.success(), "{list:#?}");
    let listing = String::from_utf8_lossy(&list.stdout);
    assert!(
        listed_task(&listing, "make", "Produce the fixture marker."),
        "{listing}"
    );
    assert!(!marker.exists(), "listing must not execute actions");

    let defaults = run(&[]);
    assert!(defaults.status.success(), "{defaults:#?}");
    assert_eq!(std::fs::read_to_string(&marker).unwrap(), "prepare make");
    assert!(!nested.join("marker.txt").exists());

    std::fs::remove_file(&marker).unwrap();
    let named = run(&["--build-file", "..", "make", "prepare", "make"]);
    assert!(named.status.success(), "{named:#?}");
    assert_eq!(std::fs::read_to_string(&marker).unwrap(), "prepare make");
    std::fs::remove_file(&marker).unwrap();
    let failed = run(&["--build-file", "../buildfile.m", "fail", "make"]);
    assert_eq!(failed.status.code(), Some(1), "{failed:#?}");
    assert!(
        String::from_utf8_lossy(&failed.stderr).contains("fixture task failure"),
        "{failed:#?}"
    );
    assert!(!marker.exists(), "a task after the failure must not run");
    let unknown = run(&["make", "absent"]);
    assert_eq!(unknown.status.code(), Some(1), "{unknown:#?}");
    assert!(
        String::from_utf8_lossy(&unknown.stderr).contains("absent"),
        "{unknown:#?}"
    );
    assert!(
        !marker.exists(),
        "all task names must be validated before execution"
    );

    let blocked = project.join("blocked.txt");
    let continue_listing = run(&["--tasks", "--continue-on-failure"]);
    assert!(!continue_listing.status.success(), "{continue_listing:#?}");
    let continued = run(&["cascade", "make", "--continue-on-failure"]);
    assert_eq!(continued.status.code(), Some(1), "{continued:#?}");
    assert!(String::from_utf8_lossy(&continued.stderr).contains("fixture task failure"));
    assert!(
        !blocked.exists(),
        "failed dependencies must block both descendants"
    );
    assert_eq!(std::fs::read_to_string(&marker).unwrap(), "prepare make");
    std::fs::remove_file(&marker).unwrap();

    let consumed = project.join("consumed.txt");
    let unknown_skip = run(&["--skip", "absent", "consume"]);
    assert_eq!(unknown_skip.status.code(), Some(1), "{unknown_skip:#?}");
    assert!(
        String::from_utf8_lossy(&unknown_skip.stderr).contains("cannot skip unknown task"),
        "{unknown_skip:#?}"
    );
    assert!(
        !marker.exists() && !consumed.exists(),
        "check skip names before running actions"
    );
    let list_with_skip = run(&["--tasks", "--skip", "guard"]);
    assert!(!list_with_skip.status.success(), "{list_with_skip:#?}");

    let skipped = run(&[
        "--skip", "prepare", "consume", "--skip", "guard", "--skip", "prepare",
    ]);
    assert!(skipped.status.success(), "{skipped:#?}");
    assert!(
        !marker.exists(),
        "the skipped prerequisite must not perform its action"
    );
    assert_eq!(std::fs::read_to_string(&consumed).unwrap(), "consumer ran");

    let skipped_default = run(&["--skip", "make"]);
    assert!(skipped_default.status.success(), "{skipped_default:#?}");
    assert_eq!(std::fs::read_to_string(&marker).unwrap(), "prepare ");
    std::fs::remove_file(&marker).unwrap();

    let language_path = nested.join("invoke_buildtool.m");
    let run_language = |source: &str| {
        std::fs::write(&language_path, source).unwrap();
        Command::new(env!("CARGO_BIN_EXE_runmat"))
            .current_dir(&nested)
            .env(
                "RUNMAT_PACKAGE_CACHE_DIR",
                workspace.path().join("package-cache"),
            )
            .args(["--color", "never", "--no-jit", "--offline", "run"])
            .arg(&language_path)
            .output()
            .unwrap()
    };
    std::fs::remove_file(&consumed).unwrap();
    let named_language = run_language(
        "ans = 17;\nbuildtool consume -buildFile '..' -skip prepare -skip guard\nassert(ans == 17);",
    );
    assert!(named_language.status.success(), "{named_language:#?}");
    assert!(!marker.exists());
    assert_eq!(std::fs::read_to_string(&consumed).unwrap(), "consumer ran");
    std::fs::remove_file(&consumed).unwrap();
    let language_listing = run_language("buildtool -tasks -buildFile '..'\n");
    assert!(language_listing.status.success(), "{language_listing:#?}");
    // Names are padded to one column, as MATLAB lists them.
    assert!(String::from_utf8_lossy(&language_listing.stdout)
        .lines()
        .any(|line| line.starts_with("make ") && line.ends_with(" - Produce the fixture marker.")));
    assert!(!marker.exists() && !consumed.exists());
    let language_default = run_language("buildtool -buildFile '..'\n");
    assert!(language_default.status.success(), "{language_default:#?}");
    assert_eq!(std::fs::read_to_string(&marker).unwrap(), "prepare make");
    std::fs::remove_file(&marker).unwrap();
    // Bare `buildtool` runs the default tasks with no words; it requests no
    // output, so `ans` keeps its value whether or not the statement is
    // suppressed.
    for bare in [
        "cd('..');\nans = 17;\nbuildtool;\nassert(ans == 17);\n",
        "cd('..');\nbuildtool\n",
    ] {
        let bare_default = run_language(bare);
        assert!(bare_default.status.success(), "{bare_default:#?}");
        assert_eq!(std::fs::read_to_string(&marker).unwrap(), "prepare make");
        std::fs::remove_file(&marker).unwrap();
    }
    // The function form with literal text arguments is the same command.
    let function_form = run_language(
        "buildtool(\"consume\",'-buildFile','..',\"-skip\",\"prepare\",'-skip','guard');\n",
    );
    assert!(function_form.status.success(), "{function_form:#?}");
    assert!(!marker.exists());
    assert_eq!(std::fs::read_to_string(&consumed).unwrap(), "consumer ran");
    std::fs::remove_file(&consumed).unwrap();
    // Function-form arguments may be variables.
    let variable_form = run_language(
        "task = \"consume\"; skip = 'prepare';\nbuildtool(task,'-buildFile','..',\"-skip\",skip,'-skip','guard');\n",
    );
    assert!(variable_form.status.success(), "{variable_form:#?}");
    assert!(!marker.exists());
    assert_eq!(std::fs::read_to_string(&consumed).unwrap(), "consumer ran");
    std::fs::remove_file(&consumed).unwrap();
    // Task arguments in command syntax reach the named task only.
    let arguments_path = project.join("arguments.txt");
    let _ = std::fs::remove_file(&arguments_path);
    let task_arguments = run_language("buildtool argTwo('abc') -buildFile '..'\n");
    assert!(task_arguments.status.success(), "{task_arguments:#?}");
    assert_eq!(
        std::fs::read_to_string(&arguments_path).unwrap(),
        "prerequisite two:abc "
    );
    std::fs::remove_file(&arguments_path).unwrap();
    // Build output: per-task lines at the default verbosity, then a summary.
    let output = run_language("buildtool -buildFile '..'\n");
    assert!(output.status.success(), "{output:#?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in [
        "** Starting prepare",
        "** Finished prepare",
        "** Starting make",
        "** Finished make",
        "Build Successful:",
        "    2 Tasks: 0 Failed, 0 Skipped",
        "sec total build time",
    ] {
        assert!(stdout.contains(line), "missing {line:?} in {stdout}");
    }
    std::fs::remove_file(&marker).unwrap();
    let terse = run_language("buildtool make -buildFile '..' -verbosity Terse\n");
    assert!(terse.status.success(), "{terse:#?}");
    let stdout = String::from_utf8_lossy(&terse.stdout);
    assert!(stdout.contains("Build Successful:") && !stdout.contains("** Starting"));
    std::fs::remove_file(&marker).unwrap();
    let silent = run_language("buildtool make -buildFile '..' -verbosity none\n");
    assert!(silent.status.success(), "{silent:#?}");
    assert!(!String::from_utf8_lossy(&silent.stdout).contains("Build"));
    std::fs::remove_file(&marker).unwrap();
    // -parallel runs the tasks on pool workers; -ui warns that there is no
    // Test Browser.
    let flagged = run_language("buildtool make -buildFile '..' -parallel -ui\n");
    assert!(flagged.status.success(), "{flagged:#?}");
    let all = format!(
        "{}{}",
        String::from_utf8_lossy(&flagged.stdout),
        String::from_utf8_lossy(&flagged.stderr)
    );
    assert!(
        all.contains("Test Browser") && all.contains("== Scheduled make (Worker "),
        "{all}"
    );
    assert_eq!(std::fs::read_to_string(&marker).unwrap(), "prepare make");
    std::fs::remove_file(&marker).unwrap();
    // -init writes a starter buildfile.m once.
    let fresh = workspace.path().join("fresh");
    std::fs::create_dir_all(&fresh).unwrap();
    let fresh_dir = fresh.display().to_string().replace('\'', "''");
    let init = run_language(&format!("cd('{fresh_dir}');\nbuildtool -init\n"));
    assert!(init.status.success(), "{init:#?}");
    let starter = std::fs::read_to_string(fresh.join("buildfile.m")).unwrap();
    assert!(
        starter.contains("plan(\"check\") = CodeIssuesTask;"),
        "{starter}"
    );
    let again = run_language(&format!("cd('{fresh_dir}');\nbuildtool -init\n"));
    assert!(!again.status.success(), "{again:#?}");
    // `matlab.buildtool.Task` without parentheses constructs a default Task.
    let bare_class = run_language(
        "t = matlab.buildtool.Task;\nassert(isa(t,'matlab.buildtool.Task'));\nassert(t.Name == \"\");\n",
    );
    assert!(bare_class.status.success(), "{bare_class:#?}");
    // Task names: letters, digits, `_`, `-` and `.`; no leading dash.
    let task_names = run_language(
        "plan = buildplan;\nplan(\"b-1.x_y\") = matlab.buildtool.Task;\ncaught = '';\ntry\n    plan(\"-bad\") = matlab.buildtool.Task;\ncatch e\n    caught = e.identifier;\nend\nassert(strcmp(caught,'RunMat:buildplan:InvalidTaskName'));\nassert(numel(plan.Tasks) == 1);\n",
    );
    assert!(task_names.status.success(), "{task_names:#?}");
    let listing_all = run_language("buildtool -tasks all -buildFile '..'\n");
    assert!(listing_all.status.success(), "{listing_all:#?}");
    assert!(String::from_utf8_lossy(&listing_all.stdout)
        .lines()
        .any(|line| line.starts_with("make ") && line.ends_with(" - Produce the fixture marker.")));
    let language_failure = run_language("buildtool fail -buildFile '..'\n");
    assert!(!language_failure.status.success(), "{language_failure:#?}");
    assert!(String::from_utf8_lossy(&language_failure.stderr).contains("fixture task failure"));
    let language_continue = run_language(
        r#"
caught = false;
try
    buildtool cascade guard -skip guard make -buildFile '..' -continueOnFailure
catch e
    caught = strcmp(e.identifier,'RunMat:BuildToolFixture:Failure');
end
assert(caught);
"#,
    );
    assert!(language_continue.status.success(), "{language_continue:#?}");
    assert!(!blocked.exists());
    assert_eq!(std::fs::read_to_string(&marker).unwrap(), "prepare make");
    std::fs::remove_file(&marker).unwrap();
    let local_shadow = run_language(
        "buildtool 'local function'\nfunction buildtool(value)\nassert(strcmp(value, 'local function'));\nend\n",
    );
    assert!(local_shadow.status.success(), "{local_shadow:#?}");
    let shadow_path = nested.join("buildtool.m");
    std::fs::write(
        &shadow_path,
        "function buildtool(value)\nassert(strcmp(value, 'path function'));\nfprintf('path precedence');\nend\n",
    )
    .unwrap();
    let path_shadow = run_language("buildtool 'path function'\n");
    assert!(path_shadow.status.success(), "{path_shadow:#?}");
    assert!(String::from_utf8_lossy(&path_shadow.stdout).contains("path precedence"));
    std::fs::remove_file(&shadow_path).unwrap();
    let workspace_shadow = run_language("buildtool = 42;\nbuildtool consume\n");
    assert!(!workspace_shadow.status.success(), "{workspace_shadow:#?}");
    assert!(String::from_utf8_lossy(&workspace_shadow.stderr)
        .contains("command syntax cannot invoke the workspace variable 'buildtool'"));
    assert!(!marker.exists() && !consumed.exists());

    let missing_current = run_language("plan = matlab.buildtool.Plan.load;\n");
    assert!(!missing_current.status.success(), "{missing_current:#?}");
    let missing_diagnostic = String::from_utf8_lossy(&missing_current.stderr);
    assert!(
        missing_diagnostic.contains("cannot open") && missing_diagnostic.contains("buildfile.m"),
        "{missing_current:#?}"
    );
    let current_buildfile = nested.join("buildfile.m");
    std::fs::write(&current_buildfile, buildfile_source).unwrap();
    let current = run_language(
        "plan = matlab.buildtool.Plan.load;\nassert(isa(plan,'matlab.buildtool.Plan'));\nassert(strcmp(plan.DefaultTasks,'make'));",
    );
    std::fs::remove_file(&current_buildfile).unwrap();
    assert!(current.status.success(), "{current:#?}");
    assert!(!marker.exists() && !consumed.exists());

    let methods = run_language(
        r#"
original = matlab.buildtool.Plan.load('../buildfile.m');
fromFolder = matlab.buildtool.Plan.load("..");
assert(strcmp(original.RootFolder,fromFolder.RootFolder));
edited = original;
edited("consume").Dependencies = "prepare";
edited.DefaultTasks = "consume";
assert(strcmp(original.DefaultTasks,'make'));
groupRejected = false;
try
    ignored = run(edited, ["argTwo","argOne"], {{'only one group'}});
catch e
    groupRejected = strcmp(e.identifier,'RunMat:buildplan:InvalidRunInput');
end
assert(groupRejected && ~isfile('../arguments.txt'));
positional = run(edited, 'argOne', {uint16(101)});
assert(~positional.Failed && numel(positional.TaskResults)==2);
grouped = run(edited, ["argTwo","argOne"], {{'second'},{uint16(202)}});
assert(~grouped.Failed && numel(grouped.TaskResults)==3);
dottedArgs = edited.run("argTwo", {'dotted'}, Skip={'argPrerequisite'});
assert(~dottedArgs.Failed && numel(dottedArgs.TaskResults)==2);
assert(strcmp(dottedArgs.TaskResults(1).Name,'argPrerequisite') && dottedArgs.TaskResults(1).Skipped);
assert(strcmp(fileread('../arguments.txt'),'prerequisite one:101 prerequisite two:second one:202 two:dotted '));
positionalNameRejected = false;
try
    ignored = run(edited, "Skip", {'prepare'});
catch e
    positionalNameRejected = strcmp(e.identifier,'RunMat:BuildTool:SelectedBuildFile');
end
assert(positionalNameRejected && ~isfile('../marker.txt') && ~isfile('../consumed.txt'));
fid = fopen('../buildfile.m','w');
assert(fid >= 0);
fprintf(fid,'error(''loaded plan reopened its BuildFile'');');
fclose(fid);
result = edited.run();
assert(isa(result,'matlab.buildtool.BuildResult') && ~result.Failed);
assert(isa(result.Duration,'duration'));
assert(isa(result.TaskResults,'matlab.buildtool.TaskResult'));
assert(numel(result.TaskResults)==2);
assert(strcmp(result.TaskResults(1).Name,'prepare'));
assert(strcmp(result.TaskResults(2).Name,'consume'));
failed = run(edited, {'fail'});
assert(isa(failed,'matlab.buildtool.BuildResult') && failed.Failed);
assert(numel(failed.TaskResults)==1);
assert(strcmp(failed.TaskResults(1).Name,'fail'));
assert(failed.TaskResults(1).Failed && ~failed.TaskResults(1).Skipped);
skipped = edited.run(Skip="prepare");
assert(~skipped.Failed && numel(skipped.TaskResults)==2);
assert(strcmp(skipped.TaskResults(1).Name,'prepare'));
assert(skipped.TaskResults(1).Skipped && ~skipped.TaskResults(2).Skipped);
assert(isa(skipped.TaskResults(1).SkipReason,'matlab.buildtool.diagnostics.TaskSkipReason'));
freeSkipped = run(edited,Skip={'prepare'});
assert(~freeSkipped.Failed && freeSkipped.TaskResults(1).Skipped);
assert(isequal(freeSkipped.TaskResults(1).SkipReason,skipped.TaskResults(1).SkipReason));
assert(strcmp(fileread('../marker.txt'),'prepare '));
edited("guard").Dependencies = "fail";
edited("consume").Dependencies = "guard";
continued = run(edited, ["consume","prepare"], ContinueOnFailure=true);
assert(continued.Failed && numel(continued.TaskResults)==4);
assert(strcmp(continued.TaskResults(1).Name,'fail') && continued.TaskResults(1).Failed);
assert(strcmp(continued.TaskResults(2).Name,'guard') && continued.TaskResults(2).Skipped);
assert(strcmp(continued.TaskResults(3).Name,'consume') && continued.TaskResults(3).Skipped);
assert(isequal(continued.TaskResults(2).SkipReason,continued.TaskResults(3).SkipReason));
assert(~isequal(continued.TaskResults(2).SkipReason,skipped.TaskResults(1).SkipReason));
assert(strcmp(continued.TaskResults(4).Name,'prepare') && ~continued.TaskResults(4).Skipped);
assert(strcmp(fileread('../marker.txt'),'prepare prepare '));
overridden = run(edited, "consume", Skip={'fail','guard'}, ContinueOnFailure=uint8(1));
assert(~overridden.Failed && numel(overridden.TaskResults)==3);
assert(isequal(overridden.TaskResults(1).SkipReason,skipped.TaskResults(1).SkipReason));
assert(isequal(overridden.TaskResults(2).SkipReason,skipped.TaskResults(1).SkipReason));
assert(~overridden.TaskResults(3).Skipped);
halted = run(edited, ["consume","prepare"], ContinueOnFailure=0);
assert(halted.Failed && isequal(size(halted.TaskResults),[1,4]));
assert(strcmp(halted.TaskResults(1).Name,'fail') && halted.TaskResults(1).Failed);
assert(strcmp(halted.TaskResults(2).Name,'guard') && halted.TaskResults(2).Skipped);
assert(strcmp(halted.TaskResults(3).Name,'consume') && halted.TaskResults(3).Skipped);
last = halted.TaskResults(4);
assert(strcmp(last.Name,'prepare') && last.Skipped && ~last.Failed && ~last.UpToDate);
assert(isa(last.Duration,'duration') && seconds(last.Duration)==0);
assert(isequal(last.SkipReason,continued.TaskResults(2).SkipReason));
assert(strcmp(fileread('../marker.txt'),'prepare prepare '));
"#,
    );
    std::fs::write(&buildfile, buildfile_source).unwrap();
    assert!(methods.status.success(), "{methods:#?}");
    assert!(String::from_utf8_lossy(&methods.stdout).contains("** Starting consume"));
    assert!(String::from_utf8_lossy(&methods.stderr).contains("fixture task failure"));
    assert_eq!(
        std::fs::read_to_string(&marker).unwrap(),
        "prepare prepare "
    );
    assert_eq!(std::fs::read_to_string(&consumed).unwrap(), "consumer ran");
    std::fs::remove_file(&marker).unwrap();
    std::fs::remove_file(&consumed).unwrap();

    let standalone_path = nested.join("standalone_plan.m");
    std::fs::write(
        &standalone_path,
        r#"
p = buildplan();
q = buildplan;
assert(isa(p.Project, 'matlab.project.Project') && isempty(p.Project));
assert(isa(q.Project, 'matlab.project.Project') && isempty(q.Project));
assert(strcmp(p.RootFolder, q.RootFolder));
loadStateUnavailable = false;
try
    loaded = isLoaded(p.Project);
catch
    loadStateUnavailable = true;
end
assert(loadStateUnavailable);
"#,
    )
    .unwrap();
    let standalone = || {
        Command::new(env!("CARGO_BIN_EXE_runmat"))
            .current_dir(&nested)
            .env(
                "RUNMAT_PACKAGE_CACHE_DIR",
                workspace.path().join("package-cache"),
            )
            .args(["--color", "never", "--offline", "run"])
            .arg(&standalone_path)
            .output()
            .unwrap()
    };
    let absent = standalone();
    assert!(absent.status.success(), "{absent:#?}");

    let project_marker = project.join("example.prj");
    let definition = project.join("resources").join("project");
    std::fs::create_dir_all(&definition).unwrap();
    let marker_text = r#"<MATLABProject xmlns="http://www.mathworks.com/MATLABProjectFile"/>"#;
    std::fs::write(&project_marker, marker_text).unwrap();
    std::fs::write(
        definition.join("Project.xml"),
        r#"<Info MetadataType="fixedPathV2"/>"#,
    )
    .unwrap();
    let name_store = definition.join("root");
    std::fs::create_dir(&name_store).unwrap();
    std::fs::write(
        name_store.join("capturep.xml"),
        r#"<Info location="ProjectData" type="Info"/>"#,
    )
    .unwrap();
    std::fs::write(
        name_store.join("decoyp.xml"),
        r#"<Info location="Other" type="Info"/>"#,
    )
    .unwrap();
    std::fs::write(name_store.join("decoyd.xml"), r#"<Info Name="wrong"/>"#).unwrap();
    let name_definition = name_store.join("captured.xml");
    let name_bytes = r#"<Info Name="A&amp;B &quot;µ&quot;"/>"#;
    std::fs::write(&name_definition, name_bytes).unwrap();
    std::fs::write(
        name_store.join("startupsp.xml"),
        r#"<Info location="Root" type="EntryPoints"/>"#,
    )
    .unwrap();
    let startup_store = definition.join("startups");
    std::fs::create_dir(&startup_store).unwrap();
    std::fs::write(
        startup_store.join("examplep.xml"),
        r#"<Info location="startup" type="EntryPoint"/>"#,
    )
    .unwrap();
    std::fs::write(
        startup_store.join("exampled.xml"),
        r#"<Info File="project_startup.m" Type="StartUp"><Extension Name="StartUpPrev" Value="HEAD"/></Info>"#,
    )
    .unwrap();
    std::fs::write(
        project.join("project_startup.m"),
        "error('closed BuildTool inspection must not execute project startup');",
    )
    .unwrap();
    let project_marker = std::fs::canonicalize(&project_marker).unwrap();
    let closed_language = run_language("buildtool -tasks -buildFile '..'\n");
    assert!(!closed_language.status.success(), "{closed_language:#?}");
    assert!(String::from_utf8_lossy(&closed_language.stderr)
        .contains("requires an admitted open MATLAB Project or verified absence"));
    let closed_plan = run_language("plan = matlab.buildtool.Plan.load('..');\n");
    assert!(!closed_plan.status.success(), "{closed_plan:#?}");
    let closed_plan_diagnostic = String::from_utf8_lossy(&closed_plan.stderr);
    assert!(closed_plan_diagnostic
        .contains("requires an admitted open MATLAB Project or verified absence"));
    assert!(!closed_plan_diagnostic.contains("must not execute project startup"));
    let project_unavailable = || {
        let output = standalone();
        assert_eq!(output.status.code(), Some(1), "{output:#?}");
        assert!(
            String::from_utf8_lossy(&output.stderr)
                .contains("the selected Plan has no available MATLAB Project value"),
            "{output:#?}"
        );
    };
    project_unavailable();
    std::fs::write(&project_marker, "<not-a-MATLAB-project/>").unwrap();
    project_unavailable();
    std::fs::write(&project_marker, marker_text).unwrap();
    let project_arg = project_marker.to_str().unwrap();
    let inspected_source = buildfile_source
        .replace(
            "% AUTHOR_PROJECT",
            r#"inspection = plan.Project;
assert(isa(inspection, 'matlab.project.Project') && isvalid(inspection));
assert(inspection.ReadOnly && strcmp(inspection.RootFolder, fileparts(plan.RootFolder)));
assert(isstring(inspection.Name) && isscalar(inspection.Name));
assert(strcmp(inspection.Name, 'A&B "µ"'));
loaded = isLoaded(inspection);
assert(islogical(loaded) && isscalar(loaded) && ~loaded);
clear inspection;
assert(isvalid(plan.Project) && ~isLoaded(plan.Project));"#,
        )
        .replace(
            "% TASK_PROJECT",
            r#"plan = context.Plan;
inspection = plan.Project;
assert(isa(inspection, 'matlab.project.Project') && isvalid(inspection));
loaded = isLoaded(inspection);
assert(islogical(loaded) && isscalar(loaded) && ~loaded);
assert(strcmp(inspection.Name, 'A&B "µ"'));
assert(inspection.ReadOnly && strcmp(inspection.RootFolder, fileparts(plan.RootFolder)));"#,
        );
    // The BuildFile's own folder and the captured project root differ.
    std::fs::write(nested.join("buildfile.m"), inspected_source).unwrap();
    let no_inspection = run(&["--tasks"]);
    assert_eq!(no_inspection.status.code(), Some(1), "{no_inspection:#?}");
    assert!(
        String::from_utf8_lossy(&no_inspection.stderr)
            .contains("the selected Plan has no available MATLAB Project value"),
        "{no_inspection:#?}"
    );
    std::fs::write(&name_definition, r#"<Info Name="bad & entity"/>"#).unwrap();
    let invalid_name = run(&["--tasks", "--matlab-project-file", project_arg]);
    assert_eq!(invalid_name.status.code(), Some(1), "{invalid_name:#?}");
    assert!(
        String::from_utf8_lossy(&invalid_name.stderr)
            .contains("the selected Project has no verified name record"),
        "{invalid_name:#?}"
    );
    std::fs::write(&name_definition, name_bytes).unwrap();
    let inspected = run(&["--tasks", "--matlab-project-file", project_arg]);
    assert!(inspected.status.success(), "{inspected:#?}");
    assert_eq!(inspected.stdout, list.stdout);
    assert!(!marker.exists());

    let unrelated = workspace.path().join("example.prj");
    std::fs::write(&unrelated, marker_text).unwrap();
    let unrelated = std::fs::canonicalize(&unrelated).unwrap();
    let denied = run(&["--matlab-project-file", unrelated.to_str().unwrap()]);
    assert_eq!(denied.status.code(), Some(1), "{denied:#?}");
    assert!(String::from_utf8_lossy(&denied.stderr).contains("captured with the BuildFile"));
    assert!(
        !marker.exists(),
        "a mismatched project must not run actions"
    );

    // A subsequent process receives a fresh capture of the same descriptor.
    let ran = run(&["--matlab-project-file", project_arg]);
    assert!(ran.status.success(), "{ran:#?}");
    assert_eq!(
        std::fs::read_to_string(nested.join("marker.txt")).unwrap(),
        "prepare make"
    );
    assert!(!marker.exists());
}

#[test]
fn list_uses_static_discovery_without_starting_workers() {
    let temporary = tempfile::tempdir().unwrap();
    let output = run(&["--list", "--name", "testPasses"], temporary.path());
    assert!(output.status.success(), "{output:#?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("testPasses"), "{stdout}");
    assert!(!stdout.contains("testFails"), "{stdout}");
}

#[test]
fn process_worker_returns_stable_success_and_failure_exits() {
    let passing_reports = tempfile::tempdir().unwrap();
    let passing = run(
        &[
            "--name",
            "testPasses",
            "--report",
            "json",
            "--report",
            "json",
            "--report",
            "junit",
        ],
        passing_reports.path(),
    );
    assert!(passing.status.success(), "{passing:#?}");
    let json_path = passing_reports.path().join("test-results.json");
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(json_path).unwrap()).unwrap();
    assert_eq!(
        json["result"]["tests"][0]["report_identity"]["display_name"],
        "arithmeticTest/testPasses"
    );
    let junit_path = passing_reports.path().join("test-results.xml");
    let junit = std::fs::read_to_string(junit_path).unwrap();
    assert!(junit.contains("classname=\"arithmeticTest\""), "{junit}");
    assert!(junit.contains("name=\"testPasses\""), "{junit}");

    let failing_reports = tempfile::tempdir().unwrap();
    let failing = run(&["--name", "testFails"], failing_reports.path());
    assert_eq!(failing.status.code(), Some(1), "{failing:#?}");
    assert!(
        String::from_utf8_lossy(&failing.stdout).contains("Failed"),
        "{failing:#?}"
    );
    // A deliberately failing method must not re-run setup or skip teardown.
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("Lifecycle.m"),
        r#"classdef Lifecycle < matlab.unittest.TestCase
methods (TestClassSetup)
function beginClass(~)
    fid=fopen('trace.txt','a'); fprintf(fid,'S'); fclose(fid);
end
end
methods (Test)
function first(tc)
    fid=fopen('trace.txt','a'); fprintf(fid,'A'); fclose(fid);
    tc.verifyEqual(17,42);
end
function second(~)
    fid=fopen('trace.txt','a'); fprintf(fid,'B'); fclose(fid);
end
end
methods (TestClassTeardown)
function endClass(~)
    fid=fopen('trace.txt','a'); fprintf(fid,'T'); fclose(fid);
end
end
end"#,
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_runmat"))
        .current_dir(dir.path())
        .args([
            "--no-jit",
            "test",
            "Lifecycle.m",
            "--report",
            "junit",
            "--report-dir",
            ".",
        ])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{output:#?}");
    assert_eq!(
        std::fs::read_to_string(dir.path().join("trace.txt")).unwrap(),
        "SABT"
    );
    let xml = std::fs::read_to_string(dir.path().join("test-results.xml")).unwrap();
    assert!(
        xml.contains("tests=\"2\"") && xml.contains("failures=\"1\""),
        "{xml}"
    );
}

#[test]
fn explicit_native_session_and_none_modes_execute_without_claiming_process_isolation() {
    for isolation in ["session", "none"] {
        let reports = tempfile::tempdir().unwrap();
        let output = run(
            &[
                "--name",
                "testPasses",
                "--isolation",
                isolation,
                "--report",
                "json",
            ],
            reports.path(),
        );
        assert!(output.status.success(), "{isolation}: {output:#?}");
        assert!(
            reports.path().join("test-results.json").is_file(),
            "{isolation}: {output:#?}"
        );
    }
}

#[test]
fn process_workers_merge_backend_coverage_and_emit_all_formats() {
    let reports = tempfile::tempdir().unwrap();
    let output = run(
        &[
            "--name",
            "testPasses",
            "--coverage-format",
            "json",
            "--coverage-format",
            "lcov",
            "--coverage-format",
            "cobertura",
            "--coverage-format",
            "html",
        ],
        reports.path(),
    );
    assert!(output.status.success(), "{output:#?}");
    for name in [
        "coverage.json",
        "coverage.lcov",
        "coverage.xml",
        "coverage.html",
    ] {
        assert!(reports.path().join(name).is_file(), "{name}: {output:#?}");
    }
    let path = reports.path().join("coverage.json");
    let coverage: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert!(
        coverage["sites"]
            .as_array()
            .is_some_and(|sites| !sites.is_empty()),
        "{coverage:#?}"
    );
}

#[test]
fn empty_selection_is_a_configuration_exit() {
    let temporary = tempfile::tempdir().unwrap();
    let output = run(&["--name", "does-not-exist"], temporary.path());
    assert_eq!(output.status.code(), Some(2), "{output:#?}");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("no tests matched"),
        "{output:#?}"
    );
}

#[test]
fn timeout_is_a_test_failure_and_does_not_strand_the_worker() {
    let temporary = tempfile::tempdir().unwrap();
    let output = run(
        &["--name", "testHangs", "--timeout-ms", "25"],
        temporary.path(),
    );
    assert_eq!(output.status.code(), Some(1), "{output:#?}");
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("TimedOut"),
        "{output:#?}"
    );
}

#[test]
fn hard_timeout_recovers_capacity_for_the_next_fixture_group_test() {
    let temporary = tempfile::tempdir().unwrap();
    let output = run(
        // The timeout covers lazy source preparation and test-body execution after each worker
        // starts. Leave enough headroom for a loaded CI host to prepare the trivial passing case;
        // the other case loops forever, so this still exercises forced process recovery.
        &["--name", "testRecovery", "--timeout-ms", "5000"],
        temporary.path(),
    );
    assert_eq!(output.status.code(), Some(1), "{output:#?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("TimedOut"), "{output:#?}");
    assert!(stdout.contains("Passed"), "{output:#?}");
    assert!(stdout.contains("2 tests"), "{output:#?}");
}

#[test]
fn buildtool_skips_tasks_whose_inputs_and_outputs_are_unchanged() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path().join("project");
    std::fs::create_dir_all(project.join("source").join("deep")).unwrap();
    std::fs::write(project.join("source").join("a.txt"), "alpha\n").unwrap();
    std::fs::write(project.join("source").join("deep").join("b.txt"), "beta\n").unwrap();
    std::fs::write(
        project.join("buildfile.m"),
        r#"
function plan = buildfile
plan = buildplan(localfunctions);
plan("bundle").Inputs = "source/**/*.txt";
plan("bundle").Outputs = "out/bundle.txt";
plan("always").Inputs = "source/a.txt";
plan("always").DisableIncremental = true;
plan("listing").Inputs = files(plan, "source/*.txt");
plan.DefaultTasks = ["bundle" "always" "listing"];
end
function bundleTask(context)
inputs = context.Task.Inputs.paths;
assert(isstring(inputs) && numel(inputs) == 2, 'bundle sees both inputs');
assert(endsWith(inputs(1), "a.txt") && endsWith(inputs(2), "b.txt"));
out = context.Task.Outputs.paths;
[folder, ~] = fileparts(out(1));
if ~isfolder(folder)
    mkdir(folder);
end
fid = fopen(out(1), 'w');
for k = 1:numel(inputs)
    fprintf(fid, '%s', fileread(inputs(k)));
end
fclose(fid);
note(context, 'bundle');
end
function alwaysTask(context)
assert(context.Task.DisableIncremental);
note(context, 'always');
end
function listingTask(context)
assert(numel(context.Task.Inputs.paths) == 1, 'listing has one top-level input');
note(context, 'listing');
end
function note(context, name)
fid = fopen(fullfile(context.Plan.RootFolder, 'runs.log'), 'a');
fprintf(fid, '%s ', name);
fclose(fid);
end
"#,
    )
    .unwrap();
    let run = |arguments: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_runmat"))
            .current_dir(&project)
            .env(
                "RUNMAT_PACKAGE_CACHE_DIR",
                workspace.path().join("package-cache"),
            )
            .args(["--color", "never", "--no-jit"])
            .args(arguments)
            .output()
            .unwrap()
    };
    let runs = || std::fs::read_to_string(project.join("runs.log")).unwrap_or_default();
    let first = run(&["buildtool"]);
    assert!(first.status.success(), "{first:#?}");
    assert_eq!(runs(), "bundle always listing ");
    assert_eq!(
        std::fs::read_to_string(project.join("out").join("bundle.txt")).unwrap(),
        "alpha\nbeta\n"
    );
    assert!(project.join(".buildtool").join("bundle.trace").is_file());

    // MATLAB's command form; the CLI subcommand has no verbosity option.
    std::fs::write(
        project.join("detailed.m"),
        "buildtool -verbosity Detailed\n",
    )
    .unwrap();
    let second = run(&["run", "detailed.m"]);
    assert!(second.status.success(), "{second:#?}");
    let stdout = String::from_utf8_lossy(&second.stdout);
    assert!(
        stdout.contains("** Skipped bundle (up-to-date)"),
        "{stdout}"
    );
    assert!(
        stdout.contains("** Skipped listing (up-to-date)"),
        "{stdout}"
    );
    assert!(stdout.contains("** Finished always"), "{stdout}");
    assert!(stdout.contains("3 Tasks: 0 Failed, 2 Skipped"), "{stdout}");
    assert_eq!(runs(), "bundle always listing always ");

    // A changed input reruns the tasks that read it.
    std::fs::write(project.join("source").join("deep").join("b.txt"), "gamma\n").unwrap();
    let third = run(&["buildtool"]);
    assert!(third.status.success(), "{third:#?}");
    assert_eq!(runs(), "bundle always listing always bundle always ");
    assert_eq!(
        std::fs::read_to_string(project.join("out").join("bundle.txt")).unwrap(),
        "alpha\ngamma\n"
    );

    // A missing output reruns its task.
    std::fs::remove_file(project.join("out").join("bundle.txt")).unwrap();
    std::fs::write(
        project.join("check.m"),
        r#"
plan = matlab.buildtool.Plan.load;
result = run(plan);
tasks = result.TaskResults;
assert(~tasks(1).UpToDate && ~tasks(1).Skipped, 'bundle reran for its missing output');
assert(tasks(3).UpToDate && tasks(3).Skipped, 'listing is up to date');
again = run(plan, "bundle");
assert(again.TaskResults(1).UpToDate);
t = matlab.buildtool.Task(Inputs="source/a.txt", Outputs=["x.txt" "y.txt"], DisableIncremental=true);
assert(isequal(t.Inputs.paths, "source/a.txt"));
assert(isequal(t.Outputs.paths, ["x.txt" "y.txt"]));
assert(t.DisableIncremental);
fc = files(plan, ["source/*.txt" "source/deep"]);
p = paths(fc);
assert(numel(p) == 2 && endsWith(p(2), "deep"));
f = matlab.buildtool.io.FileCollection.fromPaths(["source/a.txt" "source/deep/b.txt"]);
assert(isequal(paths(f.replace(".txt", ".p")), ["source/a.p" "source/deep/b.p"]));
assert(isequal(replace(f, "source", "src").paths, ["src/a.txt" "src/deep/b.txt"]));
g = fc.replace("*.txt", "a.txt");
q = g.paths;
assert(numel(q) == 2 && endsWith(q(1), "a.txt"));
disp('CHECK_DONE');
"#,
    )
    .unwrap();
    let check = run(&["run", "check.m"]);
    assert!(
        check.status.success() && String::from_utf8_lossy(&check.stdout).contains("CHECK_DONE"),
        "{check:#?}"
    );
    assert_eq!(
        runs(),
        "bundle always listing always bundle always bundle always "
    );
}

#[test]
fn buildtool_runs_builtin_clean_code_issues_and_test_task_classes() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path().join("project");
    std::fs::create_dir_all(project.join("source")).unwrap();
    std::fs::create_dir_all(project.join("tests")).unwrap();
    std::fs::write(
        project.join("source").join("addOne.m"),
        "function y = addOne(x)\ny = x + 1;\nend\n",
    )
    .unwrap();
    std::fs::write(
        project.join("tests").join("sumTest.m"),
        "%% sums\nassert(1 + 1 == 2);\n",
    )
    .unwrap();
    std::fs::write(
        project.join("buildfile.m"),
        r#"
function plan = buildfile
plan = buildplan(localfunctions);
plan("clean") = matlab.buildtool.tasks.CleanTask;
plan("check") = matlab.buildtool.tasks.CodeIssuesTask("source", Configuration="Factory");
plan("test") = matlab.buildtool.tasks.TestTask("tests", "SourceFiles", "source");
plan("bundle").Outputs = "out/bundle.txt";
assert(plan("check").Configuration == "factory", plan("check").Configuration);
assert(matlab.buildtool.tasks.CodeIssuesTask("source").Configuration == "active", 'default Configuration');
try
    matlab.buildtool.tasks.CodeIssuesTask("source", Configuration="");
    error('an empty Configuration was accepted');
catch err
    assert(contains(err.message, 'Configuration'), err.message);
end
plan("test").Dependencies = "check";
plan.DefaultTasks = ["bundle" "test"];
assert(strcmp(class(plan("clean")), 'matlab.buildtool.tasks.CleanTask'), 'clean class');
assert(strcmp(class(plan("check")), 'matlab.buildtool.tasks.CodeIssuesTask'), 'check class');
assert(strcmp(class(plan("test")), 'matlab.buildtool.tasks.TestTask'), 'test class');
assert(strcmp(class(plan("bundle")), 'matlab.buildtool.Task'), 'bundle class');
assert(isa(plan("test"), 'matlab.buildtool.Task'), 'TestTask is a Task');
assert(plan("check").ErrorThreshold == 0 && isinf(plan("check").WarningThreshold), 'thresholds');
assert(plan("test").Dependencies == "check", 'dependencies on a built-in task');
assert(numel(plan.Tasks) == 4, 'one Tasks array holds every class');
end
function bundleTask(~)
if ~isfolder('out')
    mkdir('out');
end
fid = fopen(fullfile('out', 'bundle.txt'), 'w');
fprintf(fid, 'bundle');
fclose(fid);
end
"#,
    )
    .unwrap();
    let run = |arguments: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_runmat"))
            .current_dir(&project)
            .env(
                "RUNMAT_PACKAGE_CACHE_DIR",
                workspace.path().join("package-cache"),
            )
            .args(["--color", "never", "--no-jit"])
            .args(arguments)
            .output()
            .unwrap()
    };
    let text = |output: &std::process::Output| {
        format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    };
    let listed = run(&["buildtool", "--tasks"]);
    assert!(listed.status.success(), "{listed:#?}");
    let listed = text(&listed);
    assert!(
        listed_task(&listed, "clean", "Delete task outputs and traces"),
        "{listed}"
    );
    assert!(
        listed_task(&listed, "check", "Identify code issues"),
        "{listed}"
    );
    assert!(listed_task(&listed, "test", "Run tests"), "{listed}");
    assert!(listed.contains("test   - Run tests"), "{listed}");

    let first = run(&["buildtool"]);
    assert!(first.status.success(), "{first:#?}");
    let first = text(&first);
    for task in ["bundle", "check", "test"] {
        assert!(first.contains(&format!("** Finished {task}")), "{first}");
    }
    assert!(project.join("out").join("bundle.txt").is_file());
    assert!(project.join(".buildtool").join("bundle.trace").is_file());
    assert!(project.join(".buildtool").join("test.trace").is_file());

    // --verbosity: terse drops the per-task lines; detailed names the reason
    // a task was skipped.
    let terse = run(&["buildtool", "--verbosity", "terse", "bundle"]);
    assert!(terse.status.success(), "{terse:#?}");
    assert!(!text(&terse).contains("** Starting"), "{}", text(&terse));
    let detailed = run(&["buildtool", "--verbosity", "Detailed", "test"]);
    assert!(detailed.status.success(), "{detailed:#?}");
    let detailed = text(&detailed);
    assert!(detailed.contains("** Finished check"), "{detailed}");
    assert!(
        detailed.contains("** Skipped test (up-to-date)"),
        "{detailed}"
    );
    let wrong = run(&["buildtool", "--verbosity", "loud"]);
    assert!(!wrong.status.success(), "{wrong:#?}");

    let clean = run(&["buildtool", "clean"]);
    assert!(clean.status.success(), "{clean:#?}");
    assert!(!project.join("out").join("bundle.txt").exists());
    assert!(!project.join(".buildtool").join("bundle.trace").exists());
    assert!(!project.join(".buildtool").join("test.trace").exists());

    std::fs::write(
        project.join("tests").join("brokenTest.m"),
        "%% fails\nassert(1 + 1 == 3);\n",
    )
    .unwrap();
    let failing = run(&["buildtool", "test"]);
    assert!(!failing.status.success(), "{failing:#?}");
    let failing = text(&failing);
    assert!(failing.contains("1 of 2 tests failed"), "{failing}");
    assert!(failing.contains("** Failed test"), "{failing}");
    std::fs::remove_file(project.join("tests").join("brokenTest.m")).unwrap();

    std::fs::write(
        project.join("source").join("broken.m"),
        "function y = broken(\n",
    )
    .unwrap();
    let issues = run(&["buildtool", "check"]);
    assert!(!issues.status.success(), "{issues:#?}");
    let issues = text(&issues);
    assert!(
        issues.contains("Code issues exceed the task thresholds"),
        "{issues}"
    );
    assert!(issues.contains("broken.m"), "{issues}");

    // The starter file that `buildtool -init` writes imports the classes.
    let starter = workspace.path().join("starter");
    std::fs::create_dir_all(&starter).unwrap();
    std::fs::write(
        starter.join("buildfile.m"),
        runmat_core::build_tool::STARTER_BUILD_FILE,
    )
    .unwrap();
    let starter_tasks = run(&[
        "buildtool",
        "--tasks",
        "--build-file",
        starter.to_str().unwrap(),
    ]);
    assert!(starter_tasks.status.success(), "{starter_tasks:#?}");
    let starter_tasks = text(&starter_tasks);
    assert!(
        listed_task(&starter_tasks, "clean", "Delete task outputs and traces"),
        "{starter_tasks}"
    );
    assert!(
        listed_task(&starter_tasks, "test", "Run tests"),
        "{starter_tasks}"
    );
}

#[test]
fn buildtool_clean_task_arguments_select_tasks_and_groups() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(
        project.join("buildfile.m"),
        r#"
function plan = buildfile
plan = buildplan;
plan("clean") = matlab.buildtool.tasks.CleanTask;
plan("a") = matlab.buildtool.Task(Actions=@(~) touch("a.txt"));
plan("a").Outputs = "a.txt";
plan("b") = matlab.buildtool.Task(Actions=@(~) touch("b.txt"));
plan("b").Outputs = "b.txt";
plan("g:x") = matlab.buildtool.Task(Actions=@(~) touch("gx.txt"));
plan("g:x").Outputs = "gx.txt";
plan("g:y") = matlab.buildtool.Task(Actions=@(~) touch("gy.txt"));
plan("g:y").Outputs = "gy.txt";
plan("n:m:z") = matlab.buildtool.Task(Actions=@(~) touch("nmz.txt"));
plan("n:m:z").Outputs = "nmz.txt";
end
function touch(name)
fid = fopen(name, 'w');
fprintf(fid, 'x');
fclose(fid);
end
"#,
    )
    .unwrap();
    std::fs::write(
        project.join("check.m"),
        r#"
buildtool a b g
assert(isfile("a.txt") && isfile("b.txt") && isfile("gx.txt") && isfile("gy.txt"), 'built');
buildtool clean("a")
assert(~isfile("a.txt") && isfile("b.txt") && isfile("gx.txt"), 'clean("a") deletes only a');
buildtool clean("g")
assert(~isfile("gx.txt") && ~isfile("gy.txt") && isfile("b.txt"), 'clean("g") deletes the group');
buildtool g:x
plan = buildfile;
run(plan, "clean", {["g:x" "b"]});
assert(~isfile("gx.txt") && ~isfile("b.txt"), 'clean of a string array');
try
    buildtool clean("nope")
    error('an unknown task name was accepted');
catch err
    assert(contains(err.message, 'nope'), err.message);
end
buildtool n
assert(isfile("nmz.txt"), 'buildtool n runs the nested group');
buildtool clean("n:m")
assert(~isfile("nmz.txt"), 'clean("n:m") deletes the nested group outputs');
buildtool a n:m:z
buildtool clean
assert(~isfile("a.txt") && ~isfile("nmz.txt"), 'clean with no argument deletes every output');
disp('check ok');
"#,
    )
    .unwrap();
    let (ok, text) = run_runmat_in(&project, &["check.m"]);
    assert!(ok && text.contains("check ok"), "{text}");
}

#[test]
fn plan_plot_draws_tasks_and_dependency_edges() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(
        project.join("buildfile.m"),
        r#"
function plan = buildfile
plan = buildplan(localfunctions);
plan("clean") = matlab.buildtool.tasks.CleanTask;
plan("mex").Description = "Build MEX files";
plan("mex").Outputs = "toolbox/arrayProduct.mexa64";
plan("archive").Inputs = plan("mex").Outputs;
end
function mexTask(~)
end
function archiveTask(~)
end
"#,
    )
    .unwrap();
    std::fs::write(
        project.join("plotcheck.m"),
        r#"
plan = matlab.buildtool.Plan.load;
plot(plan);
t = findobj(gca, 'Type', 'text');
names = strings(1, numel(t));
for k = 1:numel(t)
    names(k) = string(get(t(k), 'String'));
end
assert(isequal(sort(names), ["archive" "clean" "mex"]), 'one label per task');
lines = findobj(gca, 'Type', 'line');
assert(numel(lines) == 2, 'one node series and one edge series');
% archive's Inputs are mex's Outputs, so an edge runs from archive (top
% row) down to mex (second row), as in the R2026a example.
edgeY = [];
for k = 1:numel(lines)
    y = get(lines(k), 'YData');
    if numel(y) > 3
        edgeY = y(~isnan(y));
    end
end
assert(~isempty(edgeY) && min(edgeY) < -0.8, 'inferred archive -> mex edge');
plot(plan, ShowAllTasks=true);
assert(numel(findobj(gca, 'Type', 'text')) == 3, 'ShowAllTasks plots every task');
plot(plan, 'ShowAllTasks', false);
assert(numel(findobj(gca, 'Type', 'text')) == 3, 'a replot replaces the graph');
try
    h = plot(plan);
    error('plot(plan) returned an output');
catch err
    assert(strcmp(err.identifier, 'RunMat:buildplan:TooManyOutputs'), err.identifier);
end
try
    plot(plan, ShowAllTasks=2);
    error('ShowAllTasks=2 was accepted');
catch err
    assert(contains(err.message, 'ShowAllTasks'), err.message);
end
disp('plot ok');
"#,
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_runmat"))
        .current_dir(&project)
        .env(
            "RUNMAT_PACKAGE_CACHE_DIR",
            workspace.path().join("package-cache"),
        )
        .args(["--color", "never", "--no-jit", "--plot-mode", "headless"])
        .arg("plotcheck.m")
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.status.success() && text.contains("plot ok"),
        "{text}"
    );
}

#[test]
fn buildtool_pcode_task_writes_pcode_files_as_documented() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path().join("project");
    std::fs::create_dir_all(project.join("source").join("private")).unwrap();
    for (folder, name) in [
        ("source", "file1"),
        ("source", "file2"),
        ("source/private", "file3"),
        ("source/private", "file4"),
    ] {
        std::fs::write(
            project.join(folder).join(format!("{name}.m")),
            format!("function {name}\ndisp('{name} ran');\nend\n"),
        )
        .unwrap();
    }
    std::fs::write(
        project.join("buildfile.m"),
        r#"
function plan = buildfile
import matlab.buildtool.tasks.PcodeTask
plan = buildplan;
plan("folder") = PcodeTask("source", "output");
plan("keep") = PcodeTask("source", "kept", PreserveSourceFolder=true);
plan("pattern") = PcodeTask("source/**/*.m", "flat", Algorithm="R2007b");
plan("inplace") = PcodeTask("source", "source");
plan("inplace").Dependencies = ["folder" "keep" "pattern"];
end
"#,
    )
    .unwrap();
    std::fs::write(
        project.join("check.m"),
        r#"
plan = matlab.buildtool.Plan.load;
t = plan("keep");
assert(strcmp(class(t), 'matlab.buildtool.tasks.PcodeTask'), class(t));
assert(isa(t, 'matlab.buildtool.Task') && t.PreserveSourceFolder, 'keep options');
assert(t.Algorithm == "R2022a" && plan("pattern").Algorithm == "R2007b", 'Algorithm');
assert(t.OutputFolder == "kept", 'OutputFolder');
p = sort(replace(plan("folder").PcodeFiles.paths', "\", "/"));
assert(isequal(p, ["output/file1.p"; "output/file2.p"; "output/private/file3.p"; "output/private/file4.p"]), strjoin(p, ' '));
p = sort(replace(plan("keep").PcodeFiles.paths', "\", "/"));
assert(isequal(p, ["kept/source/file1.p"; "kept/source/file2.p"; "kept/source/private/file3.p"; "kept/source/private/file4.p"]), strjoin(p, ' '));
p = sort(replace(plan("pattern").PcodeFiles.paths', "\", "/"));
assert(isequal(p, ["flat/file1.p"; "flat/file2.p"; "flat/file3.p"; "flat/file4.p"]), strjoin(p, ' '));
p = sort(replace(plan("inplace").PcodeFiles.paths', "\", "/"));
assert(isequal(p, ["source/file1.p"; "source/file2.p"; "source/private/file3.p"; "source/private/file4.p"]), strjoin(p, ' '));
try
    matlab.buildtool.tasks.PcodeTask("source");
    error('one argument was accepted');
catch err
    assert(contains(err.message, 'output folder'), err.message);
end
try
    matlab.buildtool.tasks.PcodeTask("source", "out", Algorithm="R2010a");
    error('an unknown algorithm was accepted');
catch err
    assert(contains(err.message, 'Algorithm'), err.message);
end
cd output
% A bare `file1` here needs run-time binding of a name the script cannot
% see when it compiles (open: language gap, .m and .p alike).
file1()
disp('check ok');
"#,
    )
    .unwrap();
    let run = |arguments: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_runmat"))
            .current_dir(&project)
            .env(
                "RUNMAT_PACKAGE_CACHE_DIR",
                workspace.path().join("package-cache"),
            )
            .args(["--color", "never", "--no-jit"])
            .args(arguments)
            .output()
            .unwrap();
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        (output.status.success(), text)
    };
    let (ok, first) = run(&["buildtool", "inplace"]);
    assert!(ok, "{first}");
    for task in ["folder", "keep", "pattern", "inplace"] {
        assert!(first.contains(&format!("** Finished {task}")), "{first}");
    }
    for path in [
        "output/file1.p",
        "output/private/file4.p",
        "kept/source/private/file3.p",
        "flat/file3.p",
        "source/private/file4.p",
    ] {
        assert!(project.join(path).is_file(), "{path} missing\n{first}");
    }
    // The in-place task writes into the source folder, so only the pattern
    // task (inputs `source/**/*.m`) has unchanged inputs here.
    let (ok, second) = run(&["buildtool", "--verbosity", "Detailed", "pattern"]);
    assert!(ok, "{second}");
    assert!(
        second.contains("** Skipped pattern (up-to-date)"),
        "{second}"
    );
    std::fs::remove_file(project.join("flat").join("file2.p")).unwrap();
    let (ok, third) = run(&["buildtool", "pattern"]);
    assert!(ok && third.contains("** Finished pattern"), "{third}");
    assert!(project.join("flat").join("file2.p").is_file());
    let (ok, checked) = run(&["check.m"]);
    assert!(
        ok && checked.contains("file1 ran") && checked.contains("check ok"),
        "{checked}"
    );
}

fn run_runmat_in(project: &std::path::Path, arguments: &[&str]) -> (bool, String) {
    let (ok, stdout, stderr) = run_runmat_stdout_in(project, arguments);
    (ok, format!("{stdout}{stderr}"))
}

/// Run `runmat` in `project` and keep stdout and stderr apart.
fn run_runmat_stdout_in(project: &std::path::Path, arguments: &[&str]) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_runmat"))
        .current_dir(project)
        .env(
            "RUNMAT_PACKAGE_CACHE_DIR",
            project.join("..").join("package-cache"),
        )
        .args(["--color", "never", "--no-jit"])
        .args(arguments)
        .output()
        .unwrap();
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn buildfile_call_returns_plan_and_runs_by_inferred_dependencies() {
    // R2026a: `plan = buildfile` returns the Plan, and a task whose Inputs
    // are another task's Outputs runs after that task.
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(
        project.join("buildfile.m"),
        r#"
function plan = buildfile
plan = buildplan(localfunctions);
plan("mex").Outputs = "out/lib.txt";
plan("archive").Inputs = plan("mex").Outputs;
plan("archive").Outputs = "out/archive.txt";
end
function archiveTask(~)
assert(isfile("out/lib.txt"), "archive ran before mex");
copyfile("out/lib.txt", "out/archive.txt");
end
function mexTask(~)
if ~isfolder("out")
    mkdir("out");
end
fid = fopen("out/lib.txt", "w");
fprintf(fid, "lib");
fclose(fid);
end
"#,
    )
    .unwrap();
    std::fs::write(
        project.join("check.m"),
        r#"
plan = buildfile;
assert(isa(plan, 'matlab.buildtool.Plan'), class(plan));
assert(isempty(plan("archive").Dependencies), 'declared Dependencies stay empty');
result = run(plan, "archive");
assert(~result.Failed && numel(result.TaskResults) == 2, 'run(plan, "archive") runs mex, then archive');
assert(isfile("out/archive.txt"), 'archive output missing');
disp('check ok');
"#,
    )
    .unwrap();
    let (ok, text) = run_runmat_in(&project, &["check.m"]);
    assert!(ok && text.contains("check ok"), "{text}");
    std::fs::remove_dir_all(project.join("out")).unwrap();
    let (ok, text) = run_runmat_in(&project, &["buildtool", "archive"]);
    assert!(ok, "{text}");
    let mex = text.find("** Finished mex").expect(&text);
    let archive = text.find("** Finished archive").expect(&text);
    assert!(mex < archive, "{text}");
}

#[test]
fn buildfile_call_returns_plan_in_a_manifest_project() {
    // `plan = buildfile` in a project with a runmat.toml package manifest
    // returns the loaded Plan, as it does in a loose project.
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(
        project.join("runmat.toml"),
        "[package]\nname = \"buildplan-manifest\"\nversion = \"1.0.0\"\n\n[sources]\nroots = [\".\"]\n",
    )
    .unwrap();
    std::fs::write(
        project.join("buildfile.m"),
        r#"
function plan = buildfile
plan = buildplan(localfunctions);
plan.DefaultTasks = "hello";
end
function helloTask(~)
% Print a greeting
disp("hello from the manifest project");
end
"#,
    )
    .unwrap();
    std::fs::write(
        project.join("check.m"),
        r#"
plan = buildfile;
assert(isa(plan, 'matlab.buildtool.Plan'), class(plan));
assert(isequal(plan.DefaultTasks, "hello"), 'default tasks');
result = run(plan);
assert(~result.Failed && numel(result.TaskResults) == 1, 'run(plan) runs hello');
disp('check ok');
"#,
    )
    .unwrap();
    let (ok, text) = run_runmat_in(&project, &["check.m"]);
    assert!(
        ok && text.contains("check ok") && text.contains("hello from the manifest project"),
        "{text}"
    );
}

#[test]
fn buildtool_mex_task_builds_mex_file_as_documented() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path().join("project");
    std::fs::create_dir_all(project.join("mex")).unwrap();
    std::fs::write(
        project.join("mex").join("explore.c"),
        r#"
#include "mex.h"
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    plhs[0] = mxCreateDoubleScalar(42.0);
}
"#,
    )
    .unwrap();
    std::fs::write(
        project.join("buildfile.m"),
        r#"
function plan = buildfile
import matlab.buildtool.tasks.MexTask
plan = buildplan;
plan("mex") = MexTask("mex/explore.c", "toolbox");
plan("named") = MexTask("mex/*.c", "build", Filename="exploreNamed", Options="-R2018a", Description="Named MEX");
plan("archive") = matlab.buildtool.Task(Description="Archive the MEX file");
plan("archive").Inputs = plan("mex").Outputs;
plan.DefaultTasks = "mex";
end
"#,
    )
    .unwrap();
    std::fs::write(
        project.join("check.m"),
        r#"
plan = buildfile;
t = plan("mex");
assert(strcmp(class(t), 'matlab.buildtool.tasks.MexTask'), class(t));
assert(isa(t, 'matlab.buildtool.Task'), 'MexTask is a Task');
assert(t.Filename == "explore" && t.OutputFolder == "toolbox", 'Filename/OutputFolder');
assert(t.Description == "Build MEX file", t.Description);
assert(isempty(t.Options), 'no options by default');
f = replace(string(t.MexFile.paths), "\", "/");
assert(numel(f) == 1 && endsWith(f, "toolbox/explore." + mexext), f);
n = plan("named");
assert(n.Filename == "exploreNamed" && n.Options == "-R2018a" && n.Description == "Named MEX", 'named options');
assert(endsWith(replace(string(n.MexFile.paths), "\", "/"), "build/exploreNamed." + mexext), 'named MexFile');
try
    matlab.buildtool.tasks.MexTask("mex/explore.c");
    error('one argument was accepted');
catch err
    assert(contains(err.message, 'output folder'), err.message);
end
try
    matlab.buildtool.tasks.MexTask("mex/explore.c", "out", Api="R2018a");
    error('an unknown option was accepted');
catch err
    assert(contains(err.message, 'Api'), err.message);
end
disp('check ok');
"#,
    )
    .unwrap();
    let (ok, text) = run_runmat_in(&project, &["check.m"]);
    assert!(ok && text.contains("check ok"), "{text}");
    let (ok, first) = run_runmat_in(&project, &["buildtool", "mex", "named"]);
    assert!(ok, "{first}");
    let ext = |dir: &str, stem: &str| {
        std::fs::read_dir(project.join(dir))
            .unwrap()
            .filter_map(Result::ok)
            .any(|entry| {
                let name = entry.file_name().to_string_lossy().into_owned();
                name.starts_with(&format!("{stem}.mex"))
            })
    };
    assert!(ext("toolbox", "explore"), "{first}");
    assert!(ext("build", "exploreNamed"), "{first}");
    let (ok, second) = run_runmat_in(&project, &["buildtool", "--verbosity", "Detailed", "mex"]);
    assert!(
        ok && second.contains("** Skipped mex (up-to-date)"),
        "{second}"
    );
    std::fs::write(project.join("call.m"), "addpath toolbox\ndisp(explore())\n").unwrap();
    let (ok, called) = run_runmat_in(&project, &["call.m"]);
    assert!(ok && called.contains("42"), "{called}");
}

#[test]
fn buildtool_test_task_tag_selects_tests() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path().join("project");
    std::fs::create_dir_all(project.join("tests")).unwrap();
    std::fs::write(
        project.join("tests").join("failingTest.m"),
        "%% fails\nassert(false, 'untagged test ran');\n",
    )
    .unwrap();
    std::fs::write(
        project.join("buildfile.m"),
        r#"
function plan = buildfile
plan = buildplan;
plan("all") = matlab.buildtool.tasks.TestTask("tests");
plan("tagged") = matlab.buildtool.tasks.TestTask("tests", Tag="Unit");
plan("quiet") = matlab.buildtool.tasks.TestTask("tests", Tag="Unit", OutputDetail="Verbose", LoggingLevel=2);
end
"#,
    )
    .unwrap();
    std::fs::write(
        project.join("check.m"),
        "plan = buildfile;\nassert(plan(\"tagged\").Tag == \"Unit\" && isempty(plan(\"all\").Tag), 'Tag');\nq = plan(\"quiet\");\nassert(isequal(q.OutputDetail, matlab.automation.Verbosity.Verbose) && isequal(q.LoggingLevel, matlab.automation.Verbosity.Concise), 'verbosity');\nassert(isempty(plan(\"all\").OutputDetail) && isempty(plan(\"all\").LoggingLevel), 'default verbosity');\ndisp('check ok');\n",
    )
    .unwrap();
    let (ok, text) = run_runmat_in(&project, &["check.m"]);
    assert!(ok && text.contains("check ok"), "{text}");
    let (ok, tagged) = run_runmat_in(&project, &["buildtool", "tagged"]);
    assert!(ok && tagged.contains("** Finished tagged"), "{tagged}");
    let (ok, quiet) = run_runmat_in(&project, &["buildtool", "quiet"]);
    assert!(ok && quiet.contains("** Finished quiet"), "{quiet}");
    let (ok, all) = run_runmat_in(&project, &["buildtool", "all"]);
    assert!(!ok && all.contains("** Failed all"), "{all}");
}

/// Task groups as in the R2026a "Create Groups of Tasks" page and the
/// `matlab.buildtool.TaskGroup` reference page (with plain Tasks in place of
/// MexTask): `group:task` keys, `plan("mex").Tasks`, running a group or a
/// member, a task depending on a group, group Dependencies, `-skip` of a
/// group, `-tasks` and `-tasks all`, and `plot(plan, ShowAllTasks=tf)`.
#[test]
fn buildtool_task_groups_follow_the_documented_examples() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(
        project.join("buildfile.m"),
        r#"
function plan = buildfile
import matlab.buildtool.Task
import matlab.buildtool.TaskGroup
plan = buildplan(localfunctions);
plan("mex:arrayProduct") = Task(Description="Build arrayProduct MEX file", Actions=@buildArrayProduct);
plan("mex:yprime") = Task(Description="Build yprime MEX file", Actions=@buildYprime);
plan("mex").Description = "Build MEX files";
plan("test").Dependencies = "mex";
plan("docs") = TaskGroup([Task(Actions=@buildGuide) Task(Actions=@buildApi)], ...
    TaskNames=["guide" "api"], Description="Build docs", Dependencies="setup");
plan.DefaultTasks = "test";
end
function setupTask(~)
% Prepare the docs
disp('setup ran');
end
function testTask(~)
% Run the tests
disp('test ran');
end
function buildArrayProduct(~)
disp('arrayProduct ran');
end
function buildYprime(~)
disp('yprime ran');
end
function buildGuide(~)
disp('guide ran');
end
function buildApi(~)
disp('api ran');
end
"#,
    )
    .unwrap();
    std::fs::write(
        project.join("groupcheck.m"),
        r#"
plan = matlab.buildtool.Plan.load;
g = plan("mex");
assert(strcmp(class(g), 'matlab.buildtool.TaskGroup'), class(g));
assert(isa(g, 'matlab.buildtool.Task'), 'TaskGroup is a Task in R2026a');
assert(g.Name == "mex" && g.Description == "Build MEX files", 'group name and description');
assert(numel(g.Tasks) == 2, 'two members');
assert(isequal([g.Tasks.Name], ["mex:arrayProduct" "mex:yprime"]), strjoin([g.Tasks.Name], ' '));
assert(plan("mex:yprime").Description == "Build yprime MEX file", 'member by group:task');
assert(isequal(plan("test").Dependencies, "mex"), 'depends on the group');
d = plan("docs");
assert(isequal(d.Dependencies, "setup") && isequal([d.Tasks.Name], ["docs:guide" "docs:api"]), 'TaskGroup options');
u = matlab.buildtool.TaskGroup([matlab.buildtool.Task matlab.buildtool.Task]);
assert(u.Name == "" && isequal([u.Tasks.Name], ["task1" "task2"]), 'default TaskNames');
try
    matlab.buildtool.TaskGroup([matlab.buildtool.Task matlab.buildtool.Task], TaskNames="one");
    error('a short TaskNames was accepted');
catch err
    assert(strcmp(err.identifier, 'RunMat:buildplan:InvalidTaskNames'), err.identifier);
end
% Nested groups (TaskGroup Tips): g1 holds g1:t1 and the group g1:g2.
q = buildplan;
q("g1:t1") = matlab.buildtool.Task;
q("g1:g2:t2") = matlab.buildtool.Task(Description="two");
q("g1:g2:t3") = matlab.buildtool.Task;
assert(isequal([q("g1").Tasks.Name], ["g1:t1" "g1:g2"]), strjoin([q("g1").Tasks.Name], ' '));
assert(isa(q("g1:g2"), 'matlab.buildtool.TaskGroup'), class(q("g1:g2")));
assert(isequal([q("g1:g2").Tasks.Name], ["g1:g2:t2" "g1:g2:t3"]), strjoin([q("g1:g2").Tasks.Name], ' '));
assert(q("g1:g2:t2").Description == "two", 'nested member by full name');
q("g1:g2:t2") = matlab.buildtool.Task(Description="again");
assert(q("g1:g2:t2").Description == "again" && numel(q("g1:g2").Tasks) == 2, 'nested replace');
try
    q("g1:t1:x") = matlab.buildtool.Task;
    error('a task was used as a group');
catch err
    assert(strcmp(err.identifier, 'RunMat:buildplan:NotATaskGroup'), err.identifier);
end
try
    matlab.buildtool.TaskGroup(q("g1:g2"));
    error('a group was accepted as a TaskGroup member');
catch err
    assert(strcmp(err.identifier, 'RunMat:buildplan:NestedTaskGroup'), err.identifier);
end
plot(plan);
names = string(get(findobj(gca, 'Type', 'text'), 'String'));
assert(isequal(sort(names(:))', ["docs" "mex" "setup" "test"]), strjoin(names, ' '));
plot(plan, ShowAllTasks=true);
names = string(get(findobj(gca, 'Type', 'text'), 'String'));
assert(isequal(sort(names(:))', ["docs:api" "docs:guide" "mex:arrayProduct" "mex:yprime" "setup" "test"]), strjoin(names, ' '));
disp('groups ok');
"#,
    )
    .unwrap();
    let run = |arguments: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_runmat"))
            .current_dir(&project)
            .env(
                "RUNMAT_PACKAGE_CACHE_DIR",
                workspace.path().join("package-cache"),
            )
            .args(["--color", "never", "--no-jit", "--plot-mode", "headless"])
            .args(arguments)
            .output()
            .unwrap();
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        (output.status.success(), text)
    };
    let ran = |text: &str, task: &str| text.contains(&format!("{task} ran"));

    let (ok, listed) = run(&["buildtool", "--tasks"]);
    assert!(ok, "{listed}");
    assert!(listed_task(&listed, "mex", "Build MEX files"), "{listed}");
    assert!(listed_task(&listed, "docs", "Build docs"), "{listed}");
    assert!(
        !listed.contains("mex:yprime"),
        "-tasks lists a group once\n{listed}"
    );
    let (ok, all) = run(&["buildtool", "--tasks", "all"]);
    assert!(ok, "{all}");
    assert!(
        listed_task(&all, "mex:arrayProduct", "Build arrayProduct MEX file")
            && listed_task(&all, "mex:yprime", "Build yprime MEX file")
            && all.contains("docs:guide"),
        "-tasks all lists group members\n{all}"
    );
    assert!(listed_task(&all, "mex", "Build MEX files"), "{all}");
    let mex = all.find("\nmex ").map_or(0, |at| at + 1);
    assert!(all.find("mex:arrayProduct").unwrap() > mex, "{all}");

    // Running a group runs each member; a member runs alone.
    let (ok, group) = run(&["buildtool", "mex"]);
    assert!(
        ok && ran(&group, "arrayProduct") && ran(&group, "yprime"),
        "{group}"
    );
    assert!(!ran(&group, "test"), "{group}");
    let (ok, member) = run(&["buildtool", "mex:yprime"]);
    assert!(
        ok && ran(&member, "yprime") && !ran(&member, "arrayProduct"),
        "{member}"
    );
    assert!(member.contains("** Finished mex:yprime"), "{member}");

    // test depends on the group, so both members run first.
    let (ok, default) = run(&["buildtool"]);
    assert!(ok, "{default}");
    let order = ["arrayProduct ran", "yprime ran", "test ran"].map(|line| {
        default
            .find(line)
            .unwrap_or_else(|| panic!("{line}\n{default}"))
    });
    assert!(order[0] < order[1] && order[1] < order[2], "{default}");

    // The group's Dependencies apply to each member.
    let (ok, docs) = run(&["buildtool", "docs:api"]);
    assert!(
        ok && ran(&docs, "setup") && ran(&docs, "api") && !ran(&docs, "guide"),
        "{docs}"
    );
    assert!(
        docs.find("setup ran").unwrap() < docs.find("api ran").unwrap(),
        "{docs}"
    );

    // Skipping a group skips every member.
    let (ok, skipped) = run(&["buildtool", "--skip", "mex", "test"]);
    assert!(ok && ran(&skipped, "test"), "{skipped}");
    assert!(
        !ran(&skipped, "arrayProduct") && !ran(&skipped, "yprime"),
        "{skipped}"
    );

    // In-language buildtool -tasks all, and the value checks.
    std::fs::write(
        project.join("listcheck.m"),
        "buildtool -tasks\nbuildtool -tasks all\n",
    )
    .unwrap();
    let (ok, language) = run(&["listcheck.m"]);
    assert!(ok, "{language}");
    assert_eq!(language.matches("mex:yprime").count(), 1, "{language}");
    let (ok, checked) = run(&["groupcheck.m"]);
    assert!(ok && checked.contains("groups ok"), "{checked}");
}

/// R2026a `MexTask.forEachFile` example "Build MEX Files": one MexTask per
/// source file in a task group, named after the file.
#[test]
fn buildtool_mex_task_for_each_file_builds_a_task_group() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    for (stem, value) in [("explore", "1.0"), ("yprime", "2.0")] {
        std::fs::write(
            project.join(format!("{stem}.c")),
            format!(
                "#include \"mex.h\"\nvoid mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {{\n    plhs[0] = mxCreateDoubleScalar({value});\n}}\n"
            ),
        )
        .unwrap();
    }
    std::fs::write(
        project.join("buildfile.m"),
        r#"
function plan = buildfile
import matlab.buildtool.tasks.CleanTask
import matlab.buildtool.tasks.MexTask
plan = buildplan;
plan("clean") = CleanTask;
plan("mex") = MexTask.forEachFile(["explore.c" "yprime.c"],"output");
end
"#,
    )
    .unwrap();
    std::fs::write(
        project.join("check.m"),
        r#"
plan = buildfile;
g = plan("mex");
assert(isa(g, 'matlab.buildtool.TaskGroup'), class(g));
assert(g.Description == "Build MEX files", g.Description);
t = plan("mex").Tasks;
assert(numel(t) == 2, 'two tasks');
assert(t(1).Name == "mex:explore" && t(2).Name == "mex:yprime", 'names');
assert(t(1).Description == "Build explore MEX file", t(1).Description);
e = plan("mex:yprime");
assert(isa(e, 'matlab.buildtool.tasks.MexTask') && e.Filename == "yprime", 'member');
disp('check ok');
"#,
    )
    .unwrap();
    let (ok, text) = run_runmat_in(&project, &["check.m"]);
    assert!(ok && text.contains("check ok"), "{text}");
    let (ok, built) = run_runmat_in(&project, &["buildtool", "mex"]);
    assert!(ok, "{built}");
    for task in ["mex:explore", "mex:yprime"] {
        assert!(built.contains(&format!("** Finished {task}")), "{built}");
    }
    std::fs::write(
        project.join("call.m"),
        "addpath output\nassert(explore() == 1 && yprime() == 2);\ndisp('called ok');\n",
    )
    .unwrap();
    let (ok, called) = run_runmat_in(&project, &["call.m"]);
    assert!(ok && called.contains("called ok"), "{called}");
}

/// TestTask (R2026a): `Strict`, `SupportingFiles`, `TestResults` (.xml
/// JUnit, .html, .pdf, .mat), `CodeCoverageResults` (.xml Cobertura) and
/// `addCodeCoverage` in both call forms, as in the "Generate Test and
/// Coverage Artifacts" example and the addCodeCoverage page. CodeIssuesTask
/// `Results` (.sarif and .mat) as in its reference page, including the
/// example whose WarningThreshold=0 fails the task after writing SARIF.
#[test]
fn buildtool_test_and_code_issues_tasks_write_documented_results() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path().join("project");
    for folder in ["tests", "warn", "src", "lint", "data"] {
        std::fs::create_dir_all(project.join(folder)).unwrap();
    }
    std::fs::write(
        project.join("quadraticSolver.m"),
        "function r = quadraticSolver(a, b, c)\nd = sqrt(b^2 - 4*a*c);\nr = [(-b + d)/(2*a) (-b - d)/(2*a)];\nend\n",
    )
    .unwrap();
    std::fs::write(
        project.join("tests").join("solverTest.m"),
        "%% real roots\nr = quadraticSolver(1, -3, 2);\nassert(isequal(r, [2 1]));\n",
    )
    .unwrap();
    std::fs::write(
        project.join("warn").join("warnTest.m"),
        "%% issues a warning\nwarning('fixture:warn', 'a warning from the test');\nassert(true);\n",
    )
    .unwrap();
    std::fs::write(project.join("data").join("input.txt"), "1 2 3\n").unwrap();
    std::fs::write(
        project.join("src").join("clean.m"),
        "function y = clean(x)\ny = x + 1;\nend\n",
    )
    .unwrap();
    std::fs::write(
        project.join("lint").join("noisy.m"),
        "function y = noisy(x)\nunused = 3;\ny = (x;\nend\n",
    )
    .unwrap();
    std::fs::write(
        project.join("buildfile.m"),
        r#"
function plan = buildfile
import matlab.buildtool.tasks.TestTask
import matlab.buildtool.tasks.CodeIssuesTask
plan = buildplan;
plan("test") = TestTask("tests", SourceFiles="quadraticSolver.m", ...
    TestResults="test-results/results.xml", ...
    CodeCoverageResults="code-coverage/results.xml");
plan("reports") = TestTask("tests", ...
    TestResults=["test-results/report.html" "test-results/report.pdf" "test-results/results.mat"]);
plan("cover") = TestTask("tests", SourceFiles="quadraticSolver.m").addCodeCoverage( ...
    "code-coverage/report.html");
plan("cover2") = addCodeCoverage(TestTask("tests", SourceFiles="quadraticSolver.m"), ...
    ["code-coverage/c.xml" "code-coverage/c.mat"], Metrics="statement");
plan("lenient") = TestTask("warn");
plan("strict") = TestTask("warn", Strict=true);
plan("support") = TestTask("tests", SupportingFiles="data");
plan("issues") = CodeIssuesTask("src", ...
    Results=["code-issues/results.sarif" "code-issues/results.mat"]);
plan("check") = CodeIssuesTask("lint", WarningThreshold=0, ...
    Results="code-issues/lint.sarif");
end
"#,
    )
    .unwrap();
    std::fs::write(
        project.join("props.m"),
        r#"
plan = buildfile;
t = plan("test");
assert(contains(strjoin(t.TestResults.paths, " "), "test-results/results.xml"), 'TestResults');
assert(contains(strjoin(t.CodeCoverageResults.paths, " "), "code-coverage/results.xml"), 'CodeCoverageResults');
assert(~t.Strict && plan("strict").Strict, 'Strict');
assert(contains(strjoin(plan("cover2").CodeCoverageResults.paths, " "), "c.mat"), 'addCodeCoverage');
assert(contains(strjoin(plan("support").SupportingFiles.paths, " "), "data"), 'SupportingFiles');
p = plan("issues").Results.paths';
assert(numel(p) == 2, 'Results');
try
    matlab.buildtool.tasks.TestTask("tests", CodeCoverageResults="cov.xml");
    error('fixture:noerror', 'coverage without SourceFiles must fail');
catch err
    assert(~strcmp(err.identifier, 'fixture:noerror'), err.message);
end
try
    matlab.buildtool.tasks.TestTask(TestResults="report.txt");
    error('fixture:noerror', 'an unsupported report extension must fail');
catch err
    assert(~strcmp(err.identifier, 'fixture:noerror'), err.message);
end
disp('props ok');
"#,
    )
    .unwrap();
    let (ok, text) = run_runmat_in(&project, &["props.m"]);
    assert!(ok && text.contains("props ok"), "{text}");

    let read = |path: &str| std::fs::read(project.join(path)).unwrap_or_default();
    let (ok, test) = run_runmat_in(&project, &["buildtool", "test"]);
    assert!(ok && test.contains("** Finished test"), "{test}");
    let junit = String::from_utf8(read("test-results/results.xml")).unwrap();
    assert!(
        junit.contains("<testsuites tests=\"1\" failures=\"0\""),
        "{junit}"
    );
    let cobertura = String::from_utf8(read("code-coverage/results.xml")).unwrap();
    // The report covers the SourceFiles (quadraticSolver.m, lines 2 and 3,
    // both run), not the test file, with project-relative names.
    assert!(
        cobertura.contains("<coverage ")
            && cobertura.contains("<package name=\".\"")
            && cobertura.contains("filename=\"quadraticSolver.m\"")
            && cobertura.contains("<line number=\"2\" hits=\"")
            && cobertura.contains("<line number=\"3\" hits=\"")
            && !cobertura.contains("hits=\"0\"")
            && cobertura.contains("lines-valid=\"2\" lines-covered=\"2\"")
            && !cobertura.contains("solverTest.m")
            && !cobertura.contains("path:"),
        "{cobertura}"
    );

    let (ok, reports) = run_runmat_in(&project, &["buildtool", "reports"]);
    assert!(ok, "{reports}");
    assert!(String::from_utf8(read("test-results/report.html"))
        .unwrap()
        .contains("Total Tests: 1"));
    assert!(read("test-results/report.pdf").starts_with(b"%PDF-"));
    assert!(read("test-results/results.mat").starts_with(b"MATLAB 5.0 MAT-file"));
    std::fs::write(
        project.join("loadcheck.m"),
        "i = load('code-issues/results.mat');\nassert(isstruct(i.issues) && isfield(i.issues, 'Issues') && isfield(i.issues, 'Files'), 'issues struct');\ndisp('load ok');\n",
    )
    .unwrap();

    for task in ["cover", "cover2"] {
        let (ok, text) = run_runmat_in(&project, &["buildtool", task]);
        assert!(ok, "{text}");
    }
    assert!(String::from_utf8(read("code-coverage/report.html"))
        .unwrap()
        .contains("Code Coverage Report"));
    assert!(!read("code-coverage/c.xml").is_empty() && !read("code-coverage/c.mat").is_empty());

    let (ok, lenient) = run_runmat_in(&project, &["buildtool", "lenient"]);
    assert!(ok, "a warning passes without Strict\n{lenient}");
    let (ok, strict) = run_runmat_in(&project, &["buildtool", "strict"]);
    assert!(!ok && strict.contains("** Failed strict"), "{strict}");
    let (ok, support) = run_runmat_in(&project, &["buildtool", "support"]);
    assert!(ok, "{support}");

    let (ok, issues) = run_runmat_in(&project, &["buildtool", "issues"]);
    assert!(ok, "{issues}");
    assert!(String::from_utf8(read("code-issues/results.sarif"))
        .unwrap()
        .contains("\"version\""));
    let (ok, loaded) = run_runmat_in(&project, &["loadcheck.m"]);
    assert!(ok && loaded.contains("load ok"), "{loaded}");
    let (ok, check) = run_runmat_in(&project, &["buildtool", "check"]);
    assert!(!ok && check.contains("** Failed check"), "{check}");
    assert!(
        !read("code-issues/lint.sarif").is_empty(),
        "a failing CodeIssuesTask still writes its results"
    );
}

/// Nested task groups (TaskGroup Tips): `plan("g1:g2:t2") = Task` makes the
/// nested group `g1:g2`. `buildtool -tasks` (documented spelling) lists the
/// top-level entries; `-tasks all` lists every group and task under its full
/// name, a group before its members, names padded to one column.
#[test]
fn buildtool_tasks_all_lists_nested_groups_and_their_tasks() {
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(
        project.join("buildfile.m"),
        r#"
function plan = buildfile
import matlab.buildtool.Task
plan = buildplan(localfunctions);
plan("g1:t1") = Task(Description="First task", Actions=@runFirst);
plan("g1:g2:t2") = Task(Description="Second task", Actions=@runSecond);
plan("g1:g2:t3") = Task(Description="Third task", Actions=@runThird);
plan("g1").Description = "Outer group";
end
function soloTask(~)
% Run alone
disp('solo ran');
end
function runFirst(~)
disp('t1 ran');
end
function runSecond(~)
disp('t2 ran');
end
function runThird(~)
disp('t3 ran');
end
"#,
    )
    .unwrap();
    // The listing is on stdout. Stderr can carry log records from the
    // graphics probe, such as the multi-line wgpu downlevel warning on
    // Windows, so the listing is read from stdout alone.
    let lines = |text: &str| {
        text.lines()
            .filter(|line| !line.trim().is_empty())
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    let (ok, top, stderr) = run_runmat_stdout_in(&project, &["buildtool", "-tasks"]);
    assert!(ok, "{top}{stderr}");
    assert_eq!(
        lines(&top),
        ["solo - Run alone", "g1   - Outer group"],
        "{top}{stderr}"
    );
    let (ok, all, stderr) = run_runmat_stdout_in(&project, &["buildtool", "-tasks", "all"]);
    assert!(ok, "{all}{stderr}");
    assert_eq!(
        lines(&all),
        [
            "solo     - Run alone",
            "g1       - Outer group",
            "g1:t1    - First task",
            "g1:g2",
            "g1:g2:t2 - Second task",
            "g1:g2:t3 - Third task",
        ],
        "{all}{stderr}"
    );
    let (ok, nested) = run_runmat_in(&project, &["buildtool", "g1:g2"]);
    assert!(
        ok && nested.contains("t2 ran") && nested.contains("t3 ran") && !nested.contains("t1 ran"),
        "{nested}"
    );
}
