use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use tempfile::TempDir;

fn runmat_binary() -> PathBuf {
    let mut path = std::env::current_exe().expect("test executable has a path");
    path.pop();
    if path.ends_with("deps") {
        path.pop();
    }
    path.push("runmat");
    path
}

fn run_script(script: &Path, config: &Path) -> Output {
    let state = config
        .parent()
        .expect("test configuration has a parent")
        .join("execution-state");
    let mut command = Command::new(runmat_binary());
    command
        .args(["--no-jit", "run"])
        .arg(script)
        .env("RUNMAT_CONFIG", config)
        .env("RUNMAT_EXECUTION_STATE_DIR", state)
        .env("NO_GUI", "1");
    bounded_output(command)
}

/// Longest a single `runmat run` in this file may take, including slow
/// unoptimized Windows builds. A run that exceeds it fails its test instead
/// of holding the CI lane until the job limit.
const RUN_LIMIT: Duration = Duration::from_secs(600);
/// After `runmat` exits, its output pipes must close promptly. A detached
/// descendant that inherited them (the local supervisor) would keep them open.
const PIPE_CLOSE_LIMIT: Duration = Duration::from_secs(30);

/// `Command::output` with a deadline: the run must exit within [`RUN_LIMIT`]
/// and its stdout and stderr must reach end of stream within
/// [`PIPE_CLOSE_LIMIT`] after that. Either failure panics with the reason.
fn bounded_output(mut command: Command) -> Output {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("runmat starts");
    let read_to_end = |mut pipe: Box<dyn Read + Send>| {
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = pipe.read_to_end(&mut bytes);
            let _ = sender.send(bytes);
        });
        receiver
    };
    let stdout = read_to_end(Box::new(child.stdout.take().expect("piped stdout")));
    let stderr = read_to_end(Box::new(child.stderr.take().expect("piped stderr")));
    let deadline = Instant::now() + RUN_LIMIT;
    let status = loop {
        if let Some(status) = child.try_wait().expect("wait for runmat") {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            let stdout = stdout.recv_timeout(PIPE_CLOSE_LIMIT).unwrap_or_default();
            let stderr = stderr.recv_timeout(PIPE_CLOSE_LIMIT).unwrap_or_default();
            panic!(
                "runmat did not exit within {RUN_LIMIT:?} and was killed. stdout: {} stderr: {}",
                String::from_utf8_lossy(&stdout),
                String::from_utf8_lossy(&stderr)
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let collect = |receiver: mpsc::Receiver<Vec<u8>>, stream: &str| {
        receiver.recv_timeout(PIPE_CLOSE_LIMIT).unwrap_or_else(|_| {
            panic!(
                "runmat exited with {status} but its {stream} stayed open for {PIPE_CLOSE_LIMIT:?}; \
                 a process it started still holds the pipe"
            )
        })
    };
    let stdout = collect(stdout, "stdout");
    let stderr = collect(stderr, "stderr");
    Output {
        status,
        stdout,
        stderr,
    }
}

#[test]
fn batch_local_supervisor_preserves_callable_outputs_and_failures() {
    let workspace = TempDir::new().expect("temporary workspace");
    let config = workspace.path().join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    let script = workspace.path().join("batch_results.m");
    fs::write(
        &script,
        r#"
assert(isempty(gcp('nocreate')));
assert(ischar(getAttachedFilesFolder()) && isempty(getAttachedFilesFolder()));
assert(ischar(getAttachedFilesFolder('data.csv')) && isempty(getAttachedFilesFolder('data.csv')));
c = parcluster('Processes');
assert(isempty(gcp('nocreate')));
assert(strcmp(c.Type,'local') && ~c.Modified && ~c.RequiresOnlineLicensing);
assert(c.NumWorkers >= 1 && c.NumThreads >= 1 && c.PreferredPoolNumWorkers == c.NumWorkers);
assert(any(strcmp(c.OperatingSystem,{'unix','windows'})) && strlength(c.Host) > 0);
assert(strlength(c.JobStorageLocation) > 0 && isempty(c.UserData));
j = batch(c,@plus,1,{2,3});
wait(j);
assert(strcmp(j.State,'finished'));
wait(j,'finished'); assert(wait(j,'finished',0));
for invalid_timeout = [-1 0.5 Inf]
  caught = false;
  try
    wait(j,'finished',invalid_timeout);
  catch err
    caught = strcmp(err.identifier,'RunMat:wait:InvalidTimeout');
  end
  assert(caught);
end
wait(j,'queued'); wait(j,'running');
assert(wait(j,'queued',0)); assert(wait(j,"running",0));
data = fetchOutputs(j);
assert(iscell(data)); assert(isequal(size(data),[1 1])); assert(data{1} == 5);
assert(isequal(data,fetchOutputs(j)));

j = batch('plus',1,{4,5},'Profile','Processes');
wait(j); data = fetchOutputs(j); assert(data{1} == 9);
j = batch("size",2,{[10 20 30]});
wait(j); data = fetchOutputs(j);
assert(isequal(size(data),[1 2])); assert(data{1} == 1); assert(data{2} == 3);
j = batch('named_result',1,{6},Profile="local");
wait(j); data = fetchOutputs(j); assert(data{1} == 17);
% A local function is reachable only through a handle made in its file.
caught = false;
try
  j = batch('local_only',1,{6});
catch err
  caught = strcmp(err.identifier,'RunMat:UndefinedFunction');
end
assert(caught);

j = batch(@size,2,{[10 20 30]});
wait(j); data = fetchOutputs(j);
assert(isequal(size(data),[1 2])); assert(data{1} == 1); assert(data{2} == 3);
j = batch(@disp,0,{'BATCH_ZERO_OUTPUT'});
wait(j); data = fetchOutputs(j); assert(iscell(data)); assert(isequal(size(data),[1 0]));
j = batch(@deal,1,{{7,9}});
wait(j); data = fetchOutputs(j); assert(iscell(data{1})); assert(data{1}{2} == 9);
j = batch(@argument_order,1,{1,2;3,4});
wait(j); data = fetchOutputs(j);
assert(isequal(data{1},[1 3 2 4]), 'Batch expands the argument cell in MATLAB linear order');

captured = 4;
j = batch(@() captured + 1,1,{});
captured = 100;
wait(j); data = fetchOutputs(j); assert(data{1} == 5);
j = batch(@job_identity,1,{});
wait(j); data = fetchOutputs(j); assert(data{1});

j = batch(@error,0,{'Cluster:Expected','expected worker failure'});
wait(j); assert(strcmp(j.State,'finished'));
caught = false;
try
  fetchOutputs(j);
catch err
  caught = strcmp(err.identifier,'Cluster:Expected');
end
assert(caught);
j = batch(@pause,0,{10});
assert(~wait(j,'finished',0));
caught = false;
try
  fetchOutputs(j);
catch err
  caught = strcmp(err.identifier,'RunMat:fetchOutputs:JobNotFinished');
end
assert(caught);
cancel(j); wait(j); assert(strcmp(j.State,'finished'));
assert(wait(j,'finished',0));
assert(isempty(gcp('nocreate')));
fprintf('BATCH_LIFECYCLE_OK\n');

function present = job_identity()
  present = ~isempty(getCurrentJob()) && ~isempty(getCurrentTask());
  cluster = getCurrentCluster();
  assert(strcmp(class(cluster),'parallel.cluster.Local'));
  assert(strcmp(cluster.Profile,'Processes'));
  caught = false;
  try
    getAttachedFilesFolder();
  catch err
    caught = strcmp(err.identifier,'RunMat:getAttachedFilesFolder:AttachmentRootUnavailable');
  end
  assert(caught);
end

function answer = local_only(value)
  answer = value;
end

function answer = argument_order(a,b,c,d)
  answer = [a b c d];
end
"#,
    )
    .expect("write batch script");
    fs::write(
        workspace.path().join("named_result.m"),
        "function answer = named_result(value)\n  answer = value + 11;\nend\n",
    )
    .expect("write path function");
    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "batch script failed. stdout: {stdout} stderr: {stderr}"
    );
    assert!(
        stdout.contains("BATCH_LIFECYCLE_OK"),
        "stdout: {stdout} stderr: {stderr}"
    );
}

#[test]
fn batch_runs_script_and_expression_jobs_on_the_ordinary_local_host() {
    let workspace = TempDir::new().expect("temporary workspace");
    let config = workspace.path().join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    fs::write(
        workspace.path().join("batch_script_body.m"),
        "scriptResult = scale * 3;\n",
    )
    .expect("write batch script body");
    let script = workspace.path().join("batch_script_jobs.m");
    fs::write(
        &script,
        format!(
            r#"
cd('{root}');
scale = 4;
j = batch('batch_script_body');
wait(j);
assert(strcmp(j.State,'finished'));
r = load(j);
assert(r.scriptResult == 12);
assert(r.scale == 4);
clear scriptResult;
load(j,'scriptResult');
assert(scriptResult == 12);
e = batch('exprResult = scale + 1;');
wait(e);
r = load(e);
assert(r.exprResult == 5);
w = batch(parcluster('Processes'),'exprResult = input * 2;','Workspace',struct('input',21));
wait(w);
r = load(w);
assert(r.exprResult == 42);
assert(~isfield(r,'scale'));
f = batch('error(''Batch:Expected'',''expected script failure'');');
try; wait(f); catch; end
caught = false;
try
  load(f);
catch err
  caught = strcmp(err.identifier,'Batch:Expected');
end
assert(caught);
setSchedulerMessageHandler(@disp);
dctSchedulerMessage(2,'CLIENT_SCHEDULER_%d',7);
m = batch('dctSchedulerMessage(1,''WORKER_SCHEDULER_%d'',8); messaged = 1;');
wait(m);
r = load(m);
assert(r.messaged == 1);
fprintf('BATCH_SCRIPT_OK\n');
"#,
            root = workspace.path().display()
        ),
    )
    .expect("write batch script");
    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("BATCH_SCRIPT_OK"),
        "batch Script jobs failed. stdout: {stdout} stderr: {stderr}"
    );
    // The client handler receives client messages only; a worker's
    // scheduler messages stay in that worker, as in MATLAB.
    assert!(stdout.contains("CLIENT_SCHEDULER_7"), "stdout: {stdout}");
    assert!(!stdout.contains("WORKER_SCHEDULER_8"), "stdout: {stdout}");
}

/// MATLAB R2026a `batch` options that shape the worker's folder,
/// environment and path, run end to end on local process workers.
#[test]
fn batch_script_options_set_worker_folder_environment_and_path() {
    let workspace = TempDir::new().expect("temporary workspace");
    // The canonical folder: on macOS the temporary folder is behind the /var -> /private/var
    // link, and the worker and `pwd` report the folder it resolves to.
    let root = &workspace
        .path()
        .canonicalize()
        .expect("canonical workspace");
    let config = root.join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    for folder in ["work", "extra", "client_lib"] {
        fs::create_dir_all(root.join(folder)).expect("create folder");
    }
    fs::write(root.join("work").join("data.txt"), "41").expect("write data");
    fs::write(
        root.join("extra").join("extra_helper.m"),
        "function y = extra_helper(x)\ny = x + 100;\nend\n",
    )
    .expect("write extra helper");
    fs::write(
        root.join("client_lib").join("client_helper.m"),
        "function y = client_helper(x)\ny = x * 10;\nend\n",
    )
    .expect("write client helper");
    let script = root.join("batch_script_options.m");
    fs::write(
        &script,
        format!(
            r#"
cd('{root}');
addpath(fullfile('{root}','client_lib'));
setenv('RM_BATCH_COPIED','copied-value');
% Default: the worker starts in the client's current folder.
j = batch('d = pwd; v = getenv(''RM_BATCH_COPIED'');');
wait(j); r = load(j);
assert(strcmp(r.d, pwd), r.d);
assert(strcmp(r.v, 'copied-value'));
% CurrentFolder (relative to the client folder), file reads and writes,
% cd inside the job, and the client's folder left unchanged.
j = batch('d = pwd; t = fileread(''data.txt''); fid = fopen(''out.txt'',''w''); fprintf(fid,''%d'',7); fclose(fid); cd(''..''); after = pwd;', ...
    'CurrentFolder','work','CaptureDiary',true,'AutoAttachFiles',false,'Pool',0,'SpmdEnabled',true);
wait(j); r = load(j);
assert(strcmp(r.d, fullfile('{root}','work')), r.d);
assert(strcmp(r.t, '41'));
assert(strcmp(r.after, '{root}'), r.after);
assert(strcmp(fileread(fullfile('work','out.txt')), '7'));
assert(strcmp(pwd, '{root}'));
% EnvironmentVariables: named client variables are copied; setenv in the
% job does not reach the client.
j = batch('v = getenv(''RM_BATCH_COPIED''); setenv(''RM_BATCH_WORKER_ONLY'',''1'');', ...
    'EnvironmentVariables',{{'RM_BATCH_COPIED','RM_BATCH_UNSET_NAME'}});
wait(j); r = load(j);
assert(strcmp(r.v, 'copied-value'));
assert(isempty(getenv('RM_BATCH_WORKER_ONLY')));
% AdditionalPaths and AutoAddClientPath shape the worker's path.
j = batch('e = exist(''extra_helper''); c = exist(''client_helper'');', ...
    'AdditionalPaths',fullfile('{root}','extra'));
wait(j); r = load(j);
assert(r.e == 2 && r.c == 2);
j = batch('e = exist(''extra_helper''); c = exist(''client_helper'');', ...
    'AdditionalPaths',{{fullfile('{root}','extra')}},'AutoAddClientPath',false);
wait(j); r = load(j);
assert(r.e == 2 && r.c == 0);
caught = '';
try; jj = batch('x = 1;','CurrentFolder',3); catch err; caught = err.identifier; end
assert(strcmp(caught,'RunMat:batch:InvalidCurrentFolder'), caught);
caught = '';
try; jj = batch('x = 1;','EnvironmentVariables',5); catch err; caught = err.identifier; end
assert(strcmp(caught,'RunMat:batch:InvalidEnvironmentVariables'), caught);
caught = '';
try; jj = batch('x = 1;','AutoAddClientPath','yes'); catch err; caught = err.identifier; end
assert(strcmp(caught,'RunMat:batch:InvalidAutoAddClientPath'), caught);
caught = '';
try; jj = batch('x = 1;','Pool',-1); catch err; caught = err.identifier; end
assert(strcmp(caught,'RunMat:batch:InvalidPool'), caught);
caught = '';
try; jj = batch('x = 1;','CaptureDiary',2); catch err; caught = err.identifier; end
assert(strcmp(caught,'RunMat:batch:InvalidOption'), caught);
caught = '';
try; jj = batch('x = 1;','NoSuchOption',1); catch err; caught = err.identifier; end
assert(strcmp(caught,'RunMat:batch:UnsupportedSignature'), caught);
% A missing CurrentFolder fails the job on the worker.
j = batch('x = 1;','CurrentFolder',fullfile('{root}','missing'));
try; wait(j); catch; end
caught = '';
try; load(j); catch err; caught = err.identifier; end
assert(~isempty(caught));
fprintf('BATCH_OPTIONS_OK\n');
"#,
            root = root.display()
        ),
    )
    .expect("write batch options script");
    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("BATCH_OPTIONS_OK"),
        "batch options failed. stdout: {stdout} stderr: {stderr}"
    );
}

/// A Script job calls the user functions it names, found on the job's path
/// (the job's folder, AdditionalPaths and the client path).
#[test]
fn batch_script_jobs_call_user_functions_from_the_job_path() {
    let workspace = TempDir::new().expect("temporary workspace");
    let root = workspace.path();
    let config = root.join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    for folder in ["work", "extra", "client_lib"] {
        fs::create_dir_all(root.join(folder)).expect("create folder");
    }
    let helpers = [
        (
            "folder_helper.m",
            "function y = folder_helper(x)\ny = x + 8;\nend\n",
        ),
        (
            "helper_script_body.m",
            "s = folder_helper(1) + extra_helper(2);\n",
        ),
    ];
    for (name, text) in helpers {
        fs::write(root.join(name), text).expect("write helper");
    }
    fs::write(
        root.join("extra").join("extra_helper.m"),
        "function y = extra_helper(x)\ny = x + 100;\nend\n",
    )
    .expect("write extra helper");
    fs::write(
        root.join("client_lib").join("client_helper.m"),
        "function y = client_helper(x)\ny = x * 10;\nend\n",
    )
    .expect("write client helper");
    fs::write(
        root.join("work").join("work_helper.m"),
        "function y = work_helper(x)\ny = x - 1;\nend\n",
    )
    .expect("write work helper");
    let script = root.join("batch_user_functions.m");
    fs::write(
        &script,
        format!(
            r#"
cd('{root}');
addpath(fullfile('{root}','client_lib'));
% Client folder, a helper the worker has never seen.
j = batch('a = folder_helper(1);');
wait(j); r = load(j);
assert(r.a == 9, num2str(r.a));
% Client path, and a helper the client already called.
c0 = client_helper(1);
j = batch('b = client_helper(2) + client_helper(3);');
wait(j); r = load(j);
assert(r.b == 50);
% AdditionalPaths.
j = batch('e = extra_helper(1);','AdditionalPaths',fullfile('{root}','extra'));
wait(j); r = load(j);
assert(r.e == 101);
% CurrentFolder holds the helper.
j = batch('w = work_helper(5);','CurrentFolder','work');
wait(j); r = load(j);
assert(r.w == 4);
% A script file calling helpers, and a helper in an anonymous function.
j = batch('helper_script_body','AdditionalPaths',{{fullfile('{root}','extra')}});
wait(j); r = load(j);
assert(r.s == 111, num2str(r.s));
j = batch('f = @(x) folder_helper(x); g = f(0);');
wait(j); r = load(j);
assert(r.g == 8);
fprintf('BATCH_USER_FUNCTIONS_OK\n');
"#,
            root = root.display()
        ),
    )
    .expect("write batch user-function script");
    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("BATCH_USER_FUNCTIONS_OK"),
        "batch user functions failed. stdout: {stdout} stderr: {stderr}"
    );
}

/// A helper that calls another user function (and one that calls a local
/// function in its own file) runs in Script and Function jobs.
#[test]
fn batch_jobs_call_nested_user_functions() {
    let workspace = TempDir::new().expect("temporary workspace");
    let root = workspace.path();
    let config = root.join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    let files = [
        ("leaf_fn.m", "function y = leaf_fn(x)\ny = x * 2;\nend\n"),
        (
            "mid_fn.m",
            "function y = mid_fn(x)\ny = leaf_fn(x) + 1;\nend\n",
        ),
        (
            "top_fn.m",
            "function y = top_fn(x)\ny = mid_fn(x) + leaf_fn(x) + sub_fn(x);\nend\nfunction y = sub_fn(x)\ny = leaf_fn(x) * 100;\nend\n",
        ),
    ];
    for (name, text) in files {
        fs::write(root.join(name), text).expect("write helper");
    }
    let script = root.join("batch_nested_functions.m");
    fs::write(
        &script,
        format!(
            r#"
cd('{root}');
j = batch('a = mid_fn(3);');
wait(j); r = load(j);
assert(r.a == 7, num2str(r.a));
j = batch(@mid_fn, 1, {{3}});
wait(j); o = fetchOutputs(j);
assert(o{{1}} == 7);
j = batch('t = top_fn(1);');
wait(j); r = load(j);
assert(r.t == 3 + 2 + 200, num2str(r.t));
j = batch(@top_fn, 1, {{1}});
wait(j); o = fetchOutputs(j);
assert(o{{1}} == 205);
% The client has already called the helpers.
c = top_fn(2);
j = batch(@top_fn, 1, {{2}});
wait(j); o = fetchOutputs(j);
assert(o{{1}} == c);
% Pool 0 (the default) runs the job on one worker.
j = batch('z = mid_fn(1);', 'Pool', 0);
wait(j); r = load(j);
assert(r.z == 3);
j = batch(@mid_fn, 1, {{1}}, 'Pool', [0 0]);
wait(j); o = fetchOutputs(j);
assert(o{{1}} == 3);
fprintf('BATCH_NESTED_OK\n');
"#,
            root = root.display()
        ),
    )
    .expect("write nested script");
    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("BATCH_NESTED_OK"),
        "nested batch helpers failed. stdout: {stdout} stderr: {stderr}"
    );
}

/// A batch Script resolves its user functions on the job's path: the job's
/// CurrentFolder first, then AdditionalPaths, then the client path. A
/// function the client session has already loaded does not take precedence.
#[test]
fn batch_script_jobs_resolve_functions_on_the_job_path() {
    let workspace = TempDir::new().expect("temporary workspace");
    let root = workspace.path();
    let config = root.join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    for (folder, value) in [("", 1), ("jobdir", 2)] {
        let dir = root.join(folder);
        fs::create_dir_all(&dir).expect("create folder");
        fs::write(
            dir.join("shadow_fn.m"),
            format!("function y = shadow_fn()\ny = {value};\nend\n"),
        )
        .expect("write shadow_fn");
    }
    for (folder, value) in [("clientlib", 10), ("joblib", 20)] {
        let dir = root.join(folder);
        fs::create_dir_all(&dir).expect("create folder");
        fs::write(
            dir.join("path_fn.m"),
            format!("function y = path_fn()\ny = {value};\nend\n"),
        )
        .expect("write path_fn");
    }
    let script = root.join("batch_job_path.m");
    fs::write(
        &script,
        format!(
            r#"
cd('{root}');
jobdir = fullfile('{root}', 'jobdir');
% CurrentFolder is searched before the client's folder.
j = batch('s = shadow_fn();', 'CurrentFolder', jobdir);
wait(j); r = load(j);
assert(r.s == 2, num2str(r.s));
% Without CurrentFolder the job starts in the client's folder.
j = batch('s = shadow_fn();');
wait(j); r = load(j);
assert(r.s == 1, num2str(r.s));
% A function the client has loaded does not replace the job's copy.
assert(shadow_fn() == 1);
j = batch('s = shadow_fn();', 'CurrentFolder', jobdir);
wait(j); r = load(j);
assert(r.s == 2, num2str(r.s));
% AdditionalPaths precede the client path.
addpath(fullfile('{root}', 'clientlib'));
assert(path_fn() == 10);
j = batch('p = path_fn();', 'AdditionalPaths', fullfile('{root}', 'joblib'));
wait(j); r = load(j);
assert(r.p == 20, num2str(r.p));
% With the client path only, the client's copy resolves.
j = batch('p = path_fn();');
wait(j); r = load(j);
assert(r.p == 10, num2str(r.p));
fprintf('BATCH_JOB_PATH_OK\n');
"#,
            root = root.display()
        ),
    )
    .expect("write job path script");
    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("BATCH_JOB_PATH_OK"),
        "batch job path lookup failed. stdout: {stdout} stderr: {stderr}"
    );
}

/// The documented call forms of maxNumCompThreads, canUseGPU,
/// gpuDeviceCount and getCurrentCluster on the client.
#[test]
fn client_thread_gpu_and_cluster_queries_follow_their_documented_forms() {
    let workspace = TempDir::new().expect("temporary workspace");
    let config = workspace.path().join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    let script = workspace.path().join("client_queries.m");
    fs::write(
        &script,
        r#"
function expect_error(f, identifier)
  caught = false;
  try
    f();
  catch err
    caught = strcmp(err.identifier, identifier);
    if ~caught, disp(err.identifier); end
  end
  assert(caught, identifier);
end
n = maxNumCompThreads;
assert(isnumeric(n) && isscalar(n) && n >= 1 && n == round(n));
last = maxNumCompThreads(1);
assert(last == n && maxNumCompThreads == 1);
last = maxNumCompThreads('automatic');
assert(last == 1 && maxNumCompThreads == n);
last = maxNumCompThreads("automatic");
assert(last == n);
expect_error(@() maxNumCompThreads(0), 'RunMat:maxNumCompThreads:InvalidInput');
expect_error(@() maxNumCompThreads(1.5), 'RunMat:maxNumCompThreads:InvalidInput');
expect_error(@() maxNumCompThreads('fast'), 'RunMat:maxNumCompThreads:InvalidInput');
expect_error(@() maxNumCompThreads(1, 2), 'RunMat:maxNumCompThreads:InvalidInput');
tf = canUseGPU;
assert(islogical(tf) && isscalar(tf));
assert(canUseGPU() == tf);
expect_error(@() canUseGPU(1), 'RunMat:canUseGPU:InvalidArgument');
total = gpuDeviceCount;
assert(isnumeric(total) && isscalar(total) && total >= 0);
assert(gpuDeviceCount("all") == total);
supported = gpuDeviceCount('supported');
available = gpuDeviceCount("available");
assert(supported <= total && available <= total);
[count, indices] = gpuDeviceCount;
assert(count == total && numel(indices) == count);
[count, indices] = gpuDeviceCount('available');
assert(count == available && numel(indices) == available);
expect_error(@() gpuDeviceCount('some'), 'RunMat:gpuDeviceCount:Inventory');
expect_error(@() gpuDeviceCount('all', 1), 'RunMat:gpuDeviceCount:Inventory');
c = getCurrentCluster;
assert(isa(c, 'double') && isempty(c));
expect_error(@() getCurrentCluster(1), 'RunMat:parallel:TooManyInputs');
fprintf('CLIENT_QUERIES_OK\n');
"#,
    )
    .expect("write client query script");
    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("CLIENT_QUERIES_OK"),
        "client queries failed. stdout: {stdout} stderr: {stderr}"
    );
}

/// pctconfig forms from the R2026a reference: query, name-value pairs in
/// every `set` form, Name=Value syntax, invalid values that change nothing,
/// and a worker session with its own settings.
#[test]
fn pctconfig_queries_and_sets_session_listener_settings() {
    let workspace = TempDir::new().expect("temporary workspace");
    let config = workspace.path().join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    let script = workspace.path().join("pctconfig_forms.m");
    fs::write(
        &script,
        r#"
function expect_error(f, identifier)
  caught = false;
  try
    f();
  catch err
    caught = strcmp(err.identifier, identifier);
    if ~caught, disp(err.identifier); end
  end
  assert(caught, identifier);
end
config = pctconfig();
assert(isstruct(config) && isscalar(config));
assert(isequal(fieldnames(config), {'portrange'; 'hostname'}));
assert(isequal(config.portrange, 0), 'a new session uses ephemeral ports');
assert(ischar(config.hostname) && ~isempty(config.hostname));
default_host = config.hostname;
pctconfig('hostname', 'fdm4', 'portrange', [21000 22000]);
config = pctconfig();
assert(strcmp(config.hostname, 'fdm4'));
assert(isequal(config.portrange, [21000 22000]) && isa(config.portrange, 'double'));
config = pctconfig('hostname', 'desktop24.subnet6.companydomain.com');
assert(strcmp(config.hostname, 'desktop24.subnet6.companydomain.com'));
assert(isequal(config.portrange, [21000 22000]));
config = pctconfig(portrange=[27370 28370]);
assert(isequal(config.portrange, [27370 28370]));
config = pctconfig(struct('portrange', [21000; 21010], 'hostname', "fdm5"));
assert(isequal(config.portrange, [21000 21010]) && strcmp(config.hostname, 'fdm5'));
config = pctconfig({'HostName', 'PortRange'}, {'10.0.0.2', 0});
assert(strcmp(config.hostname, '10.0.0.2') && isequal(config.portrange, 0));
config = pctconfig("portrange", int32([5000 5000]));
assert(isequal(config.portrange, [5000 5000]));
expect_error(@() pctconfig('portrange', [22000 21000]), 'RunMat:pctconfig:InvalidPortRange');
expect_error(@() pctconfig('portrange', [0 10]), 'RunMat:pctconfig:InvalidPortRange');
expect_error(@() pctconfig('portrange', [1 70000]), 'RunMat:pctconfig:InvalidPortRange');
expect_error(@() pctconfig('portrange', [1.5 10]), 'RunMat:pctconfig:InvalidPortRange');
expect_error(@() pctconfig('portrange', 1), 'RunMat:pctconfig:InvalidPortRange');
expect_error(@() pctconfig('portrange', 'all'), 'RunMat:pctconfig:InvalidPortRange');
expect_error(@() pctconfig('hostname', 'bad host'), 'RunMat:pctconfig:InvalidHostname');
expect_error(@() pctconfig('hostname', 42), 'RunMat:pctconfig:InvalidHostname');
expect_error(@() pctconfig('poolstarttimeout', 10), 'RunMat:pctconfig:UnknownProperty');
expect_error(@() pctconfig('hostname'), 'RunMat:pctconfig:InvalidOptions');
expect_error(@() pctconfig(42, 1), 'RunMat:pctconfig:InvalidOptions');
% One invalid value leaves every setting unchanged.
expect_error(@() pctconfig('hostname', 'other', 'portrange', [3 2]), 'RunMat:pctconfig:InvalidPortRange');
config = pctconfig();
assert(strcmp(config.hostname, '10.0.0.2') && isequal(config.portrange, [5000 5000]));
% A worker session has its own settings, as with pctconfig in taskStartup.
job = batch(@() pctconfig('portrange', [27350 27424]), 1, {});
wait(job);
out = fetchOutputs(job);
assert(isequal(out{1}.portrange, [27350 27424]));
assert(strcmp(out{1}.hostname, default_host));
config = pctconfig();
assert(isequal(config.portrange, [5000 5000]), 'the worker setting stays on the worker');
fprintf('PCTCONFIG_OK\n');
"#,
    )
    .expect("write pctconfig script");
    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("PCTCONFIG_OK"),
        "pctconfig forms failed. stdout: {stdout} stderr: {stderr}"
    );
}

/// Function jobs take CurrentFolder, EnvironmentVariables, AdditionalPaths
/// and AutoAddClientPath, and diary(job) shows a job's Command Window
/// output from its console journal unless CaptureDiary is false.
#[test]
fn batch_function_job_options_and_job_diary() {
    let workspace = TempDir::new().expect("temporary workspace");
    // The canonical folder: on macOS the temporary folder is behind the /var -> /private/var
    // link, and the worker and `pwd` report the folder it resolves to.
    let root = &workspace
        .path()
        .canonicalize()
        .expect("canonical workspace");
    let config = root.join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    for folder in ["work", "extra"] {
        fs::create_dir_all(root.join(folder)).expect("create folder");
    }
    fs::write(root.join("work").join("data.txt"), "41").expect("write data");
    fs::write(
        root.join("extra").join("extra_helper.m"),
        "function y = extra_helper(x)\ny = x + 100;\nend\n",
    )
    .expect("write extra helper");
    fs::write(
        root.join("job_probe.m"),
        "function [d, t, v, e] = job_probe()\nd = pwd;\nt = fileread('data.txt');\nv = getenv('RM_BATCH_FN');\ne = exist('extra_helper');\nend\n",
    )
    .expect("write probe");
    fs::write(
        root.join("chatty.m"),
        "function y = chatty(x)\nfprintf('chatty says %d\\n', x);\ndisp('second line');\ny = x;\nend\n",
    )
    .expect("write chatty");
    let script = root.join("batch_function_options.m");
    fs::write(
        &script,
        format!(
            r#"
cd('{root}');
setenv('RM_BATCH_FN','fn-value');
j = batch(@job_probe,4,{{}},'CurrentFolder','work','EnvironmentVariables',{{'RM_BATCH_FN'}}, ...
    'AdditionalPaths',fullfile('{root}','extra'));
wait(j); o = fetchOutputs(j);
assert(strcmp(o{{1}}, fullfile('{root}','work')), o{{1}});
assert(strcmp(o{{2}}, '41'));
assert(strcmp(o{{3}}, 'fn-value'));
assert(o{{4}} == 2);
assert(strcmp(pwd, '{root}'));
j = batch(@job_probe,4,{{}},'CurrentFolder','work','AutoAddClientPath',false);
wait(j); o = fetchOutputs(j);
assert(o{{4}} == 0);
caught = '';
try; jj = batch(@job_probe,4,{{}},'Workspace',struct()); catch err; caught = err.identifier; end
assert(strcmp(caught,'RunMat:batch:UnsupportedSignature'), caught);
% diary(job) for Function and Script jobs, and diary(job, filename).
j = batch(@chatty,1,{{7}});
wait(j);
text = evalc('diary(j)');
assert(contains(text,'chatty says 7') && contains(text,'second line'), text);
diary(j, 'job_diary.txt');
assert(contains(fileread('job_diary.txt'),'chatty says 7'));
s = batch('fprintf(''script line %d\n'', 3);');
wait(s);
assert(contains(evalc('diary(s)'),'script line 3'));
q = batch('fprintf(''quiet\n'');','CaptureDiary',false);
wait(q);
assert(~contains(evalc('diary(q)'),'quiet'));
fprintf('BATCH_FUNCTION_OPTIONS_OK\n');
"#,
            root = root.display()
        ),
    )
    .expect("write batch function options script");
    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("BATCH_FUNCTION_OPTIONS_OK"),
        "batch function options failed. stdout: {stdout} stderr: {stderr}"
    );
}

/// `Pool`: the job's worker opens a pool of the requested size, as large as
/// possible in a `[min max]` range. A Script job's parfor (calling a helper
/// file), spmd and parfeval run on it; a Function job's parfeval does. A
/// parfor inside a function file fails on the client too (its region is not
/// in the caller's selected program), so Function jobs do not test it here.
/// parfor in a function file's primary function and in one of its local
/// functions: `pool_fn(k)` returns `[3*k*(k+1)/2, NumWorkers]`.
const POOL_FN_WITH_PARFOR: &str = "function [t, n] = pool_fn(k)\nt = 0;\nparfor i = 1:k\n    u = pool_helper(i);\n    t = t + u;\nend\nt = t + local_par(k);\np = gcp('nocreate');\nn = p.NumWorkers;\nend\n\nfunction s = local_par(k)\ns = 0;\nparfor i = 1:k\n    s = s + i;\nend\nend\n";

#[test]
fn parfor_inside_function_files_runs_in_the_callee_unit() {
    let workspace = TempDir::new().expect("temporary workspace");
    let root = workspace.path();
    let config = root.join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    fs::write(
        root.join("pool_helper.m"),
        "function y = pool_helper(x)\ny = x * 2;\nend\n",
    )
    .expect("write helper");
    fs::write(root.join("pool_fn.m"), POOL_FN_WITH_PARFOR).expect("write pool_fn");
    // A second file function whose parfor calls into pool_fn: two units deep.
    fs::write(
        root.join("outer_fn.m"),
        "function r = outer_fn(k)\nr = zeros(1,k);\nparfor i = 1:k\n    r(i) = i;\nend\n[a, ~] = pool_fn(k);\nr = sum(r) + a;\nend\n",
    )
    .expect("write outer_fn");
    let script = root.join("client_parfor_in_functions.m");
    fs::write(
        &script,
        format!(
            r#"
cd('{root}');
pool = parpool(2);
% Client: parfor inside a function file and inside its local function.
[a, b] = pool_fn(3);
assert(a == 18 && b == 2, sprintf('client pool_fn: %d %d', a, b));
% A file function whose parfor sits next to a call into another file.
r = outer_fn(4);
assert(r == 40, sprintf('client outer_fn: %d', r));
% A local function of this script holding a parfor.
assert(script_local_par(5) == 15);
% Client session handles: a future, a Composite and a cluster object.
f = parfeval(@plus, 1, 1, 2);
assert(fetchOutputs(f) == 3);
spmd
    v = spmdIndex;
end
% A Composite has one entry per pool worker.
assert(numel(v) == 2 && isequal(size(v), [1 2]) && v{{end}} == 2, 'Composite numel/end');
cl = parcluster();
kept = 3;
delete(pool);
% Script job: the same calls inside the job's code. The job copies the
% client workspace except session handles (pool, future, Composite, cluster),
% as MATLAB copies it except job and task objects.
j = batch(['[a, b] = pool_fn(3); r = outer_fn(4); k = 7 + kept;' ...
    'seen = [exist(''pool'',''var'') exist(''f'',''var'') exist(''v'',''var'') exist(''cl'',''var'')];'],'Pool',2);
wait(j); s = load(j);
assert(s.a == 18 && s.b == 2 && s.r == 40, 'script job');
assert(s.k == 10 && isequal(s.seen, [0 0 0 0]), 'script job workspace copy');
% An explicit Workspace struct drops the same handles and copies the rest.
j = batch('w = exist(''f'',''var'') + exist(''n'',''var'');','Workspace',struct('f',f,'n',3,'p',pool));
wait(j); s = load(j);
assert(s.w == 1 && ~isfield(s,'f') && ~isfield(s,'p') && s.n == 3, 'explicit workspace');
fprintf('PARFOR_IN_FUNCTIONS_OK\n');

function s = script_local_par(k)
s = 0;
parfor i = 1:k
    s = s + i;
end
end
"#,
            root = root.display()
        ),
    )
    .expect("write client script");
    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("PARFOR_IN_FUNCTIONS_OK"),
        "parfor in function files failed. stdout: {stdout} stderr: {stderr}"
    );
}

#[test]
fn batch_jobs_open_their_pool_for_parfor_spmd_and_parfeval() {
    let workspace = TempDir::new().expect("temporary workspace");
    let root = workspace.path();
    let config = root.join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    let files = [
        (
            "pool_helper.m",
            "function y = pool_helper(x)\ny = x * 2;\nend\n",
        ),
        (
            "pool_body.m",
            "p = gcp('nocreate');\nn = p.NumWorkers;\ns = 0;\nparfor i = 1:8\n    s = s + pool_helper(i);\nend\ny = zeros(1,4);\nparfor i = 1:4\n    y(i) = pool_helper(i);\nend\nys = sum(y);\nf = parfeval(@pool_helper, 1, 21);\nq = fetchOutputs(f);\nspmd\n    v = spmdIndex;\nend\nm = v{n};\nhasC = exist('c','var');\n",
        ),
        (
            "pool_fn.m",
            POOL_FN_WITH_PARFOR,
        ),
    ];
    for (name, text) in files {
        fs::write(root.join(name), text).expect("write pool file");
    }
    let script = root.join("batch_pool_forms.m");
    fs::write(
        &script,
        format!(
            r#"
cd('{root}');
c = parcluster();
assert(c.NumWorkers >= 4, 'the pool test needs four local workers');
% Script jobs: each documented Pool form gives the job a pool of that size.
pools = {{2, [1 3], int8(2), uint16([1 2]), [0 2], single(3)}};
sizes = [2 3 2 2 2 3];
for k = 1:numel(pools)
    pk = pools{{k}};
    j = batch('pool_body','Pool',pk);
    wait(j); r = load(j);
    assert(r.n == sizes(k), sprintf('form %d: %d workers', k, r.n));
    assert(r.s == 72 && r.ys == 20 && r.q == 42 && r.m == sizes(k), sprintf('form %d', k));
    % The job's own pool, future and Composite stay on the worker, and the
    % client's cluster object stays on the client.
    assert(r.hasC == 0 && ~isfield(r,'p') && ~isfield(r,'f') && ~isfield(r,'v'), sprintf('form %d handles', k));
end
% Pool 0 runs the job on one worker, with no pool; parfor runs serially.
j = batch(sprintf('e = isempty(gcp(''nocreate''));\ns = 0;\nparfor i = 1:4\n    s = s + i;\nend'),'Pool',0);
wait(j); r = load(j);
assert(r.e && r.s == 10);
% Expression job with a pool.
j = batch('x = pool_helper(5); p = gcp(''nocreate''); n = p.NumWorkers;','Pool',2);
wait(j); r = load(j);
assert(r.x == 10 && r.n == 2);
% Function jobs: handle and name, scalar and range.
% pool_fn runs parfor in its own body and in a local function of its file.
j = batch(@pool_fn,2,{{4}},'Pool',2);
wait(j); o = fetchOutputs(j); t = o{{1}}; n = o{{2}};
assert(t == 30 && n == 2, num2str(t));
j = batch('pool_fn',2,{{3}},'Pool',[1 3]);
wait(j); o = fetchOutputs(j); t = o{{1}}; n = o{{2}};
assert(t == 18 && n == 3, num2str(t));
fprintf('BATCH_POOL_OK\n');
"#,
            root = root.display()
        ),
    )
    .expect("write batch pool script");
    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("BATCH_POOL_OK"),
        "batch pool forms failed. stdout: {stdout} stderr: {stderr}"
    );
}

#[test]
fn parallel_executor_calls_take_member_and_list_arguments() {
    let workspace = TempDir::new().expect("temporary workspace");
    let root = workspace.path();
    let config = root.join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    let script = root.join("member_arguments.m");
    fs::write(
        &script,
        format!(
            r#"
cd('{root}');
c = parcluster();
s.n = 1; s.two = 2; s.mode = 'nocreate';
% batch: output count, inputs and Pool from member accesses.
j = batch(@plus, s.n, {{c.NumWorkers, 2}});
wait(j); o = fetchOutputs(j);
assert(o{{1}} == c.NumWorkers + 2, 'batch member output count');
j = batch(@plus, 1, {{1, 2}}, 'Pool', s.n);
wait(j); o = fetchOutputs(j);
assert(o{{1}} == 3, 'batch member Pool');
try
    batch(@plus, 1, {{2, 3}}, 'Pool', c.NumWorkers);
    error('expected the N+1 rule to refuse the pool');
catch err
    assert(strcmp(err.identifier, 'RunMat:batch:InsufficientWorkers'), err.identifier);
end
% batch options from a comma-separated list.
opts = {{'Pool', 1}};
j = batch(@plus, 1, {{4, 5}}, opts{{:}});
wait(j); o = fetchOutputs(j);
assert(o{{1}} == 9, 'batch list options');
% parpool and gcp with member arguments.
pool = parpool(s.two);
assert(pool.NumWorkers == 2);
p = gcp(s.mode);
assert(p.NumWorkers == 2);
% parfeval: member inputs and output count; fetchOutputs/fetchNext from members.
f = parfeval(@plus, s.n, c.NumWorkers, 2);
assert(fetchOutputs(f) == c.NumWorkers + 2);
h.f = parfeval(pool, @plus, 1, 3, s.two);
assert(fetchOutputs(h.f) == 5);
h.g = parfeval(@plus, 1, 6, 1);
[k, v] = fetchNext(h.g);
assert(k == 1 && v == 7);
args = {{parfeval(@plus, 1, 1, 1), s.two * 30}};
[k, v] = fetchNext(args{{:}});
assert(k == 1 && v == 2);
delete(pool);
% pools{{k}} passed straight to batch inside a for loop.
pools = {{1, [1 2]}};
for k = 1:numel(pools)
    j = batch(@plus, 1, {{k, 1}}, 'Pool', pools{{k}});
    wait(j); o = fetchOutputs(j);
    assert(o{{1}} == k + 1, sprintf('loop form %d', k));
end
fprintf('MEMBER_ARGUMENTS_OK\n');
"#,
            root = root.display()
        ),
    )
    .expect("write member argument script");
    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("MEMBER_ARGUMENTS_OK"),
        "member arguments failed. stdout: {stdout} stderr: {stderr}"
    );
}

#[test]
fn batch_rejects_unsupported_forms_before_submitting_work() {
    let workspace = TempDir::new().expect("temporary workspace");
    let config = workspace.path().join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    for (index, (source, identifier)) in [
        ("batch('x = 1;','Pool',-1);", "RunMat:batch:InvalidPool"),
        ("batch('x = 1;','Pool',[3 2]);", "RunMat:batch:InvalidPool"),
        ("batch('x = 1;','Pool',1.5);", "RunMat:batch:InvalidPool"),
        ("batch('x = 1;','Pool',2001);", "RunMat:batch:InvalidPool"),
        (
            "c = parcluster(); n = c.NumWorkers; batch(@plus,1,{2,3},'Pool',n);",
            "RunMat:batch:InsufficientWorkers",
        ),
        (
            "batch(@plus,1,{2,3},'Profile');",
            "RunMat:batch:UnsupportedSignature",
        ),
        (
            "batch(@plus,1,{2,3},'Profile',3);",
            "RunMat:batch:InvalidProfile",
        ),
        (
            "batch(@plus,1,{2,3},'Profile','');",
            "RunMat:batch:InvalidProfile",
        ),
        (
            "batch(parcluster(),@plus,1,{2,3},'Profile','Processes');",
            "RunMat:batch:UnsupportedSignature",
        ),
        ("batch(@plus,1,[2 3]);", "RunMat:batch:InvalidArguments"),
        ("batch(@plus,'1',{2,3});", "InvalidOutputCount"),
        (
            "batch(['plus';'size'],1,{2,3});",
            "RunMat:InvalidParallelCallable",
        ),
        (
            "batch([\"plus\",\"size\"],1,{2,3});",
            "RunMat:InvalidParallelCallable",
        ),
        ("batch('',1,{});", "RunMat:InvalidParallelCallable"),
        ("batch('@plus',1,{2,3});", "RunMat:InvalidParallelCallable"),
        ("batch('x = 1',1,{});", "RunMat:UndefinedFunction"),
        (
            "batch('not_a_selected_batch_function',1,{});",
            "RunMat:UndefinedFunction",
        ),
        (
            "parcluster('UnsavedProfile');",
            "RunMat:parcluster:UnsupportedProfile",
        ),
        (
            "batch(@plus,1,{2,3},'Profile','UnsavedProfile');",
            "RunMat:parcluster:UnsupportedProfile",
        ),
        (
            "parcluster('remote:');",
            "RunMat:parcluster:UnsupportedProfile",
        ),
        (
            "parcluster('Processes',2);",
            "RunMat:parcluster:InvalidInput",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let script = workspace.path().join(format!("invalid_batch_{index}.m"));
        fs::write(&script, source).expect("write invalid batch script");
        let output = run_script(&script, &config);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{source} unexpectedly succeeded");
        assert!(stderr.contains(identifier), "{source}: {stderr}");
    }
}

#[test]
#[ignore = "requires coordinator-scheduled authenticated project and pre-provisioned RUNMAT_CLUSTER_TEST_NAME"]
fn batch_uses_the_normal_authenticated_remote_scheduler_and_result_authority() {
    let cluster = std::env::var("RUNMAT_CLUSTER_TEST_NAME").expect("explicit remote test cluster");
    assert!(
        !cluster.is_empty()
            && cluster.len() <= 256
            && cluster
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_')),
        "the remote witness accepts a bounded simple cluster name"
    );
    let workspace = TempDir::new().expect("temporary project");
    let config = workspace.path().join("runmat.toml");
    fs::write(&config, "[package]\nname = 'remote-batch-witness'\n[sources]\nroots = ['src']\n[runtime.accelerate]\nenabled = false\nprovider = 'inprocess'\n")
        .expect("write frozen project manifest");
    fs::create_dir(workspace.path().join("src")).expect("source directory");
    let script = workspace.path().join("src/main.m");
    fs::write(
        &script,
        format!(
            r#"
c = parcluster('remote:{cluster}');
offset = 4;
j = batch(c,@(x) x + offset,1,{{3}});
wait(j); data = fetchOutputs(j);
assert(data{{1}} == 7); assert(isequal(data,fetchOutputs(j)));
assert(strlength(j.RunID) > 0); assert(strcmp(j.State,'finished'));
j = batch(c,@size,2,{{[1 2 3]}});
wait(j); data = fetchOutputs(j); assert(isequal(size(data),[1 2]));
assert(data{{1}} == 1); assert(data{{2}} == 3);
j = batch('plus',1,{{8,9}},'Profile','remote:{cluster}');
wait(j); data = fetchOutputs(j); assert(data{{1}} == 17);
j = batch(c,@error,0,{{'Cluster:RemoteWitness','original remote failure'}});
wait(j); caught = false;
try
  fetchOutputs(j);
catch err
  caught = strcmp(err.identifier,'Cluster:RemoteWitness');
end
assert(caught); assert(strcmp(j.State,'finished'));
j = batch(c,@pause,0,{{30}}); cancel(j); wait(j);
assert(strcmp(j.State,'finished'));
assert(isempty(gcp('nocreate')));
fprintf('REMOTE_BATCH_LIFECYCLE_OK\n');
"#
        ),
    )
    .expect("write remote batch witness");
    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "remote batch failed. stdout: {stdout} stderr: {stderr}"
    );
    assert!(
        stdout.contains("REMOTE_BATCH_LIFECYCLE_OK"),
        "stdout: {stdout} stderr: {stderr}"
    );
}

#[test]
fn parfor_executes_in_process_workers_and_assembles_results() {
    let workspace = TempDir::new().expect("temporary workspace");
    let config = workspace.path().join("runmat.toml");
    fs::write(
        &config,
        r#"
[runtime.accelerate]
enabled = false
provider = "inprocess"
"#,
    )
    .expect("write test configuration");
    let script = workspace.path().join("parallel_results.m");
    fs::write(
        &script,
        r#"
values = zeros(1, 8);
task_seen = zeros(1, 8);
worker_seen = zeros(1, 8);
cluster_seen = zeros(1, 8);
total = 0;
pool = parpool(2);
parfor (index = 1:8, 2)
  values(index) = index * 2;
  task = getCurrentTask();
  worker = getCurrentWorker();
  cluster = getCurrentCluster();
  task_seen(index) = task.ID == task.ID;
  worker_seen(index) = worker.ID == worker.ID;
  cluster_seen(index) = ~isempty(cluster) && strcmp(cluster.Profile,'Processes');
  total = total + index;
end
driver_job_empty = isempty(getCurrentJob());
assert(isempty(getCurrentCluster()));
offset = 1;
shifted = zeros(1, 9);
parfor index = 1:8
  shifted(index + offset) = index;
end
serial = zeros(1, 4);
parfor (index = 1:4, 0)
  serial(index) = index;
end
rng(41);
parallel_random = zeros(1, 8);
parfor (index = 1:8, 2)
  parallel_random(index) = rand();
end
rng(41);
serial_random = zeros(1, 8);
parfor (index = 1:8, 0)
  serial_random(index) = rand();
end
initial_workers = pool.NumWorkers;
ranged = parpool('Processes', [1 2]);
assert(ranged.NumWorkers == 2);
rejected_range = false;
try
  parpool([2000 2000]);
catch
  rejected_range = true;
end
assert(rejected_range);
assert(gcp('nocreate').NumWorkers == 2);
resized = parpool(1);
fprintf("PARFOR_VALUES %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f\n", values);
fprintf("PARFOR_TOTAL %.0f\n", total);
fprintf("PARFOR_CONTEXT %.0f %.0f %.0f %.0f\n", sum(task_seen), sum(worker_seen), driver_job_empty, sum(cluster_seen));
fprintf("PARFOR_POOL %.0f\n", initial_workers);
fprintf("PARFOR_RESIZED_POOL %.0f\n", resized.NumWorkers);
fprintf("PARFOR_SHIFTED %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f\n", shifted);
fprintf("PARFOR_SERIAL %.0f %.0f %.0f %.0f\n", serial);
fprintf("PARFOR_RANDOM %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", parallel_random);
fprintf("SERIAL_RANDOM %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", serial_random);
delete(resized);
bg = backgroundPool;
assert(isempty(gcp('nocreate')));
assert(isa(bg,'parallel.BackgroundPool'));
p = parpool("Threads",2);
assert(isa(p,'parallel.ThreadPool') && isa(p,'parallel.Pool'));
assert(strcmp(class(gcp('nocreate')),'parallel.ThreadPool') && p.NumWorkers==2);
thread_seen = zeros(1,8);
thread_total = 0;
parfor k = 1:8
  w = getCurrentWorker();
  thread_seen(k) = strcmp(w.Backend,'local_threads');
  thread_total = thread_total + k;
end
assert(all(thread_seen) && thread_total==36);
f = parfeval(p,@plus,1,2,3);
assert(fetchOutputs(f)==5);
q=parallel.pool.PollableDataQueue();
send(q,[]);
[message,received]=poll(q);
assert(received && isempty(message));
[message,received]=poll(q,0.01);
assert(~received && isempty(message));
spmd
    send(q,uint16(spmdIndex()));
    slot = getCurrentWorker();
    slot_id = slot.ID;
    rank_sum = spmdReduce(@plus, uint32(spmdIndex()));
end
assert(~strcmp(slot_id{1},slot_id{2}));
assert(rank_sum{1}==3 && rank_sum{2}==3);
assert(q.QueueLength==2);
messages=[poll(q,1),poll(q,1)];
assert(isequal(sort(messages),uint16([1 2])) && q.QueueLength==0);
callbacks=parallel.pool.DataQueue();
listener=afterEach(callbacks,@(v) send(q,v));
send(callbacks,11);
assert(poll(q,1)==11);
producer=parfeval(p,@send,0,callbacks,uint16(12));
assert(isequal(poll(q,10),uint16(12)));
fetchOutputs(producer);
alias=listener;
delete(alias);
send(callbacks,42);
assert(callbacks.QueueLength==1 && q.QueueLength==0);
perWorker = parallel.pool.Constant(@() initializeWorker(q));
spmd
    snapshot = getCurrentWorker();
    values = getCurrentValueStore();
    if spmdIndex()==1, values("worker")=uint16(1); end
    spmdBarrier();
    workerValue = values("worker");
    firstRead = perWorker.Value;
    secondRead = perWorker.Value;
end
assert(isequal(workerValue{2},uint16(1)) && isequal(values{1}("worker"),uint16(1)));
assert(strcmp(snapshot{1}.Backend,'local_threads') && ~strcmp(snapshot{1}.ID,snapshot{2}.ID));
assert(firstRead{1}==1 && firstRead{2}==2 && secondRead{1}==1 && secondRead{2}==2);
assert(isequal(sort([poll(q,5) poll(q,5)]),[1 2]) && q.QueueLength==0);
shared = parallel.pool.Constant(uint16([4 7]));
pending = parfeval(bg,@(c) c.Value,1,shared);
delete(p);
returned = fetchOutputs(pending);
assert(isa(returned,'uint16') && isequal(returned,uint16([4 7])));
assert(isempty(gcp('nocreate')));
assert(fetchOutputs(parfeval(bg,@sqrt,1,9))==3);
p=parpool("Threads",1);
lazy=parallel.pool.Constant(@nextCount);
alias=lazy;
assert(lazy.Value==1 && alias.Value==1);
assert(nextCount()==2);
assert(fetchOutputs(parfeval(p,@nextCount,1))==1);
assert(fetchOutputs(parfeval(bg,@nextCount,1))==2);
assert(fetchOutputs(parfeval(p,@nextCount,1))==3);
assert(nextCount()==3);
delete(p);
function n=initializeWorker(q)
    n=spmdIndex;
    send(q,n);
end
function n=nextCount()
    persistent i
    if isempty(i), i=0; end
    i=i+1;
    n=i;
end
"#,
    )
    .expect("write parallel script");

    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "parallel script failed. stdout: {stdout} stderr: {stderr}"
    );
    assert!(
        stdout.contains("PARFOR_VALUES 2 4 6 8 10 12 14 16"),
        "unexpected parallel slice output: {stdout}"
    );
    assert!(
        stdout.contains("PARFOR_TOTAL 36"),
        "unexpected parallel reduction output: {stdout}"
    );
    assert!(
        stdout.contains("PARFOR_CONTEXT 8 8 1 8"),
        "unexpected worker execution context. stdout: {stdout} stderr: {stderr}"
    );
    assert!(
        stdout.contains("PARFOR_POOL 2"),
        "unexpected explicit pool size: {stdout}"
    );
    assert!(
        stdout.contains("PARFOR_RESIZED_POOL 1"),
        "unexpected resized pool size: {stdout}"
    );
    assert!(
        stdout.contains("PARFOR_SHIFTED 0 1 2 3 4 5 6 7 8"),
        "unexpected affine slice output: {stdout}"
    );
    assert!(
        stdout.contains("PARFOR_SERIAL 1 2 3 4"),
        "unexpected zero-worker serial output: {stdout}"
    );
    let parallel_random = stdout
        .lines()
        .find_map(|line| line.strip_prefix("PARFOR_RANDOM "))
        .expect("parallel random output");
    let serial_random = stdout
        .lines()
        .find_map(|line| line.strip_prefix("SERIAL_RANDOM "))
        .expect("serial random output");
    assert_eq!(parallel_random, serial_random);
}

#[test]
fn parfor_preserves_structured_worker_failures_and_source_locations() {
    let workspace = TempDir::new().expect("temporary workspace");
    let config = workspace.path().join("runmat.toml");
    fs::write(
        &config,
        r#"
[runtime.accelerate]
enabled = false
provider = "inprocess"
"#,
    )
    .expect("write test configuration");
    let script = workspace.path().join("parallel_failure.m");
    fs::write(
        &script,
        r#"pool = parpool(2);
input = ones(1, 4);
values = zeros(1, 4);
parfor (index = 1:4, 2)
  values(index) = input(5);
end
"#,
    )
    .expect("write parallel failure script");

    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "parallel failure unexpectedly succeeded. stdout: {stdout} stderr: {stderr}"
    );
    assert!(
        stderr.contains("RunMat:IndexOutOfBounds"),
        "parallel failure lost its identifier. stdout: {stdout} stderr: {stderr}"
    );
    assert!(
        stderr.contains("parallel_failure.m:5"),
        "parallel failure lost its worker source location. stdout: {stdout} stderr: {stderr}"
    );
}

#[test]
fn spmd_executes_as_one_typed_multi_process_gang() {
    let workspace = TempDir::new().expect("temporary workspace");
    let config = workspace.path().join("runmat.toml");
    fs::write(
        &config,
        r#"
[runtime.accelerate]
enabled = false
provider = "inprocess"
"#,
    )
    .expect("write test configuration");
    let script = workspace.path().join("spmd_results.m");
    fs::write(
        &script,
        r#"
checkGang();
function checkGang()
pool = parpool(3);
offset = parallel.pool.Constant(uint16(5));
values = Composite(pool,3);
values{1}=uint16(10); values{2}=uint16(20); values{3}=uint16(30);
wide_input = 0x0020000000000001u64;
spmd
  shifted = values + offset.Value;
  rank = spmdIndex();
  count = spmdSize();
  destination = mod(rank, count) + 1;
  source = mod(rank + count - 2, count) + 1;
  exchanged = spmdSendReceive(destination, source, uint16(rank));
  joined = spmdCat(uint16(rank), 2);
  total = spmdReduce(@plus, uint32(rank));
  local_part = uint64([2 * rank - 1, 2 * rank]);
  codist = codistributor1d(uint32(2), uint64([2, 2, 2]), uint64([1, 6]));
  build_option = "noCommunication";
  built = codistributed.build(local_part, codist, build_option);
  mapped = abs(built);
  retained_part = getLocalPart(built);
  mapped_part = getLocalPart(mapped);
  retained_indices = globalIndices(built, uint32(2));
  wide_output = wide_input;
  if rank == 2
    assigned_on_second = uint16(22);
  end
end
assembled = gather(built);
mapped_assembled = gather(mapped);
assert(wide_output{3} == wide_input);
assert(shifted{1} == 15 && shifted{2} == 25 && shifted{3} == 35);
assert(isa(shifted{2},'uint16'));
selected_second = assigned_on_second{2};
assert(selected_second == uint16(22));
assert(isa(selected_second, "uint16"));
fprintf("SPMD_RANKS %.0f %.0f %.0f\n", rank{:});
fprintf("SPMD_COUNT %.0f %.0f %.0f\n", count{[1, 2, 3]});
fprintf("SPMD_EXCHANGE %.0f %.0f %.0f\n", exchanged{1}, exchanged{2}, exchanged{3});
fprintf("SPMD_JOINED %.0f %.0f %.0f\n", joined{1});
fprintf("SPMD_TOTAL %.0f\n", total{1});
fprintf("SPMD_OPTIONAL %.0f\n", selected_second);
fprintf("SPMD_PARTS %.0f %.0f %.0f %.0f %.0f %.0f\n", retained_part{1}, retained_part{2}, retained_part{3});
fprintf("SPMD_MAPPED_PARTS %.0f %.0f %.0f %.0f %.0f %.0f\n", mapped_part{1}, mapped_part{2}, mapped_part{3});
fprintf("SPMD_INDICES %.0f %.0f %.0f %.0f %.0f %.0f\n", retained_indices{1}, retained_indices{2}, retained_indices{3});
fprintf("SPMD_ASSEMBLED %.0f %.0f %.0f %.0f %.0f %.0f\n", assembled);
fprintf("SPMD_MAPPED %.0f %.0f %.0f %.0f %.0f %.0f\n", mapped_assembled);
fprintf("SPMD_WIDE_OK\n");
end
"#,
    )
    .expect("write SPMD script");

    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "SPMD script failed. stdout: {stdout} stderr: {stderr}"
    );
    for expected in [
        "SPMD_RANKS 1 2 3",
        "SPMD_COUNT 3 3 3",
        "SPMD_EXCHANGE 3 1 2",
        "SPMD_JOINED 1 2 3",
        "SPMD_TOTAL 6",
        "SPMD_OPTIONAL 22",
        "SPMD_PARTS 1 2 3 4 5 6",
        "SPMD_MAPPED_PARTS 1 2 3 4 5 6",
        "SPMD_INDICES 1 2 3 4 5 6",
        "SPMD_ASSEMBLED 1 2 3 4 5 6",
        "SPMD_MAPPED 1 2 3 4 5 6",
        "SPMD_WIDE_OK",
    ] {
        assert!(
            stdout.contains(expected),
            "missing {expected:?}. stdout: {stdout} stderr: {stderr}"
        );
    }

    let missing_script = workspace.path().join("spmd_unassigned.m");
    fs::write(
        &missing_script,
        r#"
pool = parpool(3);
spmd
  rank = spmdIndex();
  if rank == 2
    assigned_on_second = uint16(22);
  end
end
missing = assigned_on_second{1};
"#,
    )
    .expect("write unassigned-output script");
    let missing = run_script(&missing_script, &config);
    let missing_stdout = String::from_utf8_lossy(&missing.stdout);
    let missing_stderr = String::from_utf8_lossy(&missing.stderr);
    assert!(
        !missing.status.success(),
        "unassigned Composite entry unexpectedly became a value. stdout: {missing_stdout} stderr: {missing_stderr}"
    );
    assert!(
        missing_stderr.contains("RunMat:CompositeEntryUnavailable"),
        "unassigned Composite entry lost its typed diagnostic. stdout: {missing_stdout} stderr: {missing_stderr}"
    );
}

#[test]
fn resizing_a_native_pool_retires_existing_distributed_values() {
    let workspace = TempDir::new().expect("temporary workspace");
    let config = workspace.path().join("runmat.toml");
    fs::write(
        &config,
        r#"
[runtime.accelerate]
enabled = false
provider = "inprocess"
"#,
    )
    .expect("write test configuration");
    let script = workspace.path().join("stale_distributed_lease.m");
    fs::write(
        &script,
        r#"
pool = parpool(2);
values = distributed(uint64([1, 0x0020000000000001u64]));
parpool(1);
local = getLocalPart(values);
"#,
    )
    .expect("write stale lease script");

    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "retired distributed lease unexpectedly remained readable. stdout: {stdout} stderr: {stderr}"
    );
    assert!(
        stderr.contains("RunMat:parallel:StaleDistributedLease")
            && stderr.contains("pool generation has been retired"),
        "retired distributed lease lost its typed diagnostic. stdout: {stdout} stderr: {stderr}"
    );
}

#[test]
fn cast_converts_distributed_arrays_by_class_name_and_distributed_prototype() {
    let workspace = TempDir::new().expect("temporary workspace");
    let config = workspace.path().join("runmat.toml");
    fs::write(
        &config,
        r#"
[runtime.accelerate]
enabled = false
provider = "inprocess"
"#,
    )
    .expect("write test configuration");
    let script = workspace.path().join("cast_distributed.m");
    fs::write(
        &script,
        r#"
pool = parpool(2);
D = distributed([1.25 -2.5 300 4 5.5 6]);
S = cast(D, 'single');
assert(strcmp(class(S), 'distributed') && isa(gather(S), 'single'));
assert(isequal(gather(S), single([1.25 -2.5 300 4 5.5 6])));
I = cast(D, 'int8');
assert(strcmp(class(I), 'distributed') && isa(gather(I), 'int8'));
assert(isequal(gather(I), int8([1 -3 127 4 6 6])));
P = distributed(int16([7 8 9 10 11 12]));
L = cast(D, 'like', P);
assert(strcmp(class(L), 'distributed') && isa(gather(L), 'int16'));
assert(isequal(gather(L), int16([1 -3 300 4 6 6])));
H = cast(D, 'like', 1);
assert(isa(H, 'double') && isequal(H, [1.25 -2.5 300 4 5.5 6]));
threw = false;
try
    cast([1 2], 'like', P);
catch err
    threw = strcmp(err.identifier, 'RunMat:cast:DistributedPrototype');
end
assert(threw);
disp('cast-distributed-ok');
delete(pool);
"#,
    )
    .expect("write cast distributed script");

    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("cast-distributed-ok"),
        "distributed cast failed. stdout: {stdout} stderr: {stderr}"
    );
}

#[test]
fn unassigned_parallel_calls_set_ans() {
    let workspace = TempDir::new().expect("temporary workspace");
    let root = workspace.path();
    let config = root.join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    let script = root.join("parallel_ans.m");
    fs::write(
        &script,
        r#"
pool = parpool(2);
gcp
assert(strcmp(class(ans), class(pool)) && ans.NumWorkers == 2, 'gcp ans');
parfeval(@plus, 1, 1, 2)
assert(fetchOutputs(ans) == 3, 'parfeval ans');
try
    gcp('nocreate')
catch
end
assert(ans.NumWorkers == 2, 'gcp ans inside try');
% A semicolon hides display only; the suppressed forms set ans as well.
clear ans
gcp;
assert(strcmp(class(ans), class(pool)) && ans.NumWorkers == 2, 'suppressed gcp ans');
parfeval(@plus, 1, 2, 3);
assert(fetchOutputs(ans) == 5, 'suppressed parfeval ans');
% A reduction whose other operand is a function call.
r = 0;
parfor i = 1:6
    r = r + twice(i);
end
assert(r == 42, 'reduction with a call operand');
% wait on futures: wait(F), wait(F,state), tf = wait(F,state,timeout).
f = parfeval(@pause, 0, 0.2);
5;
wait(f);
assert(ans == 5, 'wait(f) leaves ans unchanged');
assert(strcmp(f.State, 'finished'), 'wait(f) returns after the future finishes');
fs = [parfeval(@plus, 1, 1, 1), parfeval(@plus, 1, 2, 2)];
wait(fs, 'finished');
assert(isequal(fetchOutputs(fs), [2; 4]), 'wait on a future array');
slow = parfeval(@pause, 0, 3);
wait(slow, 'running');
assert(~strcmp(slow.State, 'queued'), 'wait(f,''running'')');
assert(~wait(slow, 'finished', 0.1), 'timed wait reports false before the timeout');
assert(wait(slow, 'finished', 60), 'timed wait reports true when finished');
bad = parfeval(@error, 0, 'Wait:Expected', 'future failure');
wait(bad);
caught = false;
try
    fetchOutputs(bad);
catch err
    caught = contains(err.message, 'future failure');
end
assert(caught, 'wait does not raise a future error; fetchOutputs does');
ans = 11;
z = parfeval(@pause, 0, 0);
fetchOutputs(z);
assert(ans == 11, 'fetchOutputs on a zero-output future returns nothing');
fetchOutputs(z)
assert(ans == 11, 'unsuppressed zero-output fetchOutputs returns nothing');
g = parfeval(@plus, 1, 3, 4);
fetchOutputs(g);
assert(ans == 7, 'suppressed fetchOutputs assigns its first output to ans');
gs = [parfeval(@plus, 1, 1, 0), parfeval(@plus, 1, 2, 0)];
fetchOutputs(gs);
assert(isequal(ans, [1; 2]), 'fetchOutputs on a future array assigns the concatenated output');
stateError = '';
try
    wait(f, 'queued');
catch err
    stateError = err.identifier;
end
assert(strcmp(stateError, 'RunMat:wait:InvalidState'), stateError);
delete(pool);
batch(@plus, 1, {1, 2})
wait(ans);
o = fetchOutputs(ans);
assert(o{1} == 3, 'batch ans');
batch(@plus, 1, {2, 2});
wait(ans);
o = fetchOutputs(ans);
assert(o{1} == 4, 'suppressed batch ans');
fprintf('PARALLEL_ANS_OK\n');

function y = twice(x)
y = 2 * x;
end
"#,
    )
    .expect("write ans script");
    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("PARALLEL_ANS_OK"),
        "unassigned parallel calls did not set ans. stdout: {stdout} stderr: {stderr}"
    );
}

/// `wait` is an executor intrinsic for futures; a timer receiver still
/// reaches its own class method. (The GPU device method is covered by the
/// runtime test `wait_by_name_reaches_the_device_method`, since this host
/// may have no GPU provider.)
#[test]
fn wait_reaches_timer_and_gpu_device_methods() {
    let workspace = TempDir::new().expect("temporary workspace");
    let root = workspace.path();
    let config = root.join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    let script = root.join("wait_receivers.m");
    fs::write(
        &script,
        r#"
t = timer('TimerFcn', @(src, evt) disp('TIMER_TICK'), 'StartDelay', 0.2);
start(t);
wait(t);
assert(strcmp(t.Running, 'off'), 'wait(timer) returns after the timer stops');
delete(t);
f = parfeval(@() 3, 1);
wait(f);
assert(strcmp(f.State, 'finished'), 'wait(future)');
fprintf('WAIT_RECEIVERS_OK\n');
"#,
    )
    .expect("write wait script");
    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success()
            && stdout.contains("TIMER_TICK")
            && stdout.contains("WAIT_RECEIVERS_OK"),
        "wait did not reach the receiver's method. stdout: {stdout} stderr: {stderr}"
    );
}

fn run_script_with_home(script: &Path, config: &Path, home: &Path) -> Output {
    let state = config
        .parent()
        .expect("test configuration has a parent")
        .join("execution-state");
    let mut command = Command::new(runmat_binary());
    command
        .args(["--no-jit", "run"])
        .arg(script)
        .env("RUNMAT_CONFIG", config)
        .env("RUNMAT_EXECUTION_STATE_DIR", state)
        .env("HOME", home)
        .env("NO_GUI", "1");
    bounded_output(command)
}

/// MATLAB R2026a parallel.defaultProfile, saveProfile and saveAsProfile:
/// profiles persist in the application preference store across sessions.
#[test]
fn cluster_profiles_are_saved_selected_and_persist() {
    let workspace = TempDir::new().expect("temporary workspace");
    let home = workspace.path().join("home");
    fs::create_dir_all(&home).expect("home folder");
    let config = workspace.path().join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    let first = workspace.path().join("profiles_first.m");
    fs::write(
        &first,
        r#"
assert(strcmp(parallel.defaultProfile, 'Processes'), 'factory default');
assert(ischar(parallel.defaultProfile));
c = parcluster;
assert(strcmp(class(c), 'parallel.cluster.Local'), class(c));
assert(strcmp(c.Profile, 'Processes') && ~c.Modified, 'fresh cluster');
n = c.NumWorkers;
alias = c;
alias.NumWorkers = 1;
assert(c.NumWorkers == 1 && c.Modified, 'clusters are handles; a set marks Modified');
bad = '';
try
    c.NumWorkers = 0;
catch err
    bad = err.identifier;
end
assert(strcmp(bad, 'RunMat:parcluster:InvalidNumWorkers'), bad);
bad = '';
try
    c.NumWorkers = n + 1;
catch err
    bad = err.identifier;
end
assert(strcmp(bad, 'RunMat:parcluster:InvalidNumWorkers'), bad);
saveAsProfile(c, 'OneWorker');
assert(strcmp(c.Profile, 'OneWorker') && ~c.Modified, 'saveAsProfile renames and clears Modified');
d = parcluster('OneWorker');
assert(strcmp(d.Profile, 'OneWorker') && d.NumWorkers == 1, 'saved profile');
e = parcluster('Processes');
assert(e.NumWorkers == n, 'Processes keeps its own settings');
old = parallel.defaultProfile('OneWorker');
assert(strcmp(old, 'Processes'), old);
f = parcluster;
assert(strcmp(f.Profile, 'OneWorker') && f.NumWorkers == 1, 'default profile');
bad = '';
try
    batch(@plus, 1, {2, 3}, 'Profile', 'OneWorker', 'Pool', 1);
catch err
    bad = err.identifier;
end
assert(strcmp(bad, 'RunMat:batch:InsufficientWorkers'), bad);
bad = '';
try
    batch(f, @plus, 1, {2, 3}, 'Pool', 1);
catch err
    bad = err.identifier;
end
assert(strcmp(bad, 'RunMat:batch:InsufficientWorkers'), bad);
j = batch(f, @plus, 1, {2, 3});
wait(j);
o = fetchOutputs(j);
assert(o{1} == 5, 'job on a saved profile');
d.NumWorkers = 1;
assert(d.Modified);
saveProfile(d);
assert(~d.Modified && strcmp(d.Profile, 'OneWorker'));
bad = '';
try
    parallel.defaultProfile('NoSuchProfile');
catch err
    bad = err.identifier;
end
assert(strcmp(bad, 'RunMat:parallel:defaultProfile:UnknownProfile'), bad);
bad = '';
try
    saveProfile(42);
catch err
    bad = err.identifier;
end
assert(strcmp(bad, 'RunMat:saveProfile:InvalidCluster'), bad);
bad = '';
try
    saveAsProfile(d, '');
catch err
    bad = err.identifier;
end
assert(strcmp(bad, 'RunMat:saveAsProfile:InvalidProfile'), bad);
settings = struct('Name','OneWorker','Type','local','NumWorkers',1);
file = [tempname '.mat'];
save(file,'settings','-v7');
imported = parallel.importProfile(file);
delete(file);
assert(ischar(imported) && ~strcmp(imported,'OneWorker'));
assert(strcmp(parallel.defaultProfile,'OneWorker'));
prefs = getpref;
assert(~isfield(prefs, '__runmat_parallel_profiles'), 'profiles are not user preferences');
fprintf('PROFILES_FIRST_OK\n');
"#,
    )
    .expect("write first profile script");
    let output = run_script_with_home(&first, &config, &home);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("PROFILES_FIRST_OK"),
        "cluster profiles failed. stdout: {stdout} stderr: {stderr}"
    );
    let second = workspace.path().join("profiles_second.m");
    fs::write(
        &second,
        r#"
assert(strcmp(parallel.defaultProfile, 'OneWorker'), 'the default persists');
[profiles, selected] = parallel.listProfiles;
assert(iscell(profiles) && ischar(selected) && strcmp(selected, 'OneWorker'));
assert(any(strcmp(profiles, 'Processes')) && sum(strcmp(profiles, selected)) == 1);
assert(isequal(parallel.listProfiles(), profiles));
assert(any(strcmp(profiles,'OneWorker_1')));
imported = parcluster('OneWorker_1');
assert(imported.NumWorkers == 1);
c = parcluster;
assert(strcmp(c.Profile, 'OneWorker') && c.NumWorkers == 1, 'the saved profile persists');
old = parallel.defaultProfile('local');
assert(strcmp(old, 'OneWorker') && strcmp(parallel.defaultProfile, 'Processes'));
fprintf('PROFILES_SECOND_OK\n');
"#,
    )
    .expect("write second profile script");
    let output = run_script_with_home(&second, &config, &home);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("PROFILES_SECOND_OK"),
        "cluster profiles did not persist. stdout: {stdout} stderr: {stderr}"
    );
}

/// MATLAB R2026a parallel.Cluster NumThreads, PreferredPoolNumWorkers and
/// JobStorageLocation: settable, saved in profiles, and applied to the jobs,
/// pools and job stores the cluster uses.
#[test]
fn cluster_settable_properties_reach_jobs_pools_and_stores() {
    let workspace = TempDir::new().expect("temporary workspace");
    let home = workspace.path().join("home");
    fs::create_dir_all(&home).expect("home folder");
    let config = workspace.path().join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    let store = workspace.path().join("second-store");
    let store_path = store.to_string_lossy().replace('\\', "/");
    let id_file = workspace.path().join("stored-job-id.txt");
    let id_path = id_file.to_string_lossy().replace('\\', "/");
    let first = workspace.path().join("cluster_settings_first.m");
    fs::write(
        &first,
        format!(
            r#"
c = parcluster;
capacity = c.NumThreads;
assert(capacity >= 1 && ~c.Modified);
t = min(2, capacity);
c.NumThreads = t;
assert(c.NumThreads == t && c.Modified, 'NumThreads set');
bad = '';
try
    c.NumThreads = 0;
catch err
    bad = err.identifier;
end
assert(strcmp(bad, 'RunMat:parcluster:InvalidNumThreads'), bad);
bad = '';
try
    c.NumThreads = capacity + 1;
catch err
    bad = err.identifier;
end
assert(strcmp(bad, 'RunMat:parcluster:InvalidNumThreads'), bad);
j = batch(c, @() maxNumCompThreads(), 1, {{}});
wait(j);
o = fetchOutputs(j);
assert(o{{1}} == t, 'a function job starts with the cluster NumThreads');
ij = createJob(c);
createTask(ij, @() maxNumCompThreads(), 1, {{}});
submit(ij);
wait(ij);
o = fetchOutputs(ij);
assert(o{{1}} == t, 'an independent job starts with the cluster NumThreads');
sj = batch(c, 'threads = maxNumCompThreads();');
wait(sj);
w = load(sj);
assert(w.threads == t, 'an expression job starts with the cluster NumThreads');
n = c.NumWorkers;
c.PreferredPoolNumWorkers = 1;
assert(c.PreferredPoolNumWorkers == 1, 'PreferredPoolNumWorkers set');
c.NumWorkers = n;
assert(c.PreferredPoolNumWorkers == 1, 'a set PreferredPoolNumWorkers no longer follows NumWorkers');
bad = '';
try
    c.PreferredPoolNumWorkers = 1.5;
catch err
    bad = err.identifier;
end
assert(strcmp(bad, 'RunMat:parcluster:InvalidPreferredPoolNumWorkers'), bad);
p = parpool(c);
assert(p.NumWorkers == 1, 'parpool(c) starts PreferredPoolNumWorkers workers');
f = parfeval(p, @() maxNumCompThreads(), 1);
assert(fetchOutputs(f) == t, 'a parpool(c) worker starts with the cluster NumThreads');
spmd
    st = maxNumCompThreads();
end
assert(st{{1}} == t, 'an spmd worker on parpool(c) starts with the cluster NumThreads');
delete(p);
if n >= 2
    p = parpool(c, 2);
    assert(p.NumWorkers == 2, 'parpool(c, n) starts n workers');
    delete(p);
end
bad = '';
try
    parpool(c, n + 1);
catch err
    bad = err.identifier;
end
assert(strcmp(bad, 'RunMat:parpool:InvalidInput'), bad);
s = parcluster;
default_store = s.JobStorageLocation;
bad = '';
try
    s.JobStorageLocation = 'relative/folder';
catch err
    bad = err.identifier;
end
assert(strcmp(bad, 'RunMat:parcluster:InvalidJobStorageLocation'), bad);
s.JobStorageLocation = '{store_path}';
assert(strcmp(s.JobStorageLocation, '{store_path}') && s.Modified);
assert(isempty(s.Jobs), 'a new store has no jobs');
sj = batch(s, @plus, 1, {{40, 2}});
wait(sj);
o = fetchOutputs(sj);
assert(o{{1}} == 42, 'a job in another store runs and fetches');
assert(strcmp(sj.State, 'finished'));
jobs = s.Jobs;
assert(numel(jobs) == 1 && strcmp(jobs{{1}}.ID, sj.ID), 'the store lists its job');
assert(isfolder('{store_path}'), 'the store folder exists');
d = parcluster;
assert(strcmp(d.JobStorageLocation, default_store));
listed = d.Jobs;
for k = 1:numel(listed)
    assert(~strcmp(listed{{k}}.ID, sj.ID), 'the default store does not list the other store job');
end
s.NumThreads = t;
s.PreferredPoolNumWorkers = 1;
saveAsProfile(s, 'Stored');
assert(~s.Modified);
fid = fopen('{id_path}', 'w');
fprintf(fid, '%s', sj.ID);
fclose(fid);
fprintf('CLUSTER_SETTINGS_FIRST_OK\n');
"#
        ),
    )
    .expect("write first cluster settings script");
    let output = run_script_with_home(&first, &config, &home);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("CLUSTER_SETTINGS_FIRST_OK"),
        "cluster settings failed. stdout: {stdout} stderr: {stderr}"
    );
    let second = workspace.path().join("cluster_settings_second.m");
    fs::write(
        &second,
        format!(
            r#"
id = fileread('{id_path}');
c = parcluster('Stored');
assert(strcmp(c.JobStorageLocation, '{store_path}') && ~c.Modified, 'saved store');
assert(c.PreferredPoolNumWorkers == 1, 'saved PreferredPoolNumWorkers');
t = c.NumThreads;
j = batch(c, @() maxNumCompThreads(), 1, {{}});
wait(j);
o = fetchOutputs(j);
assert(o{{1}} == t, 'saved NumThreads reaches jobs');
jobs = c.Jobs;
found = false;
for k = 1:numel(jobs)
    if strcmp(jobs{{k}}.ID, id)
        assert(strcmp(jobs{{k}}.State, 'finished'));
        found = true;
    end
end
assert(found, 'a later session lists the stored job');
fprintf('CLUSTER_SETTINGS_SECOND_OK\n');
"#
        ),
    )
    .expect("write second cluster settings script");
    let output = run_script_with_home(&second, &config, &home);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("CLUSTER_SETTINGS_SECOND_OK"),
        "saved cluster settings failed. stdout: {stdout} stderr: {stderr}"
    );
}

/// MATLAB R2026a createJob, createTask and submit: each task runs as a
/// durable local job; State, wait and fetchOutputs read the task jobs.
/// MATLAB R2026a `cluster.Jobs`: a later session lists the job an earlier
/// session submitted to the same local supervisor, then fetches its outputs.
#[test]
fn cluster_jobs_lists_jobs_from_earlier_sessions() {
    let workspace = TempDir::new().expect("temporary workspace");
    let config = workspace.path().join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    let id_file = workspace.path().join("job-id.txt");
    let id_path = id_file.to_string_lossy().replace('\\', "/");
    let first = workspace.path().join("submit_job.m");
    fs::write(
        &first,
        format!(
            r#"
c = parcluster;
before = numel(c.Jobs);
j = batch(@plus, 1, {{20, 22}});
wait(j);
jobs = c.Jobs;
assert(iscell(jobs) && size(jobs, 2) == 1 && numel(jobs) == before + 1);
assert(strcmp(jobs{{end}}.ID, j.ID));
fid = fopen('{id_path}', 'w');
fprintf(fid, '%s', j.ID);
fclose(fid);
disp('submitted');
"#
        ),
    )
    .expect("write first script");
    let output = run_script(&first, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("submitted"),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let second = workspace.path().join("list_jobs.m");
    fs::write(
        &second,
        format!(
            r#"
id = fileread('{id_path}');
c = parcluster;
jobs = c.Jobs;
found = false;
for k = 1:numel(jobs)
  if strcmp(jobs{{k}}.ID, id)
    assert(strcmp(jobs{{k}}.State, 'finished'));
    assert(wait(jobs{{k}}, 'finished', 0));
    try
      out = fetchOutputs(jobs{{k}});
      assert(out{{1}} == 42);
      disp('fetched portable');
    catch err
      % A job that ran the earlier session's selected program decodes
      % its outputs only in that session.
      assert(strcmp(err.identifier, 'RunMat:fetchOutputs:IssuingSessionRequired'), err.identifier);
      disp('fetch needs issuing session');
    end
    found = true;
  end
end
assert(found, 'the earlier session''s job is listed');
disp('listed');
"#
        ),
    )
    .expect("write second script");
    let output = run_script(&second, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("listed"),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

#[test]
fn independent_jobs_create_submit_wait_and_fetch() {
    let workspace = TempDir::new().expect("temporary workspace");
    let config = workspace.path().join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    let script = workspace.path().join("independent_jobs.m");
    fs::write(
        &script,
        r#"
slurm = parallel.cluster.Slurm();
generic = parallel.cluster.Generic();
assert(isa(slurm,'parallel.cluster.Slurm') && isa(generic,'parallel.cluster.Generic'));
assert(strcmp(slurm.Type,'Slurm') && strcmp(generic.Type,'Generic'));
c = parcluster;
job = createJob(c);
assert(strcmp(job.State, 'pending') && strcmp(job.Type, 'independent'));
assert(isempty(job.Tasks));
caught = '';
try
  submit(job);
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'RunMat:submit:NoTasks'), caught);
t = createTask(job, @plus, 1, {1, 2});
assert(t.ID == 1 && t.NumOutputArguments == 1 && isequal(t.InputArguments, {1, 2}));
createTask(job, @(a) deal(a, 2*a), 2, {5});
createTask(job, 'max', 1, {[4 9 2]});
batchTasks = createTask(job, @abs, 1, {{-2}, {-4}});
assert(isequal(size(batchTasks), [1 2]) && batchTasks(1).ID == 4);
assert(numel(job.Tasks) == 5 && job.Tasks(5).ID == 5);
assert(isequal(job.Tasks(4).InputArguments, {-2}));
assert(isempty(batchTasks(1).Error));
caught = '';
try
  wait(job);
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'RunMat:wait:JobNotSubmitted'), caught);
submit(job);
assert(any(strcmp(job.State, {'queued', 'running', 'finished'})));
caught = '';
try
  createTask(job, @plus, 1, {1, 1});
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'RunMat:createTask:JobNotPending'), caught);
caught = '';
try
  submit(job);
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'RunMat:submit:JobNotPending'), caught);
wait(job);
assert(strcmp(job.State, 'finished'));
assert(wait(job, 'finished', 0));
out = fetchOutputs(job);
assert(isequal(size(out), [5 2]));
assert(out{4,1} == 2 && out{5,1} == 4 && isempty(out{5,2}));
assert(out{1,1} == 3 && isempty(out{1,2}));
assert(out{2,1} == 5 && out{2,2} == 10);
assert(out{3,1} == 9 && isempty(out{3,2}));
bad = createJob(c);
assert(isempty(job.Tasks(1).Error) && isempty(batchTasks(2).Error));
createTask(bad, @abs, 1, {-7});
failedTask = createTask(bad, @error, 0, {'demo:fail', 'task failed'});
submit(bad);
wait(bad);
assert(strcmp(bad.State, 'finished'));
assert(isempty(bad.Tasks(1).Error));
ex = bad.Tasks(2).Error;
assert(isa(ex, 'MException') && strcmp(ex.identifier, 'demo:fail'));
assert(strcmp(failedTask.Error.identifier, 'demo:fail'));
caught = '';
try
  fetchOutputs(bad);
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'demo:fail'), caught);
caught = '';
try
  createJob(42);
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'RunMat:createJob:InvalidCluster'), caught);
cancel(job);
assert(isequal(fetchOutputs(job),out));
pending = createJob(c);
alias = pending;
createTask(pending, @plus, 1, {2, 3});
cancel(alias);
assert(strcmp(pending.State, 'finished'));
caught = '';
try
  submit(pending);
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'RunMat:submit:JobNotPending'), caught);
running = createJob(c);
createTask(running, @pause, 0, {{30}, {30}});
submit(running);
cancel(running);
wait(running);
assert(strcmp(running.State, 'finished'));
cancel(running);
disp('independent jobs ok');
"#,
    )
    .expect("write script");
    let output = run_script(&script, &config);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("independent jobs ok"),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

/// MATLAB R2026a "Share Code with Workers": a worker looks for taskStartup.m
/// and taskFinish.m in AttachedFiles, then AdditionalPaths in order, then
/// the installation's toolbox/parallel/user folder. Function, Script and
/// createJob jobs run the hooks they find; finish runs after a successful
/// task only.
#[test]
fn task_hooks_come_from_additional_paths_then_the_installation_folder() {
    let workspace = TempDir::new().expect("temporary workspace");
    let root = workspace.path();
    let config = root.join("runmat.toml");
    fs::write(
        &config,
        "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n",
    )
    .expect("write configuration");
    let install = root.join("install");
    let user = install.join("toolbox").join("parallel").join("user");
    for folder in [root.join("first"), root.join("second"), user.clone()] {
        fs::create_dir_all(folder).expect("create folder");
    }
    let hook = |name: &str, label: &str, log: bool| {
        let append = if log {
            format!(
                "fid = fopen(fullfile('{}','install_log.txt'),'a'); fprintf(fid,'%s;','{label}'); fclose(fid);\n",
                root.display()
            )
        } else {
            String::new()
        };
        format!(
            "function {name}(task)\ncurrent = getCurrentTask(); assert(strcmp(task.ID, current.ID));\nfprintf('{label}\\n');\n{append}end\n"
        )
    };
    fs::write(
        root.join("first").join("taskStartup.m"),
        hook("taskStartup", "startup-first", false),
    )
    .unwrap();
    fs::write(
        root.join("first").join("taskFinish.m"),
        hook("taskFinish", "finish-first", false),
    )
    .unwrap();
    fs::write(
        root.join("second").join("taskStartup.m"),
        hook("taskStartup", "startup-second", false),
    )
    .unwrap();
    fs::write(
        user.join("taskStartup.m"),
        hook("taskStartup", "startup-install", true),
    )
    .unwrap();
    fs::write(
        user.join("taskFinish.m"),
        hook("taskFinish", "finish-install", true),
    )
    .unwrap();
    let script = root.join("task_hooks.m");
    fs::write(
        &script,
        format!(
            r#"
cd('{root}');
first = fullfile('{root}','first');
second = fullfile('{root}','second');
% AdditionalPaths: both hooks from the first entry that holds each.
j = batch(@plus,1,{{1,2}},'AdditionalPaths',{{second, first}});
wait(j); o = fetchOutputs(j);
assert(o{{1}} == 3);
text = evalc('diary(j)');
assert(contains(text,'startup-second') && ~contains(text,'startup-first'), text);
assert(contains(text,'finish-first') && ~contains(text,'install'), text);
% A Script job runs the same hooks.
s = batch('x = 4;','AdditionalPaths',first);
wait(s); r = load(s);
assert(r.x == 4);
text = evalc('diary(s)');
assert(contains(text,'startup-first') && contains(text,'finish-first'), text);
% A relative AdditionalPaths entry resolves against the job's folder.
j = batch(@plus,1,{{2,2}},'AdditionalPaths','second');
wait(j);
assert(contains(evalc('diary(j)'),'startup-second'));
% Without AdditionalPaths the installation folder supplies both hooks.
j = batch(@plus,1,{{1,1}});
wait(j);
text = evalc('diary(j)');
assert(contains(text,'startup-install') && contains(text,'finish-install'), text);
% A failed task runs startup but not finish.
j = batch(@error,0,{{'Hooks:Failed','task failed'}});
wait(j);
text = evalc('diary(j)');
assert(contains(text,'startup-install') && ~contains(text,'finish-install'), text);
% createJob tasks use the installation folder too.
delete(fullfile('{root}','install_log.txt'));
c = parcluster;
job = createJob(c);
createTask(job,@plus,1,{{3,4}});
submit(job);
wait(job);
o = fetchOutputs(job);
assert(o{{1}} == 7);
assert(strcmp(fileread(fullfile('{root}','install_log.txt')),'startup-install;finish-install;'), fileread(fullfile('{root}','install_log.txt')));
fprintf('TASK_HOOK_TIERS_OK\n');
"#,
            root = root.display()
        ),
    )
    .expect("write task hook script");
    let state = root.join("execution-state");
    let mut command = Command::new(runmat_binary());
    command
        .args(["--no-jit", "run"])
        .arg(&script)
        .env("RUNMAT_CONFIG", &config)
        .env("RUNMAT_EXECUTION_STATE_DIR", state)
        .env("RUNMAT_ROOT", &install)
        .env("NO_GUI", "1");
    let output = bounded_output(command);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("TASK_HOOK_TIERS_OK"),
        "task hook tiers failed. stdout: {stdout} stderr: {stderr}"
    );
}
