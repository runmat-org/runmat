//! A fresh Core file capture crosses authenticated IPC and an actual OS worker.
use super::{fixture::SupervisorFixture, wait_stopped};
use runmat_core::abi::{ExecutionRequest, HostExecutionPolicy, SourceInput};
use runmat_core::RunMatSession;
use runmat_execution::resource::Capability;
use runmat_execution_runner_native::supervisor::{
    LocalSupervisorClient, LocalSupervisorConfig, SupervisorPaths,
};
use runmat_execution_runner_native::{NativeExecutionConfig, SelectedNativeScriptController};
use runmat_value::Value;
use std::time::Duration;

async fn execute(session: &mut RunMatSession, source: &str) {
    let request = ExecutionRequest::for_source(
        SourceInput::Text {
            name: "selected-host-caller.m".into(),
            text: source.into(),
        },
        session.compat_mode(),
        HostExecutionPolicy::default(),
        session.workspace_handle(),
    );
    let outcome = session.execute_request(request).await.result.unwrap();
    assert!(
        outcome
            .diagnostics
            .iter()
            .all(|d| d.severity != runmat_core::abi::DiagnosticSeverity::Error),
        "{:?}",
        outcome.diagnostics
    );
}

pub(super) async fn run() {
    let stop = SupervisorFixture::new("selected-script-process");
    let root = stop.root().to_path_buf();
    let source = root.parent().unwrap().join("original-snapshot.m");
    std::fs::write(&source, "created = input + 1; assert(~isempty(getCurrentJob())); assert(~isempty(getCurrentTask()));\n").unwrap();
    let mut config = NativeExecutionConfig::for_current_executable().unwrap();
    config.store_root = root.parent().unwrap().join("caller-execution");
    // The real execution worker entry: Windows admits Graph work with scratch only on
    // RunMat's request-gated worker (`HiddenMode::ExecutionWorker`).
    config.worker_arguments = vec![runmat_process_host::HiddenMode::ExecutionWorker
        .marker()
        .into()];
    config.max_workers = 1;
    config.worker_cpu_millicores = 1000;
    config.local_cpu_capacity_millicores = Some(1000);
    config.worker_memory_bytes = 128 * 1024 * 1024;
    config.local_memory_capacity_bytes = Some(128 * 1024 * 1024);
    config.worker_scratch_bytes = 128 * 1024 * 1024;
    config
        .worker_capabilities
        .remove(&Capability::GraphScriptWorkspaceV15);
    let ordinary =
        LocalSupervisorConfig::new(config.clone(), SupervisorPaths::new(root.clone()).unwrap())
            .unwrap();
    assert!(
        SelectedNativeScriptController::new(
            RunMatSession::with_options(false, false).unwrap(),
            ordinary,
            None
        )
        .is_err(),
        "ordinary profiles must not acquire Script authority"
    );
    assert!(
        !root.exists(),
        "refused selection must not bootstrap an authority"
    );
    config
        .worker_capabilities
        .insert(Capability::GraphScriptWorkspaceV15);
    let profile =
        LocalSupervisorConfig::new(config, SupervisorPaths::new(root.clone()).unwrap()).unwrap();
    let client = LocalSupervisorClient::new(profile.clone());
    let mut selected = SelectedNativeScriptController::new(
        RunMatSession::with_options(false, false).unwrap(),
        profile.clone(),
        None,
    )
    .unwrap();
    execute(selected.session_mut(), "input = 7;").await;
    let handle = selected
        .submit(&Value::from(source.to_string_lossy().as_ref()))
        .await
        .unwrap();
    let job = runmat_value::SharedJobHandle::new(handle);
    // Both live sources change after submission. The reopened worker may use
    // neither this caller's values nor a new filesystem lookup.
    execute(selected.session_mut(), "input = 99; unrelated = 23;").await;
    std::fs::write(&source, "created = 999;\n").unwrap();
    tokio::time::timeout(Duration::from_secs(60), selected.load(&job))
        .await
        .unwrap()
        .unwrap();
    let frozen_profile = std::fs::read(root.join("supervisor-profile.json")).unwrap();
    let mut mismatched = profile;
    mismatched.execution.max_stderr_bytes += 1;
    let mut rejected = SelectedNativeScriptController::new(
        RunMatSession::with_options(false, false).unwrap(),
        mismatched,
        None,
    )
    .unwrap();
    assert!(
        rejected
            .submit(&Value::from(source.to_string_lossy().as_ref()))
            .await
            .is_err(),
        "an opted-in profile cannot replace a different live authority"
    );
    assert_eq!(
        std::fs::read(root.join("supervisor-profile.json")).unwrap(),
        frozen_profile
    );
    rejected.session().close_gracefully().await.unwrap();
    drop(rejected);
    execute(selected.session_mut(), "assert(input == 7); assert(created == 8); assert(unrelated == 23); afterLoad = created + 1; assert(afterLoad == 9);").await;
    let language_source = root.parent().unwrap().join("language_snapshot.m");
    std::fs::write(&language_source, "languageCreated = input + 2;\n").unwrap();
    let script_name = language_source
        .with_extension("")
        .to_string_lossy()
        .replace('\'', "''");
    execute(
        selected.session_mut(),
        &format!("languageJob = batch('{script_name}');"),
    )
    .await;
    execute(selected.session_mut(), "wait(languageJob); named = load(languageJob); assert(named.languageCreated == 9); assert(~exist('languageCreated','var')); load(languageJob); assert(languageCreated == 9);").await;
    execute(selected.session_mut(), "picked = load(languageJob,'languageCreated','languageCreated'); assert(numel(fieldnames(picked)) == 1); assert(picked.languageCreated == 9); input = 99; languageCreated = -1; load(languageJob,'languageCreated'); assert(input == 99); assert(languageCreated == 9); missing = false; try; load(languageJob,'input','absentVariable'); catch ME; missing = strcmp(ME.identifier,'RunMat:load:Selection'); end; assert(missing); assert(input == 99); clear ME; input = 7;").await;
    std::fs::write(
        &language_source,
        "assert(~exist('languageJob','var')); again = input + 3;\n",
    )
    .unwrap();
    execute(selected.session_mut(), &format!("another = batch('{script_name}','Profile','Processes'); wait(another); result = load(another); assert(result.again == 10);")).await;
    let failure_source = root.parent().unwrap().join("failure_snapshot.m");
    std::fs::write(
        &failure_source,
        "workerOnly = 1; error('RunMat:ScriptTest:Failed','script failure');\n",
    )
    .unwrap();
    let failure_name = failure_source
        .with_extension("")
        .to_string_lossy()
        .replace('\'', "''");
    execute(selected.session_mut(), &format!("failedJob = batch('{failure_name}'); try; wait(failedJob); catch; end; caught = false; try; load(failedJob); catch ME; caught = strcmp(ME.identifier,'RunMat:ScriptTest:Failed'); end; assert(caught); assert(~exist('workerOnly','var'));")).await;
    execute(selected.session_mut(), &format!("clear ME; poison = {{languageJob}}; rejected = false; try; bad = batch('{script_name}'); catch ME; rejected = strcmp(ME.identifier,'RunMat:DynamicEval:SelectedProduct'); end; assert(rejected); clear poison ME;")).await;
    let explicit_source = root.parent().unwrap().join("explicit_workspace.m");
    std::fs::write(&explicit_source, "explicitCreated = input + a + z; assert(~exist('unrelated','var')); assert(~exist('poison','var')); assert(~exist('ignored','var')); assert(~exist('privateOnly','var'));\n").unwrap();
    let explicit_name = explicit_source
        .with_extension("")
        .to_string_lossy()
        .replace('\'', "''");
    execute(selected.session_mut(), &format!("poison = {{languageJob}}; explicitWorkspace = struct('z',2,'input',41,'a',5,'ignored',languageJob); explicitJob = batch('{explicit_name}','Workspace',explicitWorkspace,'Profile','Processes'); explicitWorkspace.input = 99; wait(explicitJob); explicitResult = load(explicitJob); assert(explicitResult.input == 41); assert(explicitResult.explicitCreated == 48); assert(~isfield(explicitResult,'unrelated')); assert(input == 7); clear poison;")).await;
    execute(selected.session_mut(), "function j = submitExplicit(name,ws); privateOnly = 17; j = batch(name,'Workspace',ws); end").await;
    execute(selected.session_mut(), &format!("isolatedWorkspace = struct('z',2,'a',5,'input',50); isolatedJob = submitExplicit('{explicit_name}',isolatedWorkspace); wait(isolatedJob); isolatedResult = load(isolatedJob); assert(isolatedResult.explicitCreated == 57); assert(~isfield(isolatedResult,'privateOnly'));")).await;
    execute_pinned_attachments(selected.session_mut()).await;
    let denied = ExecutionRequest::for_source(
        SourceInput::Text {
            name: "batch-source-policy.m".into(),
            text: format!(
                "deniedJob = batch('{explicit_name}','Workspace',struct('input',1,'a',2,'z',3));"
            ),
        },
        selected.session().compat_mode(),
        HostExecutionPolicy {
            top_level_await: true,
            dynamic_eval: false,
        },
        selected.session().workspace_handle(),
    );
    let outcome = selected
        .session_mut()
        .execute_request(denied)
        .await
        .result
        .unwrap();
    assert!(outcome
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RunMat:DynamicEvalDisabled"));
    assert!(!selected
        .session()
        .get_variables()
        .unwrap()
        .contains_key("deniedJob"));
    let runtime = selected.session().selected_script_host_context().unwrap();
    assert!(runtime.execution().supports_script_jobs());
    assert!(
        matches!(
            runtime
                .execution()
                .begin_await_in_context(Value::Job(job.clone()), &runtime),
            Err(runmat_runtime::execution::ExecutionServiceError::InvalidOutputContract)
        ),
        "named results cannot become positional fetch results"
    );
    let other = RunMatSession::with_options(false, false).unwrap();
    let foreign = other.selected_script_host_context().unwrap();
    assert!(!foreign.execution().supports_script_jobs());
    assert!(
        matches!(
            runtime
                .execution()
                .begin_await_in_context(Value::Job(job.clone()), &foreign),
            Err(runmat_runtime::execution::ExecutionServiceError::ForeignScope)
        ),
        "original result authority cannot migrate to another caller"
    );
    other.close_gracefully().await.unwrap();
    drop(runtime);
    // Replacement of the installed execution owner revokes the controller.
    selected
        .session_mut()
        .install_execution_services(std::rc::Rc::new(
            runmat_runtime::execution::RuntimeExecutionService::new(),
        ));
    assert!(matches!(
        selected.load(&job).await,
        Err(
            runmat_execution_runner_native::SelectedScriptHostError::Execution(
                runmat_runtime::execution::ExecutionServiceError::ForeignScope
            )
        )
    ));
    selected.session().close_gracefully().await.unwrap();
    drop(selected);
    stop.request_stop().unwrap();
    wait_stopped(&client, &root).await;
}

async fn execute_pinned_attachments(session: &mut RunMatSession) {
    use runmat_filesystem::pinned::{InputManifest, PinnedContent, PinnedEntry};
    use runmat_filesystem::{FsProvider, MemoryFsProvider};
    use std::{path::Path, sync::Arc};

    let content: &[(&str, &[u8])] = &[
        (
            "/pinned_attachment_script.m",
            br#"
global scriptHookTrace;
startupSeen = isequal(scriptHookTrace, 'startup');
clear scriptHookTrace;
root = getAttachedFilesFolder();
entry = getAttachedFilesFolder('payload.bin');
assert(strcmp(entry,fullfile(root,'payload.bin')));
[fid, openMessage] = fopen(entry,'rb');
assert(fid > 0, openMessage);
bytes = fread(fid,3,'uint8');
fclose(fid);
assert(isequal(bytes,[0;255;128]));
tree = getAttachedFilesFolder('assets');
assert(isfolder(fullfile(tree,'empty')));
[fid, openMessage] = fopen(fullfile(tree,'inner','nested.bin'),'rb');
assert(fid > 0, openMessage);
nested = fread(fid,2,'uint8');
fclose(fid);
assert(isequal(nested,[17;0]));
missing = getAttachedFilesFolder('nested.bin');
assert(iscell(missing) && isempty(missing));
assert(~isfolder(fileparts(root)));
assert(fopen(fullfile(root,'..','nonadmitted.bin'),'rb') == -1);
assert(fopen(entry,'r+b') == -1);
unexpectedOutput = fullfile(root,'not-created.bin');
assert(fopen(unexpectedOutput,'wb') == -1 && ~isfile(unexpectedOutput));
assert(~isempty(getCurrentJob()) && ~isempty(getCurrentTask()));
attachmentTotal = input + sum(bytes) + sum(nested);
clear root entry fid tree openMessage unexpectedOutput;
"#,
        ),
        ("/payload.bin", &[0, 255, 128]),
        ("/assets/inner/nested.bin", &[17, 0]),
        // A Script job runs attached task hooks like a Function job:
        // Startup before the script, Finish after it succeeds.
        (
            "/taskStartup.m",
            b"function taskStartup(task), global scriptHookTrace; current = getCurrentTask(); assert(strcmp(task.ID, current.ID)); scriptHookTrace = 'startup'; end",
        ),
        (
            "/taskFinish.m",
            b"function taskFinish(task), current = getCurrentTask(); assert(strcmp(task.ID, current.ID)); fprintf(1, 'script-finish=%s', task.ID); end",
        ),
        (
            "/fails/taskFinish.m",
            b"function taskFinish(task), error('RunMat:ScriptTest:FinishRan', 'finish reached'); end",
        ),
    ];
    let provider: Arc<dyn FsProvider> = Arc::new(MemoryFsProvider::new());
    let mut entries = vec![PinnedEntry {
        path: "/assets/empty".into(),
        content: PinnedContent::Directory {},
    }];
    for &(path, bytes) in content {
        let version_id = provider
            .publish_output(Path::new(path), bytes, None)
            .await
            .unwrap();
        entries.push(PinnedEntry {
            path: path.into(),
            content: PinnedContent::File {
                version_id,
                size: bytes.len() as u64,
            },
        });
    }
    let _provider = runmat_filesystem::replace_provider(provider);
    let request = ExecutionRequest::for_source(
        SourceInput::Text {
            name: "selected-script-attached-files.m".into(),
            text: r#"
scriptJob = batch(parcluster('Processes'),'/pinned_attachment_script','AttachedFiles',{'/payload.bin','/assets','/taskStartup.m','/taskFinish.m'},'Workspace',struct('input',5));
wait(scriptJob);
attachmentResult = load(scriptJob,'attachmentTotal','startupSeen');
assert(attachmentResult.attachmentTotal == 405);
assert(attachmentResult.startupSeen, 'taskStartup did not run before the Script');
assert(~exist('attachmentTotal','var'));
plainJob = batch(parcluster('Processes'),'/pinned_attachment_script','AttachedFiles',{'/payload.bin','/assets'},'Workspace',struct('input',5));
wait(plainJob);
plainResult = load(plainJob,'attachmentTotal','startupSeen');
assert(plainResult.attachmentTotal == 405 && ~plainResult.startupSeen);
finishJob = batch(parcluster('Processes'),'/pinned_attachment_script','AttachedFiles',{'/payload.bin','/assets','/fails/taskFinish.m'},'Workspace',struct('input',5));
try; wait(finishJob); catch; end
finishIdentifier = '';
try
    load(finishJob);
catch err
    finishIdentifier = err.identifier;
end
assert(strcmp(finishIdentifier,'RunMat:ScriptTest:FinishRan'), finishIdentifier);
"#.into(),
        },
        session.compat_mode(),
        HostExecutionPolicy::default(),
        session.workspace_handle(),
    );
    let result = session
        .execute_request_with_inputs(
            request,
            Some(InputManifest {
                snapshot_id: "selected-script-attachments".into(),
                entries,
            }),
        )
        .await
        .result
        .unwrap();
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.severity != runmat_core::abi::DiagnosticSeverity::Error),
        "{:?}",
        result.diagnostics
    );
    println!(
        "selected native Script batch read pinned attachments and ran its attached task hooks"
    );
}
