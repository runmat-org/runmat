use runmat_core::{
    build_tool::{
        BuildPlanConfiguration, BuildPlanError, BuildTaskDependencies, SelectedBuildFile,
    },
    ExecutableSource, ExecutableUnit, InvocationControl, ProcedureInvocation, ProcedureTarget,
    RunMatSession,
};
use runmat_parser::debugger::DebugStopLocation;
use runmat_runtime::call::descriptor::CallableTarget;
use runmat_runtime::execution::RootedValue;
use runmat_value::{BoundFunctionAuthority, CellArray, LocalExport, Value};

const SOURCE: &str = r#"function handles = metadata_file()
handles = localfunctions();
    function z = nestedTask(x)
    z = x;
    end
end
function y = child_local(x)
y = x + 1;
end
function y = compileTaSk(context)
% Compile selected source.
% Other help lines are not task descriptions.
y = context + 2;
end
function y = packageTask(context)
y = context;
end
"#;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), tokio::test)]
#[allow(clippy::await_holding_lock)]
async fn function_file_excludes_primary_from_localfunctions() {
    #[cfg(not(target_arch = "wasm32"))]
    let _serial = runmat_filesystem::provider_override_lock();
    #[cfg(not(target_arch = "wasm32"))]
    let _provider = runmat_filesystem::replace_provider(std::sync::Arc::new(
        runmat_filesystem::NativeFsProvider,
    ));
    let mut session = RunMatSession::with_options(false, false).expect("session");
    let unit = session
        .compile_executable_unit(
            ExecutableSource::new("path:function-source-metadata", "metadata_file.m", SOURCE),
            None,
        )
        .await
        .expect("function file compiles");
    let build = SelectedBuildFile::from_executable(unit).expect("selected build declarations");
    assert!(
        build.captured_path().is_none(),
        "inline text grants no host path"
    );
    assert!(build.project_association().is_none());
    let discovered = session
        .discover_build_file_task_functions(&build, &InvocationControl::default())
        .expect("select the compiled tasks without running the primary");
    assert!(discovered.source_is_live());
    assert!(discovered
        .tasks()
        .iter()
        .map(|task| task.declaration())
        .eq(build.task_declarations()));
    for task in discovered.tasks() {
        assert!(
            matches!(task.callable().selected_target(), CallableTarget::Bound(binding)
            if matches!(&binding.authority, BoundFunctionAuthority::Local {
                export: LocalExport::Exact(origin), ..
            } if *origin == task.declaration().origin()))
        );
    }
    let default_plan = discovered
        .into_plan(BuildPlanConfiguration::default())
        .unwrap();
    assert_eq!(
        default_plan.default_tasks().len(),
        0,
        "no inferred default task"
    );
    assert!(default_plan.root_folder().is_none());
    let unit = build.executable();
    let mut invocation = ProcedureInvocation::function("metadata_file", Vec::new());
    invocation.requested_outputs = 1;
    let output = session
        .invoke_executable(unit, invocation, &InvocationControl::default())
        .await
        .expect("invoke primary function");
    let [Value::Cell(handles)] = output.as_slice() else {
        panic!("expected one local-functions cell result: {output:?}");
    };
    assert_eq!(handles.shape, vec![1, 3]);
    for name in ["child_local", "compileTaSk", "packageTask"] {
        assert!(handles.data().iter().any(
            |value| matches!(value, Value::BoundFunctionHandle(handle) if handle.name == name)
        ));
    }
    let task_origin = |name| {
        unit.debugger_function_origin(None, DebugStopLocation::LocalFunction(name))
            .unwrap()
            .unwrap()
    };
    let compile_task = build.task_declarations().first().expect("first task");
    assert_eq!(compile_task.name(), "compile");
    assert_eq!(compile_task.description(), Some("Compile selected source."));
    assert_eq!(compile_task.origin(), task_origin("compileTaSk"));
    let package_task = build.task_declarations().get(1).expect("second task");
    assert_eq!(package_task.name(), "package");
    assert_eq!(package_task.description(), None);
    assert_eq!(build.task_declarations().len(), 2);
    assert_eq!(
        build.local_task_declaration(compile_task.origin()).unwrap(),
        Some(compile_task)
    );
    assert_eq!(
        build
            .local_task_declaration(task_origin("child_local"))
            .unwrap(),
        None
    );
    assert!(build.local_task_declaration(build.primary()).is_err());
    assert!(build
        .local_task_declaration(runmat_execution::FunctionBindingOrigin {
            program: runmat_execution::Digest::sha256(b"different build-file revision"),
            function: compile_task.origin().function,
        })
        .is_err());
    let portable = unit.portable_envelope().expect("exact portable build file");
    let imported = SelectedBuildFile::from_executable(
        ExecutableUnit::from_portable_envelope(&portable).expect("admit retained build file"),
    )
    .expect("its authored sources still select the task declarations");
    assert_eq!(imported.task_declarations(), build.task_declarations());
    assert!(
        imported.captured_path().is_none(),
        "portable bytes grant no host path"
    );

    // Use actual handles issued by the selected file. A column vector can
    // request an order different from source order and include local helpers.
    let requested =
        ["packageTask", "child_local", "compileTaSk"].map(|name| {
            handles.data().iter().find(|value| {
                matches!(value, Value::BoundFunctionHandle(handle) if handle.name == name)
            }).expect("actual local handle").clone()
        });
    let runtime = session.execution_runtime_context(unit.revision().program_revision.clone());
    let functions = RootedValue::in_context(
        Value::Cell(CellArray::new(requested.into(), 3, 1).unwrap()),
        &runtime,
    )
    .unwrap();
    let selected = session
        .admit_build_task_functions(&build, functions.clone(), &InvocationControl::default())
        .expect("admit live calls in the issuing session");
    assert!(selected.source_is_live());
    let declarations = selected
        .tasks()
        .iter()
        .map(|task| task.declaration())
        .collect::<Vec<_>>();
    assert_eq!(declarations, vec![package_task, compile_task]);

    let plan = selected
        .into_plan(BuildPlanConfiguration {
            default_tasks: &["compile", "package"],
            dependencies: &[BuildTaskDependencies {
                task: "package",
                depends_on: &["compile"],
            }],
        })
        .unwrap();
    assert_eq!(plan.build_file(), build.primary());
    assert!(plan.source_is_live());
    assert!(plan.is_issued_in(&runtime));
    assert!(plan
        .tasks()
        .map(|task| task.name())
        .eq(["package", "compile"]));
    assert!(plan.default_tasks().eq(["compile", "package"]));
    let package = plan.task("package").unwrap();
    assert_eq!(package.description(), "");
    assert!(package.dependencies().eq(["compile"]));
    let compile = plan.task("compile").unwrap();
    assert_eq!(compile.description(), "Compile selected source.");
    assert_eq!(
        compile.action_declarations().next().unwrap().origin(),
        compile_task.origin()
    );
    assert!(
        matches!(compile.actions().next().unwrap().selected_target(), CallableTarget::Bound(binding)
        if matches!(&binding.authority, BoundFunctionAuthority::Local {
            export: LocalExport::Exact(origin), ..
        } if *origin == compile_task.origin()))
    );

    let mut catalog =
        || session.discover_build_file_task_functions(&build, &InvocationControl::default());
    let cyclic = catalog().unwrap().into_plan(BuildPlanConfiguration {
        default_tasks: &[],
        dependencies: &[
            BuildTaskDependencies {
                task: "package",
                depends_on: &["compile"],
            },
            BuildTaskDependencies {
                task: "compile",
                depends_on: &["package"],
            },
        ],
    });
    assert!(matches!(cyclic, Err(BuildPlanError::DependencyCycle)));
    let missing = catalog().unwrap().into_plan(BuildPlanConfiguration {
        default_tasks: &["absent-capability"],
        dependencies: &[],
    });
    assert!(
        matches!(missing, Err(BuildPlanError::UnknownTaskName(name)) if name == "absent-capability")
    );

    let mut other_session = RunMatSession::with_options(false, false).expect("other session");
    let other_runtime =
        other_session.execution_runtime_context(unit.revision().program_revision.clone());
    assert!(!plan.is_issued_in(&other_runtime));
    let Err(error) =
        other_session.admit_build_task_functions(&build, functions, &InvocationControl::default())
    else {
        panic!("a live handle from another session cannot select a build task");
    };
    assert!(
        error
            .to_string()
            .contains("not local to the selected session"),
        "{error}"
    );

    // This is the ordinary exact compiler invocation seam, with a scalar
    // test input. A language-level TaskContext and runner are separate.
    let output = session
        .invoke_executable(
            unit,
            ProcedureInvocation {
                target: ProcedureTarget::SemanticFunction(compile_task.origin().function),
                arguments: vec![Value::Num(40.0)].into(),
                requested_outputs: 1,
            },
            &InvocationControl::default(),
        )
        .await
        .expect("invoke the exact selected compiler body");
    assert_eq!(output.as_slice(), &[Value::Num(42.0)]);

    #[cfg(not(target_arch = "wasm32"))]
    {
        use runmat_core::build_tool::{BuildProjectAssociation, BuildProjectLayout};

        let directory = tempfile::tempdir().expect("build file fixture folder");
        let project_root = directory.path().canonicalize().unwrap();
        let nested = project_root.join("untracked");
        std::fs::create_dir(&nested).unwrap();
        let path = nested.join("metadata_file.m");
        let text = SOURCE.replace(
            "handles = localfunctions();",
            "handles = 0; error('catalog must not run the build file constructor');",
        );
        std::fs::write(&path, &text).expect("write selected build file");
        let control = InvocationControl::default();
        std::fs::write(project_root.join("runmat.toml"), "[project]\n").unwrap();
        let unassociated = session
            .select_build_file_source(Some(&path), &control)
            .await
            .expect("read a selected BuildFile outside MATLAB projects");
        assert!(matches!(
            unassociated.project_association(),
            BuildProjectAssociation::Absent
        ));

        let marker = project_root.join("RealProject.prj");
        let store = project_root.join("resources/project");
        std::fs::create_dir_all(&store).unwrap();
        let definition = store.join("Project.xml");
        let marker_bytes = br#"<?xml version="1.0" encoding="UTF-8"?><MATLABProject xmlns="http://www.mathworks.com/MATLABProjectFile"/>"#;
        let fixed = br#"<Info MetadataType="fixedPathV2"/>"#;
        let distributed = br#"<Info MetadataType="distributed"/>"#;
        std::fs::write(&marker, marker_bytes).unwrap();
        std::fs::write(&definition, fixed).unwrap();
        let fixed_names = store.join("root");
        std::fs::create_dir(&fixed_names).unwrap();
        let pointer = br#"<Info location="ProjectData" type="Info"/>"#;
        let fixed_name = br#"<Info Name="Original &amp; captured"/>"#;
        std::fs::write(fixed_names.join("record_sp.xml"), pointer).unwrap();
        let name_path = fixed_names.join("record_sd.xml");
        std::fs::write(&name_path, fixed_name).unwrap();
        let startup_pointer = br#"<Info location="Root" type="EntryPoints"/>"#;
        std::fs::write(fixed_names.join("startupsp.xml"), startup_pointer).unwrap();
        let entry_store = store.join("startups");
        std::fs::create_dir(&entry_store).unwrap();
        let scripts = project_root.join("Scripts");
        std::fs::create_dir(&scripts).unwrap();
        let first_source = b"error('startup source is not executed by descriptor capture');\n";
        let second_source = b"error('second startup source is also inert');\n";
        let first_path = scripts.join("z-first.m");
        std::fs::write(&first_path, first_source).unwrap();
        std::fs::write(scripts.join("a-second.m"), second_source).unwrap();
        let first_pointer = br#"<Info location="first" type="EntryPoint"/>"#;
        let first_definition = br#"<Info Type="StartUp" File="Scripts/z-first.m"/>"#;
        let second_definition = br#"<Info Type="StartUp" File="Scripts/a-second.m"><Extension Name="StartUpPrev" Value="first"/></Info>"#;
        std::fs::write(entry_store.join("zp.xml"), first_pointer).unwrap();
        std::fs::write(entry_store.join("zd.xml"), first_definition).unwrap();
        std::fs::write(
            entry_store.join("ap.xml"),
            br#"<Info location="second" type="EntryPoint"/>"#,
        )
        .unwrap();
        std::fs::write(entry_store.join("ad.xml"), second_definition).unwrap();
        std::fs::write(
            entry_store.join("basicp.xml"),
            br#"<Info location="shortcut" type="EntryPoint"/>"#,
        )
        .unwrap();
        std::fs::write(
            entry_store.join("basicd.xml"),
            br#"<Info Type="Basic" File="no-such-shortcut.slx"/>"#,
        )
        .unwrap();
        let source = session
            .select_build_file_source(Some(&path), &control)
            .await
            .unwrap();
        std::fs::write(&definition, distributed).unwrap();
        std::fs::write(&name_path, br#"<Info Name="Replaced"/>"#).unwrap();
        std::fs::write(
            &first_path,
            b"error('this replacement is not the original');",
        )
        .unwrap();
        let distributed_name = br#"<Info Name="Distributed name"/>"#;
        std::fs::write(store.join("ProjectData.type.Info.xml"), distributed_name).unwrap();
        let captured = session
            .compile_selected_build_file_source(source, &control)
            .await
            .expect("compile the original selected source and association");
        assert_eq!(
            captured.captured_path(),
            Some(path.canonicalize().unwrap().as_path())
        );

        std::fs::write(
            &path,
            text.replace("Compile selected source.", "Replacement help."),
        )
        .expect("replace the path after selection");
        let earlier = session
            .discover_build_file_task_functions(&captured, &control)
            .expect("original file stays selected, and primary is never called");
        let earlier = earlier
            .into_plan(BuildPlanConfiguration::default())
            .unwrap();
        // RootFolder is the BuildFile folder in ordinary spelling, without
        // the verbatim prefix canonicalize adds on Windows.
        let root =
            runmat_filesystem::ordinary_host_path(path.canonicalize().unwrap().parent().unwrap());
        assert_eq!(earlier.root_folder(), Some(root.as_path()));
        let Some(BuildProjectAssociation::Present(project)) = earlier.project_association() else {
            panic!("the descendant BuildFile belongs to the selected MATLAB project");
        };
        assert!(std::ptr::eq(
            earlier.project_association().unwrap(),
            captured.project_association().unwrap()
        ));
        assert_eq!(project.root(), project_root.as_path());
        assert_eq!(project.marker(), marker.as_path());
        assert_eq!(project.layout(), BuildProjectLayout::FixedPathMultiFile);
        assert_eq!(
            project.definition_digest(),
            runmat_execution::Digest::sha256(fixed)
        );
        let name = project
            .name_evidence()
            .expect("retain the original fixed-path name");
        assert_eq!(name.text(), "Original & captured");
        assert_eq!(
            name.definition_digest(),
            runmat_execution::Digest::sha256(fixed_name)
        );
        assert_eq!(
            name.pointer_digest(),
            Some(runmat_execution::Digest::sha256(pointer))
        );
        let project_runtime = session
            .execution_runtime_context(captured.executable().revision().program_revision.clone());
        let startup = project.captured_startup_inputs(&project_runtime).unwrap();
        let [first, second] = startup else {
            panic!("only the two startup files belong to the recorded sequence");
        };
        let first_relative = std::path::Path::new("Scripts").join("z-first.m");
        assert_eq!(first.path(), first_relative.as_path());
        assert_eq!(first.source(), first_source);
        assert_eq!(
            first.source_digest(),
            runmat_execution::Digest::sha256(first_source)
        );
        assert_eq!(
            first.pointer_digest(),
            runmat_execution::Digest::sha256(first_pointer)
        );
        assert_eq!(
            first.definition_digest(),
            runmat_execution::Digest::sha256(first_definition)
        );
        let second_relative = std::path::Path::new("Scripts").join("a-second.m");
        assert_eq!(second.path(), second_relative.as_path());
        assert_eq!(second.source(), second_source);
        assert!(project.captured_startup_inputs(&other_runtime).is_err());
        assert!(
            earlier
                .select_captured_project(&project_runtime)
                .unwrap()
                .is_none(),
            "the ordinary host cannot infer a live project from the valid descriptor"
        );
        assert!(
            earlier.select_captured_project(&other_runtime).is_err(),
            "a foreign session cannot select the retained project"
        );
        assert_eq!(
            earlier.task("compile").unwrap().description(),
            "Compile selected source."
        );
        let fresh = session
            .capture_build_file(&path, &control)
            .await
            .expect("capture replacement");
        let Some(BuildProjectAssociation::Present(distributed_project)) =
            fresh.project_association()
        else {
            panic!("the rewritten layout must be captured as a new project observation");
        };
        assert_eq!(distributed_project.layout(), BuildProjectLayout::MultiFile);
        let name = distributed_project.name_evidence().unwrap();
        assert_eq!(name.text(), "Distributed name");
        assert_eq!(
            name.definition_digest(),
            runmat_execution::Digest::sha256(distributed_name)
        );
        assert_eq!(name.pointer_digest(), None);
        assert!(distributed_project
            .captured_startup_inputs(&project_runtime)
            .is_err());
        assert_eq!(
            fresh.task_declarations()[0].description(),
            Some("Replacement help.")
        );
        assert_ne!(
            fresh.task_declarations()[0].origin(),
            earlier
                .task("compile")
                .unwrap()
                .action_declarations()
                .next()
                .unwrap()
                .origin()
        );
        let monolithic = br#"<project MetadataType="monolithic"><Info Location="Other"><Info Name="wrong"/></Info><Info Location="ProjectData"><Info Name="Demo"/></Info></project>"#;
        std::fs::write(&definition, monolithic).unwrap();
        let single_file = session
            .select_build_file_source(Some(&path), &control)
            .await
            .unwrap();
        let BuildProjectAssociation::Present(single_file) = single_file.project_association()
        else {
            panic!("the monolithic project must be captured");
        };
        assert_eq!(single_file.layout(), BuildProjectLayout::SingleFile);
        let name = single_file.name_evidence().unwrap();
        assert_eq!(name.text(), "Demo");
        assert_eq!(
            name.definition_digest(),
            runmat_execution::Digest::sha256(monolithic)
        );
        assert_eq!(name.pointer_digest(), None);

        std::fs::write(&definition, fixed).unwrap();
        std::fs::write(entry_store.join("zd.xml"), br#"<Info Type="StartUp" File="Scripts/z-first.m"><Extension Name="StartUpPrev" Value="HEAD"/></Info>"#).unwrap();
        let explicit_head = session
            .select_build_file_source(Some(&path), &control)
            .await
            .unwrap();
        let BuildProjectAssociation::Present(explicit_head) = explicit_head.project_association()
        else {
            panic!("the fixed-path project association remains available");
        };
        assert_eq!(
            explicit_head
                .captured_startup_inputs(&project_runtime)
                .unwrap()
                .len(),
            2
        );
        for invalid_first in [
            br#"<Info Type="StartUp" File="Scripts/z-first.m"><Extension Name="StartUpPrev" Value="second"/></Info>"#.as_slice(),
            br#"<Info Type="StartUp" File="../outside.m"/>"#.as_slice(),
            br#"<Info Type="StartUp" File="Scripts/data.mat"/>"#.as_slice(),
        ] {
            std::fs::write(entry_store.join("zd.xml"), invalid_first).unwrap();
            let invalid_startup = session.select_build_file_source(Some(&path), &control).await.unwrap();
            let BuildProjectAssociation::Present(invalid_startup) = invalid_startup.project_association() else {
                panic!("invalid startup must not erase a verified project association");
            };
            assert!(invalid_startup.captured_startup_inputs(&project_runtime).is_err());
            assert!(invalid_startup.name_evidence().is_some());
        }
        std::fs::remove_file(fixed_names.join("startupsp.xml")).unwrap();
        let empty_startup = session
            .select_build_file_source(Some(&path), &control)
            .await
            .unwrap();
        let BuildProjectAssociation::Present(empty_startup) = empty_startup.project_association()
        else {
            panic!("no startup collection is a completed empty observation");
        };
        assert!(empty_startup
            .captured_startup_inputs(&project_runtime)
            .unwrap()
            .is_empty());
        std::fs::write(fixed_names.join("duplicatep.xml"), pointer).unwrap();
        std::fs::write(fixed_names.join("duplicated.xml"), fixed_name).unwrap();
        let duplicate = session
            .select_build_file_source(Some(&path), &control)
            .await
            .unwrap();
        assert!(matches!(duplicate.project_association(),
            BuildProjectAssociation::Present(project) if project.name_evidence().is_none()));
        std::fs::write(&marker, br#"<MATLABProject xmlns="urn:unrelated"/>"#).unwrap();
        let invalid = session
            .select_build_file_source(Some(&path), &control)
            .await
            .unwrap();
        assert!(
            matches!(invalid.project_association(), BuildProjectAssociation::Unavailable(error)
            if error.path() == marker.as_path() && error.cause().kind() == std::io::ErrorKind::InvalidData)
        );

        use runmat_core::build_tool::{BuildToolAction, BuildToolOutcome};
        use runmat_runtime::context::MatlabProjectLoadState;
        std::fs::remove_file(fixed_names.join("duplicatep.xml")).unwrap();
        std::fs::remove_file(fixed_names.join("duplicated.xml")).unwrap();
        std::fs::write(&marker, marker_bytes).unwrap();
        std::fs::write(store.join("rootp.xml"), b"<Info/>").unwrap();
        std::fs::write(&name_path, fixed_name).unwrap();
        std::fs::write(fixed_names.join("startupsp.xml"), startup_pointer).unwrap();
        std::fs::write(entry_store.join("zd.xml"), first_definition).unwrap();
        let opening_first = b"order_of_startup = 'first'; fid = fopen('startup-receipt.txt', 'w'); assert(fid >= 0); fprintf(fid, 'first '); fclose(fid);";
        let opening_second = b"assert(strcmp(order_of_startup, 'first')); fid = fopen('startup-receipt.txt', 'a'); assert(fid >= 0); fprintf(fid, 'second'); fclose(fid);";
        std::fs::write(&first_path, opening_first).unwrap();
        std::fs::write(scripts.join("a-second.m"), opening_second).unwrap();
        let buildfile = nested.join("buildfile.m");
        std::fs::write(
            nested.join("authoring-relative-canary.txt"),
            b"selected build root",
        )
        .unwrap();
        let author_and_task = r#"
function plan = buildfile()
plan = buildplan(localfunctions);
assert(isLoaded(plan.Project) && ~plan.Project.ReadOnly);
assert(strcmp(fileread('authoring-relative-canary.txt'), 'selected build root'));
assert(strcmp(plan.Project.Name, 'Original & captured'));
assert(strcmp(fileread(fullfile(plan.Project.RootFolder, 'startup-receipt.txt')), 'first second'));
plan.DefaultTasks = "verify";
end
function verifyTask(context)
assert(isLoaded(context.Plan.Project));
end
"#;
        std::fs::write(&buildfile, author_and_task).unwrap();
        let receipt = project_root.join("startup-receipt.txt");
        let unhandled_settings = fixed_names.join("environmentp.xml");
        std::fs::write(
            &unhandled_settings,
            br#"<Info location="Root" type="WorkingFolders"/>"#,
        )
        .unwrap();
        let unsupported = session
            .select_build_file_source(Some(&buildfile), &control)
            .await
            .unwrap();
        assert!(session
            .execute_captured_build_tool_with_project_open(
                unsupported,
                BuildToolAction::List,
                &control
            )
            .await
            .is_err());
        assert!(!receipt.exists());
        assert!(session.selected_native_build_project().is_none());
        std::fs::remove_file(unhandled_settings).unwrap();

        let cancelled = session
            .select_build_file_source(Some(&buildfile), &control)
            .await
            .unwrap();
        let stop = runmat_execution::CancellationSource::new();
        stop.cancel(runmat_execution::CancellationReason::User);
        let cancelled_control = InvocationControl::default().with_cancellation(stop.token());
        assert!(session
            .execute_captured_build_tool_with_project_open(
                cancelled,
                BuildToolAction::List,
                &cancelled_control
            )
            .await
            .is_err());
        assert!(!receipt.exists());
        assert!(session.selected_native_build_project().is_none());

        let to_open = session
            .select_build_file_source(Some(&buildfile), &control)
            .await
            .unwrap();
        std::fs::write(
            &first_path,
            b"error('Fixture:StartupFailed','fixture replacement startup failure');",
        )
        .unwrap();
        assert!(matches!(
            session
                .execute_captured_build_tool_with_project_open(
                    to_open,
                    BuildToolAction::Run(Vec::new()),
                    &control
                )
                .await
                .unwrap(),
            BuildToolOutcome::Ran
        ));
        assert_eq!(std::fs::read_to_string(&receipt).unwrap(), "first second");
        let open = session
            .selected_native_build_project()
            .expect("BuildTool leaves its owner open");
        assert_eq!(
            open.read(&project_runtime).unwrap().state.load_state,
            MatlabProjectLoadState::Open
        );
        session.close_selected_native_build_project().unwrap();
        assert!(open.read(&project_runtime).is_err());
        assert!(session.selected_native_build_project().is_none());
        std::fs::remove_file(&receipt).unwrap();

        let failing = session
            .select_build_file_source(Some(&buildfile), &control)
            .await
            .unwrap();
        let Err(error) = session
            .execute_captured_build_tool_with_project_open(failing, BuildToolAction::List, &control)
            .await
        else {
            panic!("failed startup must prevent BuildFile authoring");
        };
        let runmat_core::RunError::Runtime(error) = error else {
            panic!("expected the original startup runtime error");
        };
        assert_eq!(error.identifier(), Some("Fixture:StartupFailed"));
        assert_eq!(error.message(), "fixture replacement startup failure");
        assert_eq!(error.context.builtin.as_deref(), Some("error"));
        assert!(!receipt.exists());
        assert!(session.selected_native_build_project().is_none());

        std::fs::write(&first_path, opening_first).unwrap();
        let planned = r#"
function plan = buildfile()
plan = buildplan(localfunctions);
end
function verifyTask(context)
assert(isLoaded(context.Plan.Project));
end
function failTask(context)
assert(isLoaded(context.Plan.Project));
error('fixture opened task failure');
end
"#;
        std::fs::write(&buildfile, planned).unwrap();
        for (task, success) in [("verify", true), ("fail", false)] {
            let file = session
                .capture_build_file(&buildfile, &control)
                .await
                .unwrap();
            let plan = session
                .author_selected_build_file(&file, &control)
                .await
                .unwrap();
            let result = session
                .run_selected_build_plan_with_project_open(&file, &plan, &[task], &control)
                .await;
            if !success {
                assert!(result
                    .as_ref()
                    .unwrap_err()
                    .to_string()
                    .contains("fixture opened task failure"));
            } else {
                result.unwrap();
            }
            let BuildProjectAssociation::Present(capture) = file.project_association().unwrap()
            else {
                panic!("temporary run retains the capture");
            };
            let retired = capture
                .retained_local_project()
                .expect("a real temporary opening was selected");
            assert!(retired.read(&project_runtime).is_err());
            assert!(session.selected_native_build_project().is_none());
        }

        let outside = tempfile::tempdir().unwrap();
        let buildfile = outside.path().join("buildfile.m");
        std::fs::write(
            outside.path().join("loaded-authoring-canary.txt"),
            "selected BuildFile directory",
        )
        .unwrap();
        std::fs::write(&buildfile, r#"
function plan = buildfile()
assert(strcmp(fileread('loaded-authoring-canary.txt'),'selected BuildFile directory'));
plan = buildplan(localfunctions);
assertNoProject(plan);
plan.DefaultTasks = "verify";
plan("verify") = plan("verify");
assertNoProject(plan);
try
    plan.Project = [];
    error('the Project assignment unexpectedly succeeded');
catch e
    assert(strcmp(e.identifier,'RunMat:PropertyPrivateAccess') || strcmp(e.identifier,'RunMat:PropertyReadOnly'));
end
assertNoProject(plan);
end
function verifyTask(context)
assertNoProject(context.Plan);
end
function retainedTask(context)
assert(strcmp(context.Task.Name,'aliased'));
assert(strcmp(context.Task.Description,'edited after load'));
fid = fopen('retained-plan-receipt.txt','w');
assert(fid >= 0);
fprintf(fid,'original BuildFile action');
fclose(fid);
end
function assertNoProject(plan)
project = plan.Project;
assert(isempty(project));
assert(isa(project,'matlab.project.Project'));
assert(isa(project,'handle'));
end
"#).unwrap();
        let file = session
            .capture_build_file(&buildfile, &control)
            .await
            .unwrap();
        assert!(matches!(
            file.project_association(),
            Some(BuildProjectAssociation::Absent)
        ));
        let plan = session
            .author_selected_build_file(&file, &control)
            .await
            .unwrap();
        assert!(matches!(
            plan.project_association(),
            Some(BuildProjectAssociation::Absent)
        ));
        session
            .run_selected_build_plan(&file, &plan, &[], &control)
            .await
            .unwrap();

        let child = outside.path().join("child");
        std::fs::create_dir(&child).unwrap();
        let scope =
            runmat_filesystem::CapturedReadScope::capture_selected(&[child.as_path()], None)
                .unwrap()
                .0;
        let absent = scope
            .run_with_default_directory(
                &child,
                session.load_selected_build_plan_value(None, &control),
            )
            .await
            .unwrap();
        let absent = absent.unwrap_err();
        assert!(
            matches!(absent, runmat_core::RunError::Runtime(error)
            if error.identifier() == Some("RunMat:BuildTool:SelectedBuildFile")
                && error.message().contains(&child.join(".").join("buildfile.m").display().to_string())),
            "Plan.load() must diagnose the missing current-folder BuildFile"
        );
        let loaded = session
            .load_selected_build_plan_value(Some(outside.path()), &control)
            .await
            .unwrap();
        let Value::Object(initial) = loaded.value() else {
            panic!("the selected loader must return a language Plan");
        };
        assert!(initial.is_class(runmat_types::standard::BUILD_PLAN));
        assert!(initial.loaded_build_plan_lease().is_some());
        let root_only = initial.property("RootFolder").unwrap().clone();
        let original_bytes = std::fs::read(&buildfile).unwrap();
        let mut detached =
            runmat_value::UnboundedObjectBuilder::new(runmat_types::standard::BUILD_PLAN);
        for (field, value) in initial.properties().iter() {
            detached.insert(field.to_owned(), value.clone());
        }
        let same_properties_without_authority = Value::Object(detached.finish());
        std::fs::write(&buildfile, "error('a loaded Plan reopened its BuildFile');").unwrap();
        let edit = session
            .compile_executable_unit(
                ExecutableSource::new(
                    "loaded-plan-edit",
                    "retainedEdit.m",
                    r#"
function plan = retainedEdit(plan)
plan("aliased") = plan("retained");
plan("aliased").Description = "edited after load";
plan.DefaultTasks = "aliased";
assert(strcmp(plan("aliased").Description,'edited after load'));
try
    plan.DefaultTasks = "unknown";
    error('invalid defaults accepted');
catch e
    assert(strcmp(e.identifier,'RunMat:BuildTool:PlanAuthoring'));
end
assert(strcmp(plan.DefaultTasks,'aliased'));
end
"#,
                ),
                None,
            )
            .await
            .unwrap();
        let mut edit_call =
            ProcedureInvocation::function("retainedEdit", vec![loaded.value().clone()]);
        edit_call.requested_outputs = 1;
        let edited = session
            .invoke_executable(&edit, edit_call, &control)
            .await
            .unwrap();
        let [edited] = edited.as_slice() else {
            panic!("the loaded Plan edit must return a successor value");
        };
        assert_ne!(
            initial.property("DefaultTasks"),
            match edited {
                Value::Object(value) => value.property("DefaultTasks"),
                _ => None,
            }
        );
        let mut foreign = RunMatSession::with_options(false, false).unwrap();
        assert!(foreign
            .observe_loaded_build_plan(edited, &[], &[], &control)
            .await
            .is_err());
        assert!(session
            .observe_loaded_build_plan(&root_only, &[], &[], &control)
            .await
            .is_err());
        let detached = session
            .observe_loaded_build_plan(&same_properties_without_authority, &[], &[], &control)
            .await
            .unwrap_err();
        assert!(matches!(detached, runmat_core::RunError::Runtime(error)
            if error.identifier() == Some("RunMat:BuildTool:SelectedBuildFile")
                && error.message() == "the Plan does not retain an admitted BuildFile"));
        let receipt = session
            .observe_loaded_build_plan(edited, &[], &[], &control)
            .await
            .unwrap();
        assert!(receipt
            .tasks()
            .iter()
            .map(|task| task.name.as_str())
            .eq(["aliased"]));
        assert!(matches!(
            &receipt.tasks()[0].outcome,
            runmat_core::build_tool::BuildTaskRunOutcome::Completed
        ));
        assert_eq!(
            std::fs::read_to_string(outside.path().join("retained-plan-receipt.txt")).unwrap(),
            "original BuildFile action"
        );
        assert!(runmat_runtime::execution::value_codec::encode_durable_value(edited).is_err());
        // The language route must borrow a new foreground frame to run a
        // value loaded by an earlier request. Its original frame has ended.
        std::fs::remove_file(outside.path().join("retained-plan-receipt.txt")).unwrap();
        std::fs::write(&buildfile, original_bytes).unwrap();
        let escaped = buildfile.to_str().unwrap().replace('\'', "''");
        let workspace = session.workspace_handle();
        let request = |text| {
            runmat_core::abi::ExecutionRequest::for_source(
                runmat_core::abi::SourceInput::Text {
                    name: "<plan-fixture>".into(),
                    text,
                },
                runmat_parser::CompatMode::Matlab,
                runmat_core::abi::HostExecutionPolicy::default(),
                workspace,
            )
        };
        session
            .execute_request(request(format!(
                "loadedPlan = matlab.buildtool.Plan.load('{escaped}');"
            )))
            .await
            .result
            .unwrap();
        std::fs::write(
            &buildfile,
            "error('a loaded language Plan reopened its BuildFile');",
        )
        .unwrap();
        session
            .execute_request(request(
                r#"
loadedPlan("aliased") = loadedPlan("retained");
loadedPlan("aliased").Description = "edited after load";
loadedPlan.DefaultTasks = "aliased";
try
    invalid = run(loadedPlan, "Skip", {'aliased'});
    error('positional task arguments were treated as a named option');
catch e
    assert(strcmp(e.identifier,'RunMat:buildplan:RunOptionsUnavailable'));
end
skipped = run(loadedPlan, Skip={'aliased'});
assert(~skipped.Failed && numel(skipped.TaskResults)==1);
assert(strcmp(skipped.TaskResults(1).Name,'aliased') && skipped.TaskResults(1).Skipped);
try
    invalid = loadedPlan.run("Skip", {'aliased'});
    error('dotted positional task arguments were treated as an option');
catch e
    assert(strcmp(e.identifier,'RunMat:buildplan:RunOptionsUnavailable'));
end
omittedTasks = cell(1,0);
dotted = loadedPlan.run(omittedTasks{:}, Skip={'aliased'});
assert(~dotted.Failed && numel(dotted.TaskResults)==1 && dotted.TaskResults(1).Skipped);
stored = struct('run',[10,20,30]);
assert(stored.run(end)==30);
"#
                .to_owned(),
            ))
            .await
            .result
            .unwrap();
        assert!(!outside.path().join("retained-plan-receipt.txt").exists());
        session
            .execute_request(request(
                r#"
result = run(loadedPlan);
assert(isa(result,'matlab.buildtool.BuildResult') && ~result.Failed);
"#
                .to_owned(),
            ))
            .await
            .result
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(outside.path().join("retained-plan-receipt.txt")).unwrap(),
            "original BuildFile action"
        );
        let denied = session
            .load_selected_build_plan_value(Some(&nested.join("buildfile.m")), &control)
            .await
            .unwrap_err();
        assert!(matches!(denied, runmat_core::RunError::Runtime(error)
            if error.identifier() == Some("RunMat:buildplan:ProjectUnavailable")));
        assert!(session.selected_native_build_project().is_none());
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn captured_leaf_task_receives_typed_context_and_original_read_scope() {
    use runmat_core::build_tool::{BuildTaskRunOutcome, BuildToolAction, BuildToolOutcome};
    use runmat_parser::{
        build_tool::parse_build_tool_arguments, parse_with_options, CompatMode, Expr,
        ParserOptions, Stmt,
    };
    use std::{path::Path, sync::Arc};

    fn result_fields(value: &Value) -> (&runmat_value::ObjectInstance, &runmat_value::ObjectArray) {
        let Value::Object(build) = value else {
            panic!("expected a scalar BuildResult value");
        };
        assert!(build.is_class(runmat_types::standard::BUILD_RESULT));
        let Some(Value::ObjectArray(tasks)) = build.property("TaskResults") else {
            panic!("expected the typed TaskResult row");
        };
        assert!(tasks
            .class_name()
            .is(runmat_types::standard::BUILD_TASK_RESULT));
        (build, tasks)
    }

    fn result_task(value: &Value) -> &runmat_value::ObjectInstance {
        let Value::Object(task) = value else {
            panic!("expected a TaskResult value");
        };
        assert!(task.is_class(runmat_types::standard::BUILD_TASK_RESULT));
        assert_eq!(task.property("UpToDate"), Some(&Value::Bool(false)));
        task
    }

    fn assert_duration(value: &Value, recorded: std::time::Duration) {
        let Value::Object(duration) = value else {
            panic!("expected a duration scalar");
        };
        assert!(duration.is_class(runmat_types::standard::DURATION));
        let Some(Value::Tensor(days)) = duration.property(runmat_builtins::DURATION_DAYS_PROPERTY)
        else {
            panic!("expected the canonical duration backing");
        };
        assert_eq!(days.shape(), &[1, 1]);
        assert_eq!(
            days.numeric_value_at(0),
            Some(runmat_value::NumericScalar::F64(
                recorded.as_secs_f64() / 86_400.0
            ))
        );
    }

    fn assert_empty_skip_reason(task: &runmat_value::ObjectInstance) {
        let Some(Value::ObjectArray(reason)) = task.property("SkipReason") else {
            panic!("expected a typed empty enumeration");
        };
        assert!(reason
            .class_name()
            .is(runmat_types::standard::BUILD_TASK_SKIP_REASON));
        assert!(reason.is_empty());
    }

    fn assert_skip_reason(task: &runmat_value::ObjectInstance, member: &str) {
        let Some(Value::Object(reason)) = task.property("SkipReason") else {
            panic!("expected a typed scalar enumeration member");
        };
        assert!(reason.is_class(runmat_types::standard::BUILD_TASK_SKIP_REASON));
        assert_eq!(
            reason.property("__enum_member__"),
            Some(&Value::string(member))
        );
    }

    let _serial = runmat_filesystem::provider_override_lock();
    let original = Arc::new(runmat_filesystem::MemoryFsProvider::with_current_dir(
        "/workspace",
    ));
    let source = br#"
function plan = buildfile()
plan = buildplan(localfunctions);
try
    ignored = plan.Project;
    error('an unavailable filesystem view returned a Project value');
catch e
    assert(strcmp(e.identifier,'RunMat:buildplan:ProjectUnavailable'));
end
task = plan("generate");
assert(isa(task,'matlab.buildtool.Task'));
assert(~isa(task,'handle'));
assert(strcmp(task.Name,'generate'));
assert(strcmp(plan("generate").Name,'generate'));
try
    missing = plan("absent");
    error('an unknown task name was accepted');
catch e
    assert(strcmp(e.identifier,'RunMat:buildplan:UnknownTask'));
end
try
    numeric = plan(1);
    error('a numeric selector was accepted');
catch e
    assert(strcmp(e.identifier,'RunMat:buildplan:InvalidTaskSubscript'));
end
task.Description = 'Detached description';
assert(~strcmp(plan("generate").Description,task.Description));
plan("generate") = task;
assert(strcmp(plan("generate").Description,'Detached description'));
alternate = buildplan({@checkTask; @afterCheck; @generateTask});
listed = alternate.Tasks;
assert(numel(listed) == 2);
assert(strcmp(listed(1).Name,'check'));
assert(strcmp(listed(2).Name,'generate'));
emptyList = buildplan({});
assert(isempty(emptyList.Tasks));
plan("package") = alternate("check");
plan("verify") = alternate("check");
assert(strcmp(plan("package").Name,'package'));
assert(strcmp(plan("verify").Name,'verify'));
replacement = plan("package");
actions = replacement.Actions;
assert(strcmp(actions(1).Name,'checkTask'));
plan("package").Dependencies = {'generate'};
try
    plan("generate").Dependencies = "package";
    error('a dependency cycle was accepted');
catch e
    assert(strcmp(e.identifier,'RunMat:BuildTool:PlanAuthoring'));
end
assert(isempty(plan("generate").Dependencies));
empty = buildplan;
assert(isempty(empty.Tasks));
assert(isempty(empty.DefaultTasks));
assert(strcmp(empty.RootFolder,'/workspace'));
empty("generate") = plan("generate");
fence = matlab.buildtool.Task();
assert(isempty(fence.Actions));
assert(isempty(fence.Dependencies));
assert(strcmp(fence.Description,''));
fence.Dependencies = "generate";
empty("fence") = fence;
captured = "generate";
try
    foreign = matlab.buildtool.Task(Actions=@sin);
    error('an ambient builtin handle was accepted as a selected action');
catch e
    assert(strcmp(e.identifier,'RunMat:buildplan:InvalidTaskActions') || ...
        strcmp(e.identifier,'RunMat:BuildTool:SelectedTaskFunction'));
end
replacement = matlab.buildtool.Task(Description="Checked constructor",Dependencies="fence",Actions={@(context) checkCaptured(context,captured),@afterCheck});
assert(strcmp(replacement.Name,''));
assert(strcmp(replacement.Description,'Checked constructor'));
assert(numel(replacement.Actions) == 2);
replacement.Actions = replacement.Actions;
firstAction = replacement.Actions(1);
single = matlab.buildtool.Task(Description="Checked constructor",Dependencies="fence");
single.Actions(end+1) = @afterCheck;
assert(isa(single.Actions,'matlab.buildtool.TaskAction'));
assert(isequal(size(single.Actions),[1 1]));
single.Actions(1) = firstAction;
empty("package") = single;
empty("package").Actions(end+1) = @afterCheck;
assert(numel(single.Actions) == 1);
assert(isequal(size(empty("package").Actions), [1 2]));
assert(strcmp(empty("package").Actions(2).Name, 'afterCheck'));
try
    empty("package").Actions(end+2) = @afterCheck;
    error('a gap in the action row was accepted');
catch e
    assert(strcmp(e.identifier,'RunMat:buildplan:InvalidActionSubscript'));
end
try
    empty("package").Actions(end+1) = @sin;
    error('an ambient builtin became an indexed Task action');
catch e
    assert(strcmp(e.identifier,'RunMat:buildplan:InvalidTaskActions') || ...
        strcmp(e.identifier,'RunMat:BuildTool:SelectedTaskFunction'));
end
assert(isequal(size(empty("package").Actions),[1 2]));
empty("failure") = matlab.buildtool.Task(Actions={@failureTask,@afterCheck});
empty.DefaultTasks = {'package'};
plan = empty;
end
function observeTask(context)
assert(isa(context,'matlab.buildtool.TaskContext'));
assert(isa(context,'handle'));
assert(isa(context.Plan,'matlab.buildtool.Plan'));
assert(isa(context.Task,'matlab.buildtool.Task'));
assert(strcmp(context.Task.Name,'observe'));
assert(strcmp(context.Plan("observe").Name,'observe'));
actions = context.Task.Actions;
assert(isa(actions,'matlab.buildtool.TaskAction'));
assert(strcmp(actions(1).Name,'observeTask'));
assert(strcmp(context.Plan.RootFolder,'/workspace'));
assert(strcmp(pwd(),context.Plan.RootFolder));
assert(strcmp(fileread('marker.txt'),'original'));
writeDenied = false;
try
    cd('/workspace');
catch
    writeDenied = true;
end
assert(writeDenied);
end
function failureTask(context)
assert(strcmp(context.Task.Name,'failure'));
error('RunMat:BuildToolFixture:Failed','task failed');
end
function generateTask(context)
assert(strcmp(pwd(),context.Plan.RootFolder));
assert(strcmp(fileread('marker.txt'),'original'));
fid = fopen('outputs.txt','w');
assert(fid >= 0);
fprintf(fid,'generate');
fclose(fid);
cd('child');
assert(strcmp(pwd(),'/workspace/child'));
end
function checkTask(context)
assert(strcmp(pwd(),context.Plan.RootFolder));
assert(strcmp(fileread('outputs.txt'),'generate'));
fid = fopen('outputs.txt','a');
assert(fid >= 0);
fprintf(fid,' check');
fclose(fid);
end
function ok = checkCaptured(context,captured)
assert(strcmp(context.Task.Name,'package'));
assert(numel(context.Task.Actions) == 2);
assert(strcmp(fileread('outputs.txt'),captured));
checkTask(context);
ok = true;
end
function afterCheck(context)
assert(strcmp(fileread('outputs.txt'),'generate check'));
fid = fopen('outputs.txt','a');
assert(fid >= 0);
fprintf(fid,' after');
fclose(fid);
end
function packageTask(context)
assert(strcmp(pwd(),context.Plan.RootFolder));
assert(strcmp(fileread('outputs.txt'),'generate check'));
fid = fopen('outputs.txt','a');
assert(fid >= 0);
fprintf(fid,' package');
fclose(fid);
end
function blockedTask(context)
error('RunMat:BuildToolFixture:UnexpectedDependent','dependent callback ran');
end
function cascadeTask(context)
error('RunMat:BuildToolFixture:UnexpectedDependent','transitive dependent callback ran');
end
function argsPrerequisiteTask(context)
assert(nargin == 1 && strcmp(context.Task.Name,'argsPrerequisite'));
fid = fopen('task-args.txt','a');
assert(fid >= 0);
fprintf(fid,'prerequisite ');
fclose(fid);
end
function argsFirstTask(context,item,count)
writeArgs(context,item,count);
end
function argsSecondTask(context,item,count)
writeArgs(context,item,count);
end
function writeArgs(context,item,count)
assert(isa(context,'matlab.buildtool.TaskContext'));
assert(iscell(item) && isa(count,'uint16'));
assert(isscalar(item) && ischar(item{1}) && isscalar(count));
fid = fopen('task-args.txt','a');
assert(fid >= 0);
fprintf(fid,'%s=%s/%d ',context.Task.Name,item{1},count);
fclose(fid);
end
"#;
    original
        .write_project_path("/workspace/buildfile.m", source)
        .unwrap();
    original
        .write_project_path("/workspace/marker.txt", b"original")
        .unwrap();
    original
        .write_project_path(
            "/workspace/badbuild.m",
            b"function plan = badbuild()\nplan = buildplan({@sin});\nend\n",
        )
        .unwrap();
    original
        .create_dir_project_path("/workspace/child", true)
        .unwrap();
    let _provider = runmat_filesystem::replace_provider(original.clone());
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let control = InvocationControl::default();
    let command = parse_with_options(
        "buildtool -tasks -buildFile buildfile.m",
        ParserOptions::new(CompatMode::Matlab),
    )
    .unwrap();
    let [Stmt::ExprStmt(Expr::CommandCall(name, args, _), _, _)] = command.body.as_slice() else {
        panic!("expected the ordinary BuildTool command syntax");
    };
    assert_eq!(name, "buildtool");
    let build_tool_request = parse_build_tool_arguments(args).unwrap();
    let BuildToolOutcome::Listed(tasks) = session
        .execute_foreground_build_tool_command(build_tool_request.clone(), &control)
        .await
        .unwrap()
    else {
        panic!("the already-resolved listing command must not run tasks");
    };
    assert!(tasks
        .iter()
        .any(|task| { task.name == "package" && task.description == "Checked constructor" }));
    assert!(original
        .read_project_path("/workspace/outputs.txt")
        .is_err());
    let (read_only, _) =
        runmat_filesystem::CapturedReadScope::capture_selected(&[Path::new(".")], None).unwrap();
    // badbuild.m fails when authored. Execution authority must fail first.
    let source_only = read_only
        .run(session.select_build_file_source(Some(Path::new("badbuild.m")), &control))
        .await
        .unwrap()
        .unwrap();
    let Err(error) = session
        .execute_captured_build_tool(source_only, BuildToolAction::Run(Vec::new()), &control)
        .await
    else {
        panic!("an attenuated BuildFile capture must not authorize task execution");
    };
    assert!(matches!(error, runmat_core::RunError::Runtime(ref error)
        if error.message().contains("cannot derive execution authority")));

    let file = session
        .capture_build_file(Path::new("buildfile.m"), &control)
        .await
        .unwrap();
    assert!(matches!(file.project_association(),
        Some(runmat_core::build_tool::BuildProjectAssociation::Unavailable(error))
            if error.cause().kind() == std::io::ErrorKind::Unsupported));
    let plan = session
        .discover_build_file_task_functions(&file, &control)
        .unwrap()
        .into_plan(BuildPlanConfiguration {
            default_tasks: &["observe"],
            dependencies: &[],
        })
        .unwrap();
    // Default host discovery walks to the nearest BuildFile. The compile
    // handoff must retain the selected bytes across native project setup.
    runmat_filesystem::set_current_dir_async("/workspace/child")
        .await
        .unwrap();
    let graph_source = session
        .select_build_file_source(None, &control)
        .await
        .unwrap();
    assert_eq!(graph_source.path(), Path::new("/workspace/buildfile.m"));
    original
        .write_project_path("/workspace/buildfile.m", b"error('replacement');")
        .unwrap();
    let graph_file = session
        .compile_selected_build_file_source(graph_source, &control)
        .await
        .unwrap();
    original
        .write_project_path("/workspace/buildfile.m", source)
        .unwrap();
    runmat_filesystem::set_current_dir_async("/workspace")
        .await
        .unwrap();
    let foreign_handle_file = session
        .capture_build_file(Path::new("/workspace/badbuild.m"), &control)
        .await
        .unwrap();
    let Err(failure) = session
        .author_selected_build_file(&foreign_handle_file, &control)
        .await
    else {
        panic!("an external function must not become a BuildFile task");
    };
    assert!(
        matches!(&failure, runmat_core::RunError::Runtime(error)
        if error.identifier() == Some("RunMat:BuildTool:SelectedTaskFunction")),
        "{failure:?}"
    );
    let graph = session
        .discover_build_file_task_functions(&graph_file, &control)
        .unwrap()
        .into_plan(BuildPlanConfiguration {
            default_tasks: &["package", "check"],
            dependencies: &[
                BuildTaskDependencies {
                    task: "check",
                    depends_on: &["generate"],
                },
                BuildTaskDependencies {
                    task: "package",
                    depends_on: &["check", "generate"],
                },
                BuildTaskDependencies {
                    task: "blocked",
                    depends_on: &["failure"],
                },
                BuildTaskDependencies {
                    task: "cascade",
                    depends_on: &["blocked"],
                },
            ],
        })
        .unwrap();
    let other_capture = session
        .capture_build_file(Path::new("buildfile.m"), &control)
        .await
        .unwrap();
    assert!(session
        .invoke_selected_build_task_readonly(&other_capture, &plan, "observe", &control)
        .await
        .is_err());

    let unrelated = Arc::new(runmat_filesystem::MemoryFsProvider::with_current_dir(
        "/workspace",
    ));
    unrelated
        .write_project_path("/workspace/buildfile.m", source)
        .unwrap();
    unrelated
        .write_project_path("/workspace/marker.txt", b"wrong provider")
        .unwrap();
    unrelated.create_dir_project_path("/parent", true).unwrap();
    let _replacement = runmat_filesystem::replace_provider(unrelated.clone());
    session
        .invoke_selected_build_task_readonly(&file, &plan, "observe", &control)
        .await
        .unwrap();
    let failure = session
        .invoke_selected_build_task_readonly(&file, &plan, "failure", &control)
        .await
        .unwrap_err();
    assert!(matches!(failure, runmat_core::RunError::Runtime(error)
        if error.identifier() == Some("RunMat:BuildToolFixture:Failed")));
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    cancellation.cancel(runmat_execution::CancellationReason::User);
    let cancelled = InvocationControl::default().with_cancellation(cancellation.token());
    let Err(failure) = session.select_build_file_source(None, &cancelled).await else {
        panic!("a cancelled BuildFile lookup must not return source authority");
    };
    assert!(matches!(failure, runmat_core::RunError::Runtime(error)
        if error.identifier() == Some("RunMat:ExecutionCancelled")));
    let failure = session
        .invoke_selected_build_task_readonly(&file, &plan, "observe", &cancelled)
        .await
        .unwrap_err();
    assert!(matches!(failure, runmat_core::RunError::Runtime(error)
        if error.identifier() == Some("RunMat:ExecutionCancelled")));

    runmat_filesystem::set_current_dir_async("/parent")
        .await
        .unwrap();
    let mut ordinary = RunMatSession::with_options(false, false).unwrap();
    let standalone = ordinary
        .compile_executable_unit(
            ExecutableSource::new(
                "path:standalone-plan-fixture",
                "standalone.m",
                r#"
function [first, second] = standalone()
emptyTask = matlab.buildtool.Task();
assert(isa(emptyTask,'matlab.buildtool.Task'));
assert(isempty(emptyTask.Actions));
first = buildplan();
second = buildplan;
assert(isa(first,'matlab.buildtool.Plan'));
assert(isempty(first.Tasks));
assert(isempty(first.DefaultTasks));
assert(strcmp(first.RootFolder,'/parent'));
assert(strcmp(first.RootFolder,second.RootFolder));
emptyTask.Description = "Check the source";
first("check") = emptyTask;
first("other") = emptyTask;
first.DefaultTasks = 'check';
assert(strcmp(first("check").Description, "Check the source"));
assert(isstring(first.DefaultTasks));
assert(strcmp(first.DefaultTasks, "check"));
first.DefaultTasks = {'other'; 'check'};
assert(isequal(first.DefaultTasks, ["other", "check"]));
first.DefaultTasks = ["check"; "other"];
assert(isequal(first.DefaultTasks, ["check", "other"]));
failedDefaults = false;
try
    first.DefaultTasks = ["bad", "matrix"; "not", "a vector"];
catch
    failedDefaults = true;
end
assert(failedDefaults && isequal(first.DefaultTasks, ["check", "other"]));
assert(isempty(first("check").Actions));
assert(isempty(second.Tasks));
failed = false;
try
    first("check") = [];
catch
    failed = true;
end
assert(failed && strcmp(first("check").Description, "Check the source"));
end
"#,
            ),
            None,
        )
        .await
        .unwrap();
    let mut request = ProcedureInvocation::function("standalone", vec![]);
    request.requested_outputs = 2;
    let plans = ordinary
        .invoke_executable(&standalone, request, &control)
        .await
        .unwrap();
    let [first, second] = plans.as_slice() else {
        panic!("expected both standalone values");
    };
    let runtime =
        ordinary.execution_runtime_context(standalone.revision().program_revision.clone());
    let Err(error) = runtime
        .scope(session.execute_foreground_build_tool_command(build_tool_request, &control))
        .await
    else {
        panic!("a foreign active runtime must not issue a foreground BuildTool command");
    };
    assert!(matches!(error, runmat_core::RunError::Runtime(ref error)
        if error.message().contains("original idle foreground session")));
    let alias = (*first).clone();
    assert!(runtime.matches_authored_build_plan(first, &alias).unwrap());
    assert!(!runtime.matches_authored_build_plan(first, second).unwrap());
    assert!(session
        .run_selected_build_plan(&graph_file, &graph, &["generate", "unknown"], &control)
        .await
        .is_err());
    let failure = session
        .run_selected_build_plan(&graph_file, &graph, &[], &cancelled)
        .await
        .unwrap_err();
    assert!(matches!(failure, runmat_core::RunError::Runtime(error)
        if error.identifier() == Some("RunMat:ExecutionCancelled")));
    assert!(original
        .read_project_path("/workspace/outputs.txt")
        .is_err());
    // Calling the exact same executable directly cannot manufacture an
    // authoring capability; the BuildFile selection belongs to the host.
    let unit = graph_file.executable();
    let mut invocation = ProcedureInvocation::function("buildfile", vec![]);
    invocation.requested_outputs = 1;
    let failure = session
        .invoke_executable(unit, invocation, &control)
        .await
        .unwrap_err();
    assert!(matches!(failure, runmat_core::RunError::Runtime(error)
        if error.identifier() == Some("RunMat:buildplan:BuildFileRequired")));
    let edited_plan = session
        .author_selected_build_file(&graph_file, &control)
        .await
        .unwrap();
    assert!(edited_plan.default_tasks().eq(["package"]));
    assert!(edited_plan
        .task("package")
        .unwrap()
        .dependencies()
        .eq(["fence"]));
    assert_eq!(edited_plan.task("fence").unwrap().actions().len(), 0);
    assert_eq!(edited_plan.task("package").unwrap().actions().len(), 2);
    let observed = session
        .observe_selected_build_plan(&graph_file, &edited_plan, &[], &[], &control)
        .await
        .unwrap();
    assert!(observed
        .tasks()
        .iter()
        .map(|task| task.name.as_str())
        .eq(["generate", "fence", "package"]));
    assert!(observed.tasks().iter().all(|task| {
        matches!(&task.outcome, BuildTaskRunOutcome::Completed)
            && task.duration <= observed.duration()
    }));
    let result_runtime = session
        .execution_runtime_context(graph_file.executable().revision().program_revision.clone());
    assert!(
        observed.project_in(&runtime).is_err(),
        "foreign issuing session"
    );
    let projected = observed.project_in(&result_runtime).unwrap();
    let (build, tasks) = result_fields(projected.value());
    assert_eq!(build.property("Failed"), Some(&Value::Bool(false)));
    assert_duration(build.property("Duration").unwrap(), observed.duration());
    assert_eq!(tasks.shape(), &[1, 3]);
    for (task, record) in tasks.data().iter().zip(observed.tasks()) {
        let task = result_task(task);
        assert_eq!(task.property("Name"), Some(&Value::string(&record.name)));
        assert_eq!(task.property("Failed"), Some(&Value::Bool(false)));
        assert_eq!(task.property("Skipped"), Some(&Value::Bool(false)));
        assert_empty_skip_reason(task);
        assert_duration(task.property("Duration").unwrap(), record.duration);
    }
    let constructor = result_runtime
        .scope(runmat_runtime::create_class_object(
            runmat_types::standard::BUILD_RESULT.display_name().into(),
        ))
        .await
        .unwrap_err();
    assert_eq!(
        constructor.identifier(),
        Some("RunMat:BuildTool:SnapshotConstruction")
    );
    let durability =
        runmat_runtime::execution::value_codec::encode_durable_value(projected.value())
            .unwrap_err();
    assert!(durability
        .to_string()
        .contains("runner-issued build results"));
    let mat = runmat_runtime::call_builtin_async_in_context(
        &result_runtime,
        "saveobj",
        std::slice::from_ref(projected.value()),
    )
    .await
    .unwrap_err();
    assert!(mat.message().contains("runner-issued build results"));
    {
        let _scope = result_runtime.enter();
        assert!(
            runmat_runtime::class_registry::class_has_enumeration_member(
                &runmat_types::standard::BUILD_TASK_SKIP_REASON.owned(),
                "UpToDate",
            )
        );
        assert!(
            !runmat_runtime::class_registry::class_has_enumeration_member(
                &runmat_types::standard::BUILD_TASK_SKIP_REASON.owned(),
                "FromCache",
            )
        );
    }
    assert_eq!(
        original
            .read_project_path("/workspace/outputs.txt")
            .unwrap(),
        b"generate check after"
    );
    let failure = session
        .run_selected_build_plan(&graph_file, &edited_plan, &["failure"], &control)
        .await
        .unwrap_err();
    assert!(matches!(failure, runmat_core::RunError::Runtime(error)
        if error.identifier() == Some("RunMat:BuildToolFixture:Failed")));
    session
        .run_selected_build_plan(&graph_file, &graph, &[], &control)
        .await
        .unwrap();
    assert_eq!(
        original
            .read_project_path("/workspace/outputs.txt")
            .unwrap(),
        b"generate check package"
    );
    assert!(unrelated
        .read_project_path("/workspace/outputs.txt")
        .is_err());
    assert_eq!(
        runmat_filesystem::current_dir().unwrap(),
        Path::new("/parent")
    );
    let failure = session
        .run_selected_build_plan(&graph_file, &graph, &["blocked"], &control)
        .await
        .unwrap_err();
    assert!(matches!(failure, runmat_core::RunError::Runtime(error)
        if error.identifier() == Some("RunMat:BuildToolFixture:Failed")));
    let observed_failure = session
        .observe_selected_build_plan(
            &graph_file,
            &graph,
            &["blocked", "check"],
            &["check".to_owned()],
            &control,
        )
        .await
        .unwrap();
    let [failed, blocked, unrelated_task, skipped] = observed_failure.tasks() else {
        panic!("expected the original task order in the receipt");
    };
    assert_eq!(failed.name, "failure");
    assert!(matches!(
        &failed.outcome,
        BuildTaskRunOutcome::Failed(runmat_core::RunError::Runtime(error))
            if error.identifier() == Some("RunMat:BuildToolFixture:Failed")
                && error.message() == "task failed"
    ));
    assert_eq!(blocked.name, "blocked");
    assert_eq!(unrelated_task.name, "generate");
    assert!(matches!(
        &blocked.outcome,
        BuildTaskRunOutcome::DependencyFailed
    ));
    assert!(matches!(
        &unrelated_task.outcome,
        BuildTaskRunOutcome::NotRunAfterFailure
    ));
    assert_eq!(skipped.name, "check");
    assert!(matches!(&skipped.outcome, BuildTaskRunOutcome::UserSkipped));
    assert!(skipped.duration.is_zero());
    let projected = observed_failure.project_in(&result_runtime).unwrap();
    let (build, tasks) = result_fields(projected.value());
    assert_eq!(build.property("Failed"), Some(&Value::Bool(true)));
    assert_eq!(tasks.shape(), &[1, 4]);
    let stopped = result_task(&tasks.data()[2]);
    assert_eq!(stopped.property("Name"), Some(&Value::string("generate")));
    assert_eq!(stopped.property("Failed"), Some(&Value::Bool(false)));
    assert_eq!(stopped.property("Skipped"), Some(&Value::Bool(true)));
    assert_eq!(stopped.property("UpToDate"), Some(&Value::Bool(false)));
    assert_skip_reason(stopped, "DependencyFailed");
    assert_duration(
        stopped.property("Duration").unwrap(),
        std::time::Duration::ZERO,
    );
    assert_skip_reason(result_task(&tasks.data()[3]), "UserRequested");

    let observed_dependent = session
        .observe_selected_build_plan(&graph_file, &graph, &["cascade"], &[], &control)
        .await
        .unwrap();
    let projected = observed_dependent.project_in(&result_runtime).unwrap();
    let (build, tasks) = result_fields(projected.value());
    assert_eq!(build.property("Failed"), Some(&Value::Bool(true)));
    assert_eq!(tasks.shape(), &[1, 3]);
    let failed = result_task(&tasks.data()[0]);
    assert_eq!(failed.property("Failed"), Some(&Value::Bool(true)));
    assert_empty_skip_reason(failed);
    for task in &tasks.data()[1..] {
        let task = result_task(task);
        assert_eq!(task.property("Failed"), Some(&Value::Bool(false)));
        assert_eq!(task.property("Skipped"), Some(&Value::Bool(true)));
        assert_skip_reason(task, "DependencyFailed");
        assert_duration(
            task.property("Duration").unwrap(),
            std::time::Duration::ZERO,
        );
    }
    let dependency_reason = result_task(&tasks.data()[1])
        .property("SkipReason")
        .unwrap()
        .clone();
    let transitive_reason = result_task(&tasks.data()[2])
        .property("SkipReason")
        .unwrap()
        .clone();
    assert_eq!(
        runmat_runtime::call_builtin_async_in_context(
            &result_runtime,
            "isequal",
            &[dependency_reason.clone(), transitive_reason],
        )
        .await
        .unwrap()
        .value(),
        &Value::Bool(true)
    );

    let observed_skipped = session
        .observe_selected_build_plan(
            &graph_file,
            &edited_plan,
            &["fence"],
            &["generate".into()],
            &control,
        )
        .await
        .unwrap();
    let projected = observed_skipped.project_in(&result_runtime).unwrap();
    let (build, tasks) = result_fields(projected.value());
    assert_eq!(build.property("Failed"), Some(&Value::Bool(false)));
    assert_eq!(tasks.shape(), &[1, 2]);
    let skipped = result_task(&tasks.data()[0]);
    assert_eq!(skipped.property("Skipped"), Some(&Value::Bool(true)));
    assert_skip_reason(skipped, "UserRequested");
    assert_eq!(
        runmat_runtime::call_builtin_async_in_context(
            &result_runtime,
            "isequal",
            &[
                dependency_reason,
                skipped.property("SkipReason").unwrap().clone()
            ],
        )
        .await
        .unwrap()
        .value(),
        &Value::Bool(false)
    );
    assert_duration(
        skipped.property("Duration").unwrap(),
        std::time::Duration::ZERO,
    );
    assert_empty_skip_reason(result_task(&tasks.data()[1]));

    let empty_plan = session
        .discover_build_file_task_functions(&graph_file, &control)
        .unwrap()
        .into_plan(BuildPlanConfiguration::default())
        .unwrap();
    let observed_empty = session
        .observe_selected_build_plan(&graph_file, &empty_plan, &[], &[], &control)
        .await
        .unwrap();
    let projected = observed_empty.project_in(&result_runtime).unwrap();
    let (build, tasks) = result_fields(projected.value());
    assert_eq!(build.property("Failed"), Some(&Value::Bool(false)));
    assert_eq!(tasks.shape(), &[1, 0]);
    let cancelled_observation = session
        .observe_selected_build_plan(&graph_file, &graph, &["blocked"], &[], &cancelled)
        .await
        .unwrap_err();
    assert!(
        matches!(cancelled_observation, runmat_core::RunError::Runtime(error)
        if error.identifier() == Some("RunMat:ExecutionCancelled"))
    );

    let args_plan = session
        .discover_build_file_task_functions(&graph_file, &control)
        .unwrap()
        .into_plan(BuildPlanConfiguration {
            default_tasks: &[],
            dependencies: &[BuildTaskDependencies {
                task: "argsSecond",
                depends_on: &["argsPrerequisite"],
            }],
        })
        .unwrap();
    let cell = |values: Vec<Value>, shape| {
        Value::Cell(runmat_value::CellArray::from_column_major(values, shape).unwrap())
    };
    let group = |label: &str, count, shape| {
        let item = cell(
            vec![Value::CharArray(runmat_value::CharArray::new_row(label))],
            vec![1, 1],
        );
        cell(
            vec![item, Value::Int(runmat_value::IntValue::U16(count))],
            shape,
        )
    };
    let selected = ["argsSecond", "argsFirst"];
    let explicitly_all = ["argsSecond", "argsFirst", "argsPrerequisite"];
    let retain = |value: &Value, task_count| {
        runmat_runtime::context::RuntimeBuildTaskArguments::retain(
            &result_runtime,
            value,
            task_count,
        )
    };
    let shared = retain(&group("shared", 7, vec![2, 1]), selected.len()).unwrap();
    let mismatched = cell(
        vec![
            group("second", 2, vec![1, 2]),
            group("first", 1, vec![2, 1]),
        ],
        vec![2, 1],
    );
    assert_eq!(
        retain(&mismatched, 1).err().unwrap().identifier(),
        Some("RunMat:buildplan:InvalidRunInput")
    );
    let invalid_group = cell(
        vec![cell(vec![Value::Bool(false); 4], vec![2, 2])],
        vec![1, 1],
    );
    assert!(retain(&invalid_group, 1).is_err());
    let grouped = cell(
        vec![
            group("second", 2, vec![1, 2]),
            group("first", 1, vec![2, 1]),
            cell(vec![], vec![0, 0]),
        ],
        vec![3, 1],
    );
    let grouped = retain(&grouped, explicitly_all.len()).unwrap();
    let one_task = retain(&group("unsupported", 1, vec![1, 2]), 1).unwrap();
    let prior_outputs = original
        .read_project_path("/workspace/outputs.txt")
        .unwrap();
    let multiple_actions = session
        .observe_selected_build_plan_with_arguments(
            &graph_file,
            &edited_plan,
            &["package"],
            &one_task,
            &control,
        )
        .await
        .unwrap_err();
    assert!(
        matches!(multiple_actions, runmat_core::RunError::Runtime(error)
        if error.message().contains("one selected action"))
    );
    assert_eq!(
        original
            .read_project_path("/workspace/outputs.txt")
            .unwrap(),
        prior_outputs
    );
    let canceled_args_run = session
        .observe_selected_build_plan_with_arguments(
            &graph_file,
            &args_plan,
            &selected,
            &shared,
            &cancelled,
        )
        .await
        .unwrap_err();
    assert!(
        matches!(canceled_args_run, runmat_core::RunError::Runtime(error)
        if error.identifier() == Some("RunMat:ExecutionCancelled"))
    );
    let repeated_args_run = session
        .observe_selected_build_plan_with_arguments(
            &graph_file,
            &args_plan,
            &["argsSecond", "argsSecond", "argsPrerequisite"],
            &grouped,
            &control,
        )
        .await
        .unwrap_err();
    assert!(
        matches!(repeated_args_run, runmat_core::RunError::Runtime(error)
        if error.message().contains("more than one group"))
    );
    assert!(original
        .read_project_path("/workspace/task-args.txt")
        .is_err());
    for (requested, arguments) in [(&selected[..], &shared), (&explicitly_all[..], &grouped)] {
        let receipt = session
            .observe_selected_build_plan_with_arguments(
                &graph_file,
                &args_plan,
                requested,
                arguments,
                &control,
            )
            .await
            .unwrap();
        assert!(receipt.tasks().iter().map(|task| task.name.as_str()).eq([
            "argsPrerequisite",
            "argsSecond",
            "argsFirst"
        ]));
        assert!(
            receipt
                .tasks()
                .iter()
                .all(|task| matches!(&task.outcome, BuildTaskRunOutcome::Completed)),
            "{:?}",
            receipt.tasks()
        );
    }
    assert_eq!(
        original.read_project_path("/workspace/task-args.txt").unwrap(),
        b"prerequisite argsSecond=shared/7 argsFirst=shared/7 prerequisite argsSecond=second/2 argsFirst=first/1 ",
    );
    assert!(unrelated
        .read_project_path("/workspace/task-args.txt")
        .is_err());
    assert_eq!(
        runmat_filesystem::current_dir().unwrap(),
        Path::new("/parent")
    );
}
