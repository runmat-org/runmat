use super::*;
use crate::{ExecutableSource, RunMatSession};
use runmat_types::ProgramFunctionId;

async fn unit(owner: &str, offset: u8) -> ExecutableUnit {
    #[cfg(target_arch = "wasm32")]
    runmat_runtime::builtins::wasm_registry::register_all();
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let source = ExecutableSource::new(
        owner,
        "entry.m",
        format!("function y = entry(x); y = x + {offset}; end\n"),
    );
    session.compile_executable_unit(source, None).await.unwrap()
}

fn function(unit: &ExecutableUnit) -> ProgramFunctionId {
    let local = unit.functions().resolve_name("entry").unwrap();
    unit.functions().get(local).unwrap().portable_function
}

fn origin(unit: &ExecutableUnit) -> FunctionBindingOrigin {
    FunctionBindingOrigin::from_revision(&unit.revision().program_revision, function(unit)).unwrap()
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), tokio::test)]
async fn nested_program_scope_restores_original_callable_and_rejects_expired_authority() {
    let outer = unit("outer-owner", 1).await;
    let inner = unit("inner-owner", 2).await;
    let service = Rc::new(SessionProgramService::default());
    assert!(service
        .freeze_bound_callable(origin(&outer), "entry")
        .is_err());
    {
        let _outer = service.enter(&outer);
        let original = service
            .freeze_bound_callable(origin(&outer), "entry")
            .unwrap();
        assert_eq!(
            original.executable,
            outer
                .portable_envelope_for_function(function(&outer))
                .unwrap()
        );
        {
            let _inner = service.enter(&inner);
            let active = service
                .freeze_bound_callable(origin(&inner), "entry")
                .unwrap();
            assert_eq!(active.owner_identity, "inner-owner");
            assert_ne!(active.source_digest, original.source_digest);
            assert_eq!(
                active.executable,
                inner
                    .portable_envelope_for_function(function(&inner))
                    .unwrap()
            );
        }
        assert_eq!(
            service
                .freeze_bound_callable(origin(&outer), "entry")
                .unwrap()
                .executable,
            original.executable
        );
        assert!(service
            .freeze_bound_callable(origin(&outer), "foreign-name")
            .is_err());
        assert!(service
            .freeze_bound_callable(
                FunctionBindingOrigin {
                    function: ProgramFunctionId(u32::MAX),
                    ..origin(&outer)
                },
                "entry"
            )
            .is_err());
    }
    assert!(service
        .freeze_bound_callable(origin(&outer), "entry")
        .is_err());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), tokio::test)]
async fn restored_product_freezes_original_analysis_source_and_function_without_recompilation() {
    let original = unit("cold-owner", 7).await;
    let envelope = original.portable_envelope().unwrap();
    let restored = ExecutableUnit::from_portable_envelope(&envelope).unwrap();
    let service = Rc::new(SessionProgramService::default());
    let _scope = service.enter(&restored);
    let captured = service
        .freeze_bound_callable(origin(&restored), "entry")
        .unwrap();
    assert_eq!(captured.executable, envelope);
    assert_eq!(
        captured.source_digest,
        runmat_execution::Digest::sha256(original.source().text.as_bytes())
    );
    assert_eq!(
        captured.executable_source_digest.to_string(),
        original.revision().source_digest
    );
    assert_eq!(
        ExecutableUnit::from_portable_envelope(&captured.executable)
            .unwrap()
            .function_analysis(function(&restored))
            .unwrap(),
        original.function_analysis(function(&original)).unwrap()
    );
}

#[cfg(not(target_arch = "wasm32"))]
mod deferred;

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn build_tool_captures_only_for_the_original_live_interpreter() {
    crate::tests::with_filesystem_and_gc(|| {
        futures::executor::block_on(async {
            let original = unit("buildtool-caller", 1).await;
            let session = RunMatSession::with_options(false, false).unwrap();
            session.configure_dynamic_function_services();
            let generation = runmat_execution::cancellation::CancellationSource::new();
            let runtime = original
                .bind_runtime_sources(
                    session
                        .runtime_context
                        .clone()
                        .with_program_revision(Some(original.revision().program_revision.clone()))
                        .with_cancellation_token(generation.token()),
                )
                .unwrap();
            let source = runtime
                .program_source_id(runmat_types::ProgramSourceId(0))
                .unwrap();
            let dir = tempfile::TempDir::new().unwrap();
            let path = dir.path().canonicalize().unwrap().join("buildfile.m");
            let before = r#"function plan = buildfile()
plan = buildplan(localfunctions);
plan("finish").Dependencies = "generate";
plan.DefaultTasks = {'finish'};
end
function generateTask(context)
% Generate the output.
assert(strcmp(context.Task.Name,'generate'));
fid = fopen('build-output.txt','w');
assert(fid >= 0);
fprintf(fid,'generate');
fclose(fid);
end
function finishTask(context)
% Finish the output.
assert(strcmp(context.Task.Name,'finish'));
assert(strcmp(fileread('build-output.txt'),'generate'));
fid = fopen('build-output.txt','a');
assert(fid >= 0);
fprintf(fid,' finish');
fclose(fid);
end
"#;
            std::fs::write(&path, before).unwrap();

            let service = &session.program_service;
            assert!(
                service
                    .enter_native_foreground_build_tool(
                        &original,
                        &runtime,
                        original.functions().resolve_name("entry").unwrap(),
                    )
                    .is_none(),
                "an ordinary procedure cannot issue a foreground script frame"
            );
            let guard = service
                .enter_foreground_build_tool(&original, &runtime)
                .unwrap();
            runtime
                .scope(async {
                    let _source =
                        runmat_runtime::source_context::replace_current_source_id(Some(source));
                    let capture = service
                        .capture_build_tool_source(runtime.clone(), Some(path.clone()))
                        .unwrap();
                    let captured = capture.await.unwrap();
                    std::fs::write(&path, "replacement = 1;\n").unwrap();
                    assert_eq!(captured.path(), path);
                    assert_eq!(captured.text(), before);
                    let compiled = captured.compile(runtime.clone()).unwrap().await.unwrap();
                    assert_eq!(compiled.path(), path);
                    assert_ne!(compiled.revision(), &original.revision().program_revision);
                    compiled.check_selected(&runtime).unwrap();
                    let output = path.with_file_name("build-output.txt");
                    assert!(!output.exists());
                    let authored = compiled
                        .author(
                            runtime.clone(),
                            runmat_runtime::context::RuntimeBuildToolIntent::Run,
                        )
                        .unwrap()
                        .await
                        .unwrap();
                    let tasks = authored.tasks(&runtime).unwrap();
                    let names = tasks
                        .iter()
                        .map(|task| task.name.as_str())
                        .collect::<Vec<_>>();
                    assert_eq!(names, ["generate", "finish"]);
                    assert_eq!(tasks[0].description, "Generate the output.");
                    assert!(!output.exists(), "authoring ran a task");
                    let caller_cwd = runmat_filesystem::current_dir().unwrap();
                    authored
                        .run(runtime.clone(), Vec::new(), Default::default())
                        .unwrap()
                        .await
                        .unwrap();
                    assert_eq!(runmat_filesystem::current_dir().unwrap(), caller_cwd);
                    assert_eq!(std::fs::read_to_string(output).unwrap(), "generate finish");

                    let changed = runtime
                        .clone()
                        .with_cancellation_token(runmat_execution::CancellationToken::default());
                    assert!(service
                        .capture_build_tool_source(changed, Some(path.clone()))
                        .is_err());
                    let stale_compile = service
                        .capture_build_tool_source(runtime.clone(), Some(path.clone()))
                        .unwrap()
                        .await
                        .unwrap()
                        .compile(runtime.clone())
                        .unwrap();
                    let waiting = service
                        .capture_build_tool_source(runtime.clone(), Some(path.clone()))
                        .unwrap();
                    drop(guard);
                    assert!(stale_compile.await.is_err());
                    let error = waiting
                        .await
                        .err()
                        .expect("the selection must retire with its caller");
                    assert_eq!(
                        error.identifier(),
                        Some("RunMat:BuildTool:ActiveInterpreter")
                    );
                })
                .await;
        })
    });
}

#[cfg(all(not(target_arch = "wasm32"), feature = "jit"))]
#[test]
fn warm_native_foreground_plan_runs_exact_tasks_without_replaying() {
    run_warm_native_foreground_plan("", true);
}

/// A unit that has both authored calls and parallel executor intrinsics takes
/// the higher `ParallelArguments` wire revision. It still needs the foreground
/// build-tool frame that authored calls require.
#[cfg(all(not(target_arch = "wasm32"), feature = "jit"))]
#[test]
fn warm_native_foreground_plan_keeps_its_frame_with_parallel_intrinsics() {
    run_warm_native_foreground_plan(
        "function pool = current_pool()\npool = gcp('nocreate');\nend\n",
        // A script with local functions is not admitted to native code, so
        // this checks the revision and the interpreted Plan calls only.
        false,
    );
}

/// The same unit with the parallel call inline (no local function) is
/// admitted to native code and re-enters it on every later attempt.
#[cfg(all(not(target_arch = "wasm32"), feature = "jit"))]
#[test]
fn warm_native_foreground_plan_runs_with_an_inline_parallel_intrinsic() {
    run_warm_native_foreground_plan("if false\n    pool = gcp('nocreate');\nend\n", true);
}

#[cfg(all(not(target_arch = "wasm32"), feature = "jit"))]
fn run_warm_native_foreground_plan(parallel_suffix: &str, require_native: bool) {
    use runmat_value::Value;
    crate::tests::with_filesystem_and_gc(|| {
        let _provider = runmat_filesystem::replace_provider(std::sync::Arc::new(
            runmat_filesystem::NativeFsProvider,
        ));
        let root = tempfile::tempdir().unwrap();
        let path = root.path().canonicalize().unwrap().join("buildfile.m");
        std::fs::write(
            &path,
            r#"
function plan = buildfile()
plan = buildplan(localfunctions);
plan.DefaultTasks = "stamp";
end
function stampTask(context)
assert(strcmp(context.Task.Name,'stamp'));
fid = fopen('stamp.txt','a');
assert(fid >= 0);
fprintf(fid,'x');
fclose(fid);
end
"#,
        )
        .unwrap();
        let receipt = path.with_file_name("stamp.txt");
        let path = path.to_str().unwrap().replace('\'', "''");
        let source = format!(
            r#"
plan = matlab.buildtool.Plan.load('{path}');
skipped = run(plan, Skip={{'stamp'}});
ran = plan.run(ContinueOnFailure=true);
{parallel_suffix}"#
        );
        let mut session = RunMatSession::with_options(true, false).unwrap();
        let revision = session
            .compile_input_for_source_name("main.m", &source)
            .unwrap()
            .bytecode
            .artifact_revision;
        let expected = if parallel_suffix.is_empty() {
            runmat_vm::InstructionWireRevision::AuthoredArguments
        } else {
            runmat_vm::InstructionWireRevision::ParallelArguments
        };
        assert_eq!(revision, expected);
        session.set_native_tiering_config_for_testing(runmat_jit::tiering::TieringConfig {
            generic_hot_threshold: 1,
            specialized_hot_threshold: 100,
            deterministic: true,
            ..Default::default()
        });
        let mut ran_native = false;
        for attempt in 1..=6 {
            let outcome = crate::execute_text_request_for_testing(&mut session, &source)
                .unwrap_or_else(|error| panic!("attempt {attempt}: {error}"));
            assert!(
                outcome.error.is_none(),
                "attempt {attempt}: {:?}",
                outcome.error
            );
            ran_native |= outcome.used_jit;
            let values = session.get_variables().unwrap();
            for (name, skipped) in [("skipped", true), ("ran", false)] {
                let Some(Value::Object(result)) = values.get(name) else {
                    panic!("{name} is not a scalar BuildResult");
                };
                assert!(result.is_class(runmat_types::standard::BUILD_RESULT));
                assert_eq!(result.property("Failed"), Some(&Value::Bool(false)));
                let Some(Value::ObjectArray(tasks)) = result.property("TaskResults") else {
                    panic!("{name} does not own its TaskResults");
                };
                let [Value::Object(task)] = tasks.data() else {
                    panic!("{name} has an unexpected task count");
                };
                assert_eq!(task.property("Skipped"), Some(&Value::Bool(skipped)));
            }
            assert_eq!(
                std::fs::read_to_string(&receipt).unwrap(),
                "x".repeat(attempt)
            );
        }
        assert!(
            ran_native || !require_native,
            "the foreground Plan fixture must enter native code"
        );
    });
}
