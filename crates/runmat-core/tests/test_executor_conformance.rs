use runmat_core::{
    ExecutableSource, InvocationControl, ProcedureInvocation, RunError, RunMatSession,
};
use runmat_test::coverage::CoverageMetric;
use runmat_test::descriptor::TestSelector;
use runmat_test::discovery::{FrozenTestRunSnapshot, SavedRunSource};
use runmat_test::event::TestEventPayload;
use runmat_test::result::TerminalDisposition;

fn digest(value: &str) -> String {
    runmat_execution::Digest::sha256(value).to_string()
}

fn result_for<'a>(
    run: &'a runmat_core::testing::CoreTestRun,
    display_name: &str,
) -> &'a runmat_test::result::TestResult {
    let test_id = &run
        .plan
        .tests()
        .find(|test| test.display_name == display_name)
        .unwrap_or_else(|| panic!("missing planned test {display_name}"))
        .id;
    run.results
        .iter()
        .find(|result| result.test_id == *test_id)
        .unwrap_or_else(|| panic!("missing result for {display_name}"))
}

async fn execute_portable_envelope(
    envelope: &runmat_execution::ExecutableUnitEnvelope,
) -> runmat_execution_artifact::ProgramExecutionResponse {
    execute_portable_envelope_with_outputs(envelope, 1).await
}

async fn execute_portable_envelope_with_outputs(
    envelope: &runmat_execution::ExecutableUnitEnvelope,
    requested_outputs: u16,
) -> runmat_execution_artifact::ProgramExecutionResponse {
    let function = envelope.manifest.identity.entrypoint_function.unwrap();
    let recipe = runmat_execution_artifact::ProgramBuildRecipe {
        schema_version: runmat_execution_artifact::PROGRAM_BUILD_RECIPE_SCHEMA_VERSION,
        program_revision: envelope.manifest.identity.program.clone(),
        entrypoint: envelope.manifest.identity.entrypoint.clone(),
        outputs: runmat_execution::OutputContract {
            requested_outputs,
            owned_work: None,
        },
        execution_mode: "interpreter".into(),
        target: runmat_execution_artifact::ProgramTarget::portable(
            "portable-executable-unit-v3-test",
        ),
        interop: envelope.manifest.interop.clone(),
        foreign_policy: None,
        accelerators: Vec::new(),
        features: Default::default(),
        compile_options: Default::default(),
        source_objects: Vec::new(),
        expected_artifact_id: None,
    };
    let artifact = runmat_execution_artifact::ProgramArtifact::materialize(
        &recipe,
        runmat_execution_artifact::ExecutableForm::ExecutableUnitV4,
        envelope.canonical_bytes().unwrap(),
    )
    .unwrap();
    runmat_vm::execute_program_request(runmat_execution_artifact::ProgramExecutionRequest {
        controls: runmat_execution::ProgramInvocationControls::full(),
        console: None,
        environment: runmat_execution::EnvironmentSnapshot::default(),
        schema_version: runmat_execution_artifact::PROGRAM_EXECUTION_REQUEST_SCHEMA_VERSION,
        recipe,
        artifact,
        callable: runmat_execution::ProgramCallable::semantic(function, None),
        context: runmat_execution::ProgramInvocationContext::Direct,
        assignment: None,
        job_id: None,
        arguments: Vec::new(),
        requested_outputs,
    })
    .await
}

fn conformance_snapshot() -> FrozenTestRunSnapshot {
    FrozenTestRunSnapshot::freeze(
        digest("conformance-graph"),
        "sha256:conformance-sources",
        runmat_core::program_environment(runmat_core::CompatMode::Matlab),
        digest("conformance-config"),
        vec![SavedRunSource {
            owner_identity: "path:conformance".into(),
            relative_path: "portableTest.m".into(),
            content: "function tests = portableTest()\n tests = functiontests(localfunctions);\nend\nfunction testPasses(testCase)\n testCase.verifyEqual(2 + 2, 4);\nend\nfunction testFails(testCase)\n testCase.verifyEqual(2 + 2, 5, 'portable failure');\nend\n".into(),
        }],
        Vec::new(),
    )
    .unwrap()
}

fn fixture_snapshot() -> FrozenTestRunSnapshot {
    FrozenTestRunSnapshot::freeze(
        digest("fixture-graph"),
        "sha256:fixture-sources",
        runmat_core::program_environment(runmat_core::CompatMode::Matlab),
        digest("fixture-config"),
        vec![SavedRunSource {
            owner_identity: "path:conformance".into(),
            relative_path: "fixtureTest.m".into(),
            content: "function tests = fixtureTest()\n tests = functiontests(localfunctions);\nend\nfunction setup(testCase)\n disp('setup');\n testCase.addTeardown(@cleanup);\nend\nfunction testBody(testCase)\n disp('body');\n testCase.verifyTrue(true);\nend\nfunction cleanup()\n disp('dynamic');\nend\nfunction teardown(testCase)\n disp('teardown');\nend\n".into(),
        }],
        Vec::new(),
    )
    .unwrap()
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), tokio::test)]
async fn core_executor_has_the_same_portable_lifecycle_contract() {
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let snapshot = conformance_snapshot();
    let discovery = session.discover_tests(&snapshot).unwrap();
    assert_eq!(discovery.suites.len(), 1, "{discovery:#?}");
    let run = session
        .run_test_snapshot(&snapshot, &TestSelector::default())
        .await
        .unwrap();

    assert_eq!(run.results.len(), 2, "{run:#?}");
    assert_eq!(
        result_for(&run, "portableTest/testPasses")
            .state
            .disposition,
        TerminalDisposition::Passed,
        "{run:#?}"
    );
    assert_eq!(
        result_for(&run, "portableTest/testFails").state.disposition,
        TerminalDisposition::Failed,
        "{run:#?}"
    );
    assert_eq!(
        run.events
            .iter()
            .map(|event| event.sequence)
            .collect::<Vec<_>>(),
        (0..run.events.len() as u64).collect::<Vec<_>>()
    );
    assert!(matches!(
        run.events.first().map(|event| &event.payload),
        Some(TestEventPayload::RunStarted)
    ));
    assert!(matches!(
        run.events.last().map(|event| &event.payload),
        Some(TestEventPayload::RunFinished { .. })
    ));
    let failed = run
        .results
        .iter()
        .find(|result| result.state.failed)
        .expect("one conformance case fails");
    assert!(failed.attempts[0].diagnostics[0]
        .message
        .contains("portable failure"));
}

#[cfg(all(feature = "jit", not(target_arch = "wasm32")))]
#[tokio::test]
async fn jit_tiering_preserves_the_portable_lifecycle_contract() {
    let mut session = RunMatSession::with_options(true, false).unwrap();
    let snapshot = conformance_snapshot();

    for iteration in 0..12 {
        let run = session
            .run_test_snapshot(&snapshot, &TestSelector::default())
            .await
            .unwrap();
        assert_eq!(run.results.len(), 2, "iteration {iteration}: {run:#?}");
        assert_eq!(
            result_for(&run, "portableTest/testPasses")
                .state
                .disposition,
            TerminalDisposition::Passed,
            "iteration {iteration}: {run:#?}"
        );
        assert_eq!(
            result_for(&run, "portableTest/testFails").state.disposition,
            TerminalDisposition::Failed,
            "iteration {iteration}: {run:#?}"
        );
        assert_eq!(
            result_for(&run, "portableTest/testFails").attempts[0]
                .diagnostics
                .len(),
            1,
            "{run:#?}"
        );
    }

    assert!(
        session.stats().jit_compiled > 0,
        "the immutable procedure call frame never reached adaptive native execution: {:?}",
        session.stats()
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), tokio::test)]
async fn executable_invocation_observes_cancellation_and_deadlines() {
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let unit = session
        .compile_executable_unit(
            ExecutableSource::new(
                "path:conformance",
                "controlledTest.m",
                "function controlledTest()\nend\n",
            ),
            None,
        )
        .await
        .unwrap();
    let cancelled = runmat_execution::cancellation::CancellationSource::new();
    cancelled.cancel(runmat_execution::CancellationReason::User);
    let cancellation_error = session
        .invoke_executable(
            &unit,
            ProcedureInvocation::function("controlledTest", Vec::new()),
            &InvocationControl::default().with_cancellation(cancelled.token()),
        )
        .await
        .unwrap_err();
    assert_eq!(
        runtime_identifier(&cancellation_error),
        Some("RunMat:ExecutionCancelled")
    );

    let deadline_error = session
        .invoke_executable(
            &unit,
            ProcedureInvocation::function("controlledTest", Vec::new()),
            &InvocationControl::default().with_deadline_unix_ms(0),
        )
        .await
        .unwrap_err();
    assert_eq!(
        runtime_identifier(&deadline_error),
        Some("RunMat:ExecutionDeadline")
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), tokio::test)]
async fn executable_unit_retains_exact_program_point_analysis() {
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let unit = session
        .compile_executable_unit(
            ExecutableSource::new(
                "path:analysis-store",
                "analyzed.m",
                "function y = analyzed(); y = (1 + 2) * 3; end\n",
            ),
            None,
        )
        .await
        .unwrap();

    assert!(!unit.analysis().program_points.is_empty());
    assert_eq!(unit.analysis().functions.len(), 1);
    assert!(!unit.analysis().dependencies.is_empty());
    assert!(!unit.analysis().regions.is_empty());
    assert_eq!(unit.mir().bodies.len(), 1);
    assert_eq!(unit.vm_layout().functions.len(), 1);
    assert!(!unit
        .revision()
        .program_revision
        .canonical_identity()
        .is_empty());
    let envelope = unit.portable_envelope().unwrap();
    let analysis_region_ids = unit
        .analysis()
        .regions
        .iter()
        .map(|region| region.contract.id)
        .collect::<Vec<_>>();
    assert_eq!(
        envelope
            .manifest
            .regions
            .iter()
            .map(|region| region.id)
            .collect::<Vec<_>>(),
        analysis_region_ids
    );
    assert_eq!(
        envelope.manifest.revisions.bytecode_schema,
        runmat_vm::BYTECODE_SCHEMA_VERSION
    );
    let bytecode: runmat_vm::Bytecode = serde_json::from_slice(
        &envelope
            .component(runmat_execution::ExecutableComponentKind::Bytecode)
            .unwrap()
            .bytes,
    )
    .unwrap();
    assert_eq!(
        bytecode
            .regions
            .iter()
            .map(|region| region.id)
            .collect::<Vec<_>>(),
        analysis_region_ids
    );
    for region in &bytecode.regions {
        assert_eq!(region.entry.point.function, region.id.function);
        assert!(region
            .exits
            .iter()
            .all(|exit| exit.point.function == region.id.function));
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let native = unit
            .prepare_native_compilation()
            .unwrap()
            .lower(runmat_native_codegen::NativeTarget::current())
            .unwrap();
        assert_eq!(native.requirements.regions, envelope.manifest.regions);
        let native_region_ids = native
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.region_boundaries)
            .filter(|boundary| {
                matches!(
                    boundary.kind,
                    runmat_native_codegen::NativeRegionBoundaryKind::Entry
                )
            })
            .map(|boundary| boundary.region)
            .collect::<Vec<_>>();
        assert_eq!(native_region_ids, analysis_region_ids);
    }
    let bytes = envelope.canonical_bytes().unwrap();
    assert_eq!(
        runmat_execution::ExecutableUnitEnvelope::from_canonical_bytes(&bytes).unwrap(),
        envelope
    );
    let response = execute_portable_envelope(&envelope).await;
    assert!(matches!(
        response,
        runmat_execution_artifact::ProgramExecutionResponse::Success { .. }
    ));
    let mut duplicate_authority = envelope.clone();
    let registry: runmat_vm::FunctionRegistry = serde_json::from_slice(
        &duplicate_authority
            .component(runmat_execution::ExecutableComponentKind::FunctionRegistry)
            .unwrap()
            .bytes,
    )
    .unwrap();
    let bytecode = duplicate_authority
        .payloads
        .iter_mut()
        .find(|payload| payload.kind == runmat_execution::ExecutableComponentKind::Bytecode)
        .unwrap();
    let mut decoded: runmat_vm::Bytecode = serde_json::from_slice(&bytecode.bytes).unwrap();
    decoded.function_registry = registry;
    bytecode.bytes = serde_json::to_vec(&serde_json::to_value(decoded).unwrap()).unwrap();
    let descriptor = duplicate_authority
        .manifest
        .components
        .iter_mut()
        .find(|descriptor| descriptor.kind == runmat_execution::ExecutableComponentKind::Bytecode)
        .unwrap();
    let kind = descriptor.kind;
    let schema_version = descriptor.schema_version;
    *descriptor = runmat_execution::ExecutableComponentDescriptor::from_payload(
        kind,
        schema_version,
        &bytecode.bytes,
    )
    .unwrap();
    assert!(matches!(
        execute_portable_envelope(&duplicate_authority).await,
        runmat_execution_artifact::ProgramExecutionResponse::Failure { message }
            if message.contains("duplicate component authorities")
    ));
    let source_map = envelope
        .payloads
        .iter()
        .find(|payload| payload.kind == runmat_execution::ExecutableComponentKind::SourceMap)
        .unwrap();
    let source_map = String::from_utf8(source_map.bytes.clone()).unwrap();
    assert!(!source_map.contains("full_path"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), tokio::test)]
async fn complete_portable_script_executes_after_component_reconstruction() {
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let unit = session
        .compile_executable_unit(
            // An expression assigns ans; displaying a named variable does not.
            ExecutableSource::new(
                "path:portable-script",
                "script.m",
                "answer = 42;\nanswer + 0\n",
            ),
            None,
        )
        .await
        .unwrap();
    let envelope = unit.portable_envelope().unwrap();
    assert_eq!(
        envelope.manifest.identity.entrypoint_kind,
        runmat_execution::ExecutableEntrypointKind::Script
    );
    let response = execute_portable_envelope(&envelope).await;
    let runmat_execution_artifact::ProgramExecutionResponse::Success { outputs } = response else {
        panic!("portable script did not complete: {response:?}");
    };
    assert_eq!(outputs.len(), 1);
    assert_eq!(
        runmat_runtime::execution::value_codec::decode_inline_value(&outputs[0]).unwrap(),
        runmat_value::Value::Num(42.0)
    );
    for (source, expected) in [
        ("1 + 1\nans + 3\n", 5.0),
        ("1 + 1\nans = 7;\n", 7.0),
        ("1 + 1\nanswer = 42;\nanswer\n", 2.0),
    ] {
        let unit = session
            .compile_executable_unit(
                ExecutableSource::new("path:portable-ans-order", "ordered.m", source),
                None,
            )
            .await
            .unwrap();
        let response = execute_portable_envelope(&unit.portable_envelope().unwrap()).await;
        let runmat_execution_artifact::ProgramExecutionResponse::Success { outputs } = response
        else {
            panic!("assigned script result did not survive: {response:?}");
        };
        assert_eq!(
            runmat_runtime::execution::value_codec::decode_inline_value(&outputs[0]).unwrap(),
            runmat_value::Value::Num(expected)
        );
        let mut invocation = ProcedureInvocation::entrypoint();
        invocation.requested_outputs = 1;
        assert_eq!(
            session
                .invoke_executable(&unit, invocation, &InvocationControl::default())
                .await
                .unwrap()
                .as_slice(),
            &[runmat_value::Value::Num(expected)]
        );
    }
    let display_only = session
        .compile_executable_unit(
            ExecutableSource::new(
                "path:portable-display",
                "display.m",
                "answer = 42;\nanswer\n",
            ),
            None,
        )
        .await
        .unwrap();
    assert!(matches!(
        execute_portable_envelope(&display_only.portable_envelope().unwrap()).await,
        runmat_execution_artifact::ProgramExecutionResponse::Failure { message }
            if message == "script did not produce the requested ans value"
    ));
    let cleared = session
        .compile_executable_unit(
            ExecutableSource::new(
                "path:portable-cleared-ans",
                "cleared.m",
                "1 + 1\nclear ans\n",
            ),
            None,
        )
        .await
        .unwrap();
    assert!(
        matches!(execute_portable_envelope(&cleared.portable_envelope().unwrap()).await,
        runmat_execution_artifact::ProgramExecutionResponse::Failure { message }
            if message == "script did not produce the requested ans value")
    );
    let no_outputs = session
        .compile_executable_unit(
            ExecutableSource::new(
                "path:portable-no-outputs",
                "no-outputs.m",
                "1 + 1\nassert(ans == 2);\n",
            ),
            None,
        )
        .await
        .unwrap();
    assert!(
        matches!(execute_portable_envelope_with_outputs(&no_outputs.portable_envelope().unwrap(), 0).await,
        runmat_execution_artifact::ProgramExecutionResponse::Success { outputs } if outputs.is_empty())
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), tokio::test)]
async fn ordinary_commands_share_the_compiler_owned_ans_binding() {
    let modes: &[bool] = if cfg!(all(feature = "jit", not(target_arch = "wasm32"))) {
        &[false, true]
    } else {
        &[false]
    };
    for &jit in modes {
        // MATLAB R2026a: an expression statement that is a call (`f()`,
        // `f(x)`, `f;`, `obj.m()`) calls with nargout = 0, displayed or
        // suppressed; ans takes the callee's first output when it assigned
        // one. Indexing that is not a call (`x(2)`, `s.f`, `c{1}`) sets ans.
        // https://www.mathworks.com/help/matlab/ref/ans.html
        // https://www.mathworks.com/help/matlab/ref/nargout.html
        const NOOUT: &str = "function noout()\nend\n";
        let cases: Vec<(String, Option<f64>, bool)> = [
            ("1 + 1\nans + 1\n", Some(3.0), true),
            ("1 + 1\nans = 7;\n", Some(7.0), false),
            ("1 + 1\nanswer = 42;\nanswer\n", Some(2.0), false),
            ("1 + 1;\ndisp(7)\n", Some(2.0), false),
            ("answer = 42;\nanswer\n", None, false),
            ("1 + 1\nclear ans\n", None, false),
            ("1 + 1;\nans + 1;\n", Some(3.0), true),
            ("5;\nx = 3;\nx;\n", Some(5.0), false),
        ]
        .into_iter()
        .map(|(source, expected, hot)| (source.to_owned(), expected, hot))
        .chain(
            [
                ("sin(0)", "", Some(0.0)),
                ("x(2)", "x = [10 20 30];\n", Some(20.0)),
                ("s.f", "s.f = 4;\n", Some(4.0)),
                ("c{1}", "c = {6, 7};\n", Some(6.0)),
                ("fprintf('')", "2 + 2;\n", Some(4.0)),
                ("noout", "2 + 2;\n", Some(4.0)),
                ("noout()", "2 + 2;\n", Some(4.0)),
                ("twice(4)", "", Some(8.0)),
                ("maybe(0)", "5;\n", Some(5.0)),
                ("maybe(1)", "5;\n", Some(1.0)),
                ("vout(3)", "", Some(3.0)),
                ("seen()", "", Some(0.0)),
                ("s.f()", "s.f = @() 7;\n", Some(7.0)),
                ("s.g()", "2 + 2;\ns.g = @noout;\n", Some(4.0)),
                ("h()", "5;\nh = @noout;\n", Some(5.0)),
                ("k()", "k = @() 9;\n", Some(9.0)),
                ("max([1 9 3])", "", Some(9.0)),
                ("freqz([1 1], 1)", "5;\n", Some(5.0)),
                ("tic", "5;\n", Some(5.0)),
            ]
            .into_iter()
            .flat_map(|(statement, setup, expected)| {
                let functions = format!(
                    "{NOOUT}function r = twice(x)\nr = 2 * x;\nend\n\
                     function r = maybe(x)\nif x\nr = 1;\nend\nend\n\
                     function varargout = vout(x)\nvarargout{{1}} = x;\nend\n\
                     function r = seen()\nr = nargout;\nend\n"
                );
                [";", ""].into_iter().map(move |terminator| {
                    (
                        format!("{setup}{statement}{terminator}\n{functions}"),
                        expected,
                        // The suppressed and displayed `x(2)` forms are also
                        // taken to native execution.
                        statement == "x(2)" || statement == "twice(4)",
                    )
                })
            }),
        )
        .collect();
        for (source, expected, hot) in cases {
            let source = source.as_str();
            let hot = jit && hot;
            let mut session = RunMatSession::with_options(jit, false).unwrap();
            for _ in 0..if hot { 12 } else { 1 } {
                let request = runmat_core::abi::ExecutionRequest::for_source(
                    runmat_core::abi::SourceInput::Text {
                        name: "<ans-command>".into(),
                        text: source.into(),
                    },
                    runmat_core::CompatMode::Matlab,
                    runmat_core::abi::HostExecutionPolicy::default(),
                    session.workspace_handle(),
                );
                let outcome = session.execute_request(request).await.result.unwrap();
                assert!(
                    !outcome.has_errors(),
                    "jit={jit}, {source}: {:?}",
                    outcome.diagnostics
                );
                assert_eq!(
                    session.get_variables().unwrap().get("ans").cloned(),
                    expected.map(runmat_value::Value::Num),
                    "jit={jit}, {source}"
                );
            }
            if hot {
                assert!(
                    session.stats().jit_compiled > 0,
                    "ordinary ans never reached native execution: {source}"
                );
            }
        }
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), tokio::test)]
async fn loose_executable_revision_is_stable_and_source_sensitive() {
    let source = ExecutableSource::new(
        "path:loose",
        "stable.m",
        "function y = stable(); y = 1; end\n",
    );
    let mut first = RunMatSession::with_options(false, false).unwrap();
    let first = first
        .compile_executable_unit(source.clone(), None)
        .await
        .unwrap();
    let mut second = RunMatSession::with_options(false, false).unwrap();
    let second = second.compile_executable_unit(source, None).await.unwrap();
    assert_eq!(first.revision(), second.revision());

    let environment = second.revision().program_revision.environment();
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let changed = session
        .compile_executable_unit(
            ExecutableSource::new(
                "path:loose",
                "stable.m",
                "function y = stable(); y = 2; end\n",
            ),
            None,
        )
        .await
        .unwrap();
    assert_ne!(first.revision(), changed.revision());
    assert_eq!(
        changed.revision().program_revision.environment(),
        environment
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), tokio::test)]
async fn portable_product_retains_names_for_lexical_and_session_bindings() {
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let unit = session
        .compile_executable_unit(
            ExecutableSource::new(
                "path:bindings",
                "bindings.m",
                "function y = bindings(x)\n global shared\n y = x + shared;\nend\n",
            ),
            None,
        )
        .await
        .unwrap();
    let names = unit.binding_names();
    assert!(names.values().any(|name| name == "x"));
    assert!(names.values().any(|name| name == "y"));
    assert!(names.values().any(|name| name == "shared"));

    let envelope = unit.portable_envelope_for(Some("bindings")).unwrap();
    assert_eq!(
        envelope.manifest.revisions.vm_layout_schema,
        runmat_vm::VM_LAYOUT_SCHEMA_VERSION
    );
    assert_eq!(
        envelope.manifest.revisions.function_registry_schema,
        runmat_vm::FUNCTION_REGISTRY_SCHEMA_VERSION
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), tokio::test)]
async fn coverage_sites_are_source_stable_and_record_missed_statements() {
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let unit = session
        .compile_executable_unit(
            ExecutableSource::new(
                "path:conformance",
                "covered.m",
                "function y = covered(x)\n y = 1;\n if x > 0\n  y = 2;\n else\n  y = 3;\n end\nend\n",
            ),
            None,
        )
        .await
        .unwrap();
    let (_, fragment) = session
        .invoke_executable_with_coverage(
            &unit,
            ProcedureInvocation::function("covered", vec![runmat_value::Value::Num(1.0)]),
            &InvocationControl::default(),
        )
        .await
        .unwrap();

    assert!(fragment
        .sites
        .iter()
        .any(|site| site.metric == CoverageMetric::Function
            && fragment.counts.get(&site.counter_key).copied().unwrap_or(0) == 1));
    let statements = fragment
        .sites
        .iter()
        .filter(|site| site.metric == CoverageMetric::Statement && site.instrumented)
        .collect::<Vec<_>>();
    assert!(statements.len() >= 3, "{statements:#?}");
    assert!(statements.iter().any(|site| fragment
        .counts
        .get(&site.counter_key)
        .copied()
        .unwrap_or(0)
        > 0));
    assert!(statements.iter().any(|site| fragment
        .counts
        .get(&site.counter_key)
        .copied()
        .unwrap_or(0)
        == 0));
    assert!(fragment
        .sites
        .iter()
        .all(|site| site.relative_path == "covered.m"
            && site.start_line > 0
            && site.start_column > 0));
}

#[cfg(all(feature = "jit", not(target_arch = "wasm32")))]
#[tokio::test]
async fn jit_and_interpreter_hit_the_same_coverage_sites() {
    let source = ExecutableSource::new(
        "path:conformance",
        "coveredJit.m",
        "function y = coveredJit(x)\n y = x + 1;\n for i = 1:3\n  y = y + i;\n end\n if y > 0\n  y = y * 2;\n end\nend\n",
    );
    let mut interpreter = RunMatSession::with_options(false, false).unwrap();
    let interpreter_unit = interpreter
        .compile_executable_unit(source.clone(), None)
        .await
        .unwrap();
    let (_, expected) = interpreter
        .invoke_executable_with_coverage(
            &interpreter_unit,
            ProcedureInvocation::function("coveredJit", vec![runmat_value::Value::Num(1.0)]),
            &InvocationControl::default(),
        )
        .await
        .unwrap();

    let mut jit = RunMatSession::with_options(true, false).unwrap();
    let jit_unit = jit.compile_executable_unit(source, None).await.unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while std::time::Instant::now() < deadline {
        jit.invoke_executable(
            &jit_unit,
            ProcedureInvocation::function("coveredJit", vec![runmat_value::Value::Num(1.0)]),
            &InvocationControl::default(),
        )
        .await
        .unwrap();
        if jit.stats().jit_compiled > 0 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }
    assert!(jit.stats().jit_compiled > 0, "{:?}", jit.stats());
    let (_, actual) = jit
        .invoke_executable_with_coverage(
            &jit_unit,
            ProcedureInvocation::function("coveredJit", vec![runmat_value::Value::Num(1.0)]),
            &InvocationControl::default(),
        )
        .await
        .unwrap();
    assert_eq!(actual, expected);
    assert!(
        actual.counts.values().any(|count| *count == 3),
        "loop body should record all three executions: {actual:#?}"
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), tokio::test)]
async fn declared_fixtures_and_dynamic_teardowns_have_portable_ordering() {
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let snapshot = fixture_snapshot();
    let discovery = session.discover_tests(&snapshot).unwrap();
    assert_eq!(discovery.suites.len(), 1, "{discovery:#?}");
    assert_eq!(discovery.suites[0].fixtures.len(), 1, "{discovery:#?}");

    let run = session
        .run_test_snapshot(&snapshot, &TestSelector::default())
        .await
        .unwrap();
    assert_eq!(run.results.len(), 1, "{run:#?}");
    assert_eq!(
        run.results[0].state.disposition,
        TerminalDisposition::Passed,
        "{run:#?}"
    );
    let output = &run.results[0].attempts[0].output;
    let setup = output.find("setup").expect("setup output");
    let body = output.find("body").expect("body output");
    let dynamic = output.find("dynamic").expect("dynamic teardown output");
    let teardown = output.find("teardown").expect("declared teardown output");
    assert!(
        setup < body && body < dynamic && dynamic < teardown,
        "{output:?}"
    );
}

fn runtime_identifier(error: &RunError) -> Option<&str> {
    match error {
        RunError::Runtime(error) => error.identifier(),
        _ => None,
    }
}
