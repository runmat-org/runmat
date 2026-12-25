use super::*;

#[test]
fn constructorless_class_has_admitted_declaration_product_without_callable_entrypoint() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "declaration-only@1",
            "NoBodyBase.m",
            "classdef NoBodyBase < handle\n properties (Hidden)\n seed = 13\n end\nend\n",
        ),
        None,
    ))
    .expect("compile class source");
    let class = runmat_types::ClassIdentity::new("NoBodyBase").expect("class identity");
    let primary = unit
        .source_map()
        .entries()
        .first()
        .expect("primary source")
        .source_id;
    let envelope = unit
        .portable_envelope_for_declaration_source(&class, primary)
        .expect("declaration-only product");
    assert_eq!(
        envelope.manifest.identity.entrypoint_kind,
        runmat_execution::ExecutableEntrypointKind::DeclarationOnly
    );
    assert_eq!(envelope.manifest.identity.entrypoint_function, None);
    let admitted = runmat_vm::admit_executable_unit(&envelope.canonical_bytes().unwrap())
        .expect("admit class metadata without callable identity");
    assert_eq!(admitted.declaration_class(), Some(&class));
    assert!(admitted.entrypoint_function().is_none());
    assert!(admitted.entrypoint_origin().is_err());

    fn property_visibility(unit: &runmat_vm::AdmittedExecutableUnit) -> Option<bool> {
        let properties = unit
            .bytecode()
            .instructions
            .iter()
            .find_map(|instruction| match instruction {
                runmat_vm::Instr::RegisterClass { properties, .. } => Some(properties),
                _ => None,
            })
            .expect("admitted class properties");
        properties[0].is_hidden
    }

    assert_eq!(property_visibility(&admitted), Some(true));
    let mut disguised = envelope.clone();
    set_instruction_pair(&mut disguised, 27, 19);
    assert!(matches!(
        runmat_vm::admit_executable_unit(&disguised.canonical_bytes().unwrap()),
        Err(runmat_vm::ExecutableUnitAdmissionError::ComponentRevisions(
            _
        ))
    ));
    let kind = runmat_execution::ExecutableComponentKind::Bytecode;
    let mut payload: serde_json::Value =
        serde_json::from_slice(&envelope.component(kind).unwrap().bytes).unwrap();
    let class_index = payload["instructions"]
        .as_array()
        .unwrap()
        .iter()
        .position(|instruction| instruction.get("RegisterClass").is_some())
        .expect("class instruction in bytecode payload");
    let mut legacy_payload = payload.clone();
    omit_display_attributes(&mut legacy_payload);
    let mut legacy = envelope.clone();
    replace_component(&mut legacy, kind, &legacy_payload);
    set_instruction_pair(&mut legacy, 27, 19);
    let legacy = runmat_vm::admit_executable_unit(&legacy.canonical_bytes().unwrap()).unwrap();
    assert_eq!(property_visibility(&legacy), None);
    assert_eq!(
        legacy.bytecode().artifact_revision,
        runmat_vm::InstructionWireRevision::Legacy
    );
    payload["instructions"][class_index]["RegisterClass"]["properties"][0]
        .as_object_mut()
        .unwrap()
        .remove("is_hidden");
    let mut omitted = envelope.clone();
    replace_component(&mut omitted, kind, &payload);
    let omitted = runmat_vm::admit_executable_unit(&omitted.canonical_bytes().unwrap())
        .expect("admit omitted visibility as unknown");
    assert_eq!(property_visibility(&omitted), None);

    payload["instructions"][class_index]["RegisterClass"]["properties"][0]["is_hidden"] =
        serde_json::Value::Null;
    let mut explicit_null = envelope.clone();
    replace_component(&mut explicit_null, kind, &payload);
    assert!(matches!(
        runmat_vm::admit_executable_unit(&explicit_null.canonical_bytes().unwrap()),
        Err(runmat_vm::ExecutableUnitAdmissionError::InvalidBytecode(_))
    ));

    let mut forged = envelope.clone();
    let foreign = runmat_types::ClassIdentity::new("ForeignBase").unwrap();
    forged.manifest.identity.entrypoint = foreign.display_name().into();
    forged.manifest.identity.declaration_class = Some(foreign);
    assert!(runmat_vm::admit_executable_unit(&forged.canonical_bytes().unwrap()).is_err());

    // Hash refresh cannot supply missing or contradictory source provenance.
    for analysis in [false, true] {
        let mut altered = envelope.clone();
        let kind = if analysis {
            runmat_execution::ExecutableComponentKind::Analysis
        } else {
            runmat_execution::ExecutableComponentKind::Mir
        };
        let mut payload: serde_json::Value =
            serde_json::from_slice(&altered.component(kind).unwrap().bytes).unwrap();
        if analysis {
            payload["classes"][0]["declaration"]["source"] = u32::MAX.into();
        } else {
            payload["classes"][0]["source"] = u32::MAX.into();
        }
        replace_component(&mut altered, kind, &payload);
        assert!(runmat_vm::admit_executable_unit(&altered.canonical_bytes().unwrap()).is_err());
    }
    let mut missing = envelope.clone();
    let kind = runmat_execution::ExecutableComponentKind::Mir;
    let mut payload: serde_json::Value =
        serde_json::from_slice(&missing.component(kind).unwrap().bytes).unwrap();
    payload["classes"][0]
        .as_object_mut()
        .unwrap()
        .remove("source");
    replace_component(&mut missing, kind, &payload);
    assert!(runmat_vm::admit_executable_unit(&missing.canonical_bytes().unwrap()).is_err());
    let mut source_mismatch = envelope;
    let component = source_mismatch
        .component(runmat_execution::ExecutableComponentKind::Bytecode)
        .expect("bytecode component");
    let mut bytecode: runmat_vm::Bytecode = serde_json::from_slice(&component.bytes).unwrap();
    bytecode.source_id = None;
    replace_component(
        &mut source_mismatch,
        runmat_execution::ExecutableComponentKind::Bytecode,
        &bytecode,
    );
    assert!(runmat_vm::admit_executable_unit(&source_mismatch.canonical_bytes().unwrap()).is_err());
}

#[test]
fn portable_function_request_invokes_the_admitted_local_registry_body() {
    use runmat_execution::{OutputContract, ProgramCallable, ProgramInvocationContext};
    use runmat_execution_artifact::{
        ExecutableForm, ProgramArtifact, ProgramBuildRecipe, ProgramExecutionRequest,
        ProgramExecutionResponse, ProgramTarget, PROGRAM_BUILD_RECIPE_SCHEMA_VERSION,
        PROGRAM_EXECUTION_REQUEST_SCHEMA_VERSION,
    };

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "portable-function-dispatch@1",
            "portableFunctionDispatch.m",
            "function result = portableFunctionDispatch()\nresult = 42;\nend\n",
        ),
        None,
    ))
    .expect("compile function unit");
    let envelope = unit.portable_envelope().expect("portable function product");
    assert_eq!(
        envelope.manifest.identity.entrypoint_kind,
        runmat_execution::ExecutableEntrypointKind::Function
    );
    assert_eq!(
        envelope.manifest.identity.entrypoint, "portableFunctionDispatch",
        "an exact registered source name remains the portable entrypoint"
    );
    let registry_payload = envelope
        .component(runmat_execution::ExecutableComponentKind::FunctionRegistry)
        .expect("function registry component");
    let registry: runmat_vm::FunctionRegistry =
        serde_json::from_slice(&registry_payload.bytes).expect("decode function registry");
    let local_function = registry
        .resolve_name("portableFunctionDispatch")
        .expect("selected local body");
    let portable_function = envelope.manifest.identity.entrypoint_function.unwrap();
    assert_eq!(
        registry.get(local_function).unwrap().portable_function,
        portable_function
    );
    assert_ne!(
        local_function.0, portable_function.0 as usize,
        "the round trip must exercise distinct local and portable IDs"
    );

    let recipe = ProgramBuildRecipe {
        schema_version: PROGRAM_BUILD_RECIPE_SCHEMA_VERSION,
        program_revision: envelope.manifest.identity.program.clone(),
        entrypoint: envelope.manifest.identity.entrypoint.clone(),
        outputs: OutputContract {
            requested_outputs: 1,
            owned_work: None,
        },
        execution_mode: "interpreter".into(),
        target: ProgramTarget::portable("portable-function-dispatch-test"),
        interop: envelope.manifest.interop.clone(),
        foreign_policy: None,
        accelerators: Vec::new(),
        features: Default::default(),
        compile_options: Default::default(),
        source_objects: Vec::new(),
        expected_artifact_id: None,
    };
    let artifact = ProgramArtifact::materialize(
        &recipe,
        ExecutableForm::ExecutableUnitV4,
        envelope.canonical_bytes().expect("canonical unit"),
    )
    .expect("program artifact");
    let request = ProgramExecutionRequest {
        controls: runmat_execution::ProgramInvocationControls::full(),
        console: None,
        environment: runmat_execution::EnvironmentSnapshot::default(),
        schema_version: PROGRAM_EXECUTION_REQUEST_SCHEMA_VERSION,
        recipe,
        artifact,
        callable: ProgramCallable::semantic(portable_function, None),
        context: ProgramInvocationContext::Direct,
        assignment: None,
        job_id: None,
        arguments: Vec::new(),
        requested_outputs: 1,
    };
    let mut wrong_callable = request.clone();
    wrong_callable.callable = ProgramCallable::semantic(
        runmat_types::ProgramFunctionId(portable_function.0 + 1),
        None,
    );
    assert!(matches!(
        block_on(runmat_vm::execute_program_request(wrong_callable)),
        ProgramExecutionResponse::Failure { .. }
    ));

    let response = block_on(runmat_vm::execute_program_request(request));
    let ProgramExecutionResponse::Success { outputs } = response else {
        panic!("exact function unit must execute: {response:?}");
    };
    assert_eq!(outputs.len(), 1);
    assert_eq!(
        runmat_runtime::execution::value_codec::decode_inline_value(&outputs[0])
            .expect("inline function result"),
        runmat_value::Value::Num(42.0)
    );
}

#[test]
fn class_constructor_manifest_uses_its_exact_admitted_registry_name() {
    for relative_path in ["SeedDerived.m", "+pkg/SeedDerived.m"] {
        let mut session = RunMatSession::with_options(false, false).expect("session init");
        let unit = block_on(session.compile_executable_unit(
            ExecutableSource::new(
                format!("constructor-entrypoint-{relative_path}"),
                relative_path,
                "classdef SeedDerived < handle\n methods\n function obj = SeedDerived()\n end\n end\nend",
            ),
            None,
        ))
        .expect("compile class source");
        // A package request enters the dynamic loader under pkg.SeedDerived,
        // whose source-local class declaration is still SeedDerived.
        let envelope = unit
            .portable_envelope_for(Some("SeedDerived"))
            .expect("class constructor product");
        assert_eq!(
            envelope.manifest.identity.entrypoint,
            "SeedDerived.SeedDerived"
        );
        let registry_payload = envelope
            .component(runmat_execution::ExecutableComponentKind::FunctionRegistry)
            .expect("function registry component");
        let registry: runmat_vm::FunctionRegistry =
            serde_json::from_slice(&registry_payload.bytes).expect("decode function registry");
        let selected = registry
            .resolve_name(&envelope.manifest.identity.entrypoint)
            .expect("constructor has an exact registered name");
        let selected_body = registry.get(selected).expect("registered constructor body");
        assert_eq!(
            selected_body.portable_function,
            envelope.manifest.identity.entrypoint_function.unwrap()
        );
        assert_eq!(
            selected_body.binding_origin,
            Some(
                runmat_execution::FunctionBindingOrigin::from_revision(
                    &envelope.manifest.identity.program,
                    selected_body.portable_function,
                )
                .expect("constructor origin")
            )
        );
        let bytes = envelope.canonical_bytes().expect("canonical class product");
        runmat_vm::admit_executable_unit(&bytes).expect("admit class constructor product");
        crate::ExecutableUnit::from_portable_envelope(&envelope)
            .expect("registered constructor alias survives an exact-origin round trip");

        // Every imported component keeps its exact paired version, including
        // a new product whose optional fields are all omitted. Reconstructing
        // the compiler registry must not silently upgrade/downgrade it.
        for revision in [
            runmat_vm::InstructionWireRevision::Legacy,
            runmat_vm::InstructionWireRevision::DisplayFacts,
        ] {
            let mut versioned = envelope.clone();
            for kind in [
                runmat_execution::ExecutableComponentKind::Bytecode,
                runmat_execution::ExecutableComponentKind::FunctionRegistry,
            ] {
                let mut value: serde_json::Value =
                    serde_json::from_slice(&versioned.component(kind).unwrap().bytes).unwrap();
                omit_display_attributes(&mut value);
                replace_component(&mut versioned, kind, &value);
            }
            set_instruction_pair(
                &mut versioned,
                revision.bytecode_schema(),
                revision.function_registry_schema(),
            );
            let admitted =
                runmat_vm::admit_executable_unit(&versioned.canonical_bytes().unwrap()).unwrap();
            assert_eq!(admitted.bytecode().artifact_revision, revision);
            assert_eq!(admitted.registry().artifact_revision, revision);
            let restored = crate::ExecutableUnit::from_portable_envelope(&versioned).unwrap();
            assert_eq!(
                restored.portable_envelope_for(Some("SeedDerived")).unwrap(),
                versioned
            );
            for pair in [(27, 20), (28, 19), (26, 18)] {
                let mut mixed = versioned.clone();
                set_instruction_pair(&mut mixed, pair.0, pair.1);
                assert!(
                    runmat_vm::admit_executable_unit(&mixed.canonical_bytes().unwrap()).is_err()
                );
                assert!(crate::ExecutableUnit::from_portable_envelope(&mixed).is_err());
            }
        }
        let mut disguised = envelope.clone();
        set_instruction_pair(&mut disguised, 27, 19);
        assert!(runmat_vm::admit_executable_unit(&disguised.canonical_bytes().unwrap()).is_err());
        assert!(crate::ExecutableUnit::from_portable_envelope(&disguised).is_err());

        let mut wrong_name = envelope.clone();
        wrong_name.manifest.identity.entrypoint = "SeedDerived".into();
        let error = runmat_vm::admit_executable_unit(
            &wrong_name
                .canonical_bytes()
                .expect("canonical name mismatch"),
        )
        .expect_err("a public class alias is not a registered constructor name");
        assert!(
            error.to_string().contains(
                "executable entrypoint identity disagrees with its admitted function body"
            ),
            "{error}"
        );

        let mut wrong_function = envelope;
        wrong_function.manifest.identity.entrypoint_function = Some(
            runmat_types::ProgramFunctionId(selected_body.portable_function.0 + 1),
        );
        let error = runmat_vm::admit_executable_unit(
            &wrong_function
                .canonical_bytes()
                .expect("canonical function mismatch"),
        )
        .expect_err("the admitted registry must match the portable function identity");
        assert!(
            error.to_string().contains(
                "executable entrypoint identity disagrees with its admitted function body"
            ),
            "{error}"
        );
    }
}

fn set_instruction_pair(
    envelope: &mut runmat_execution::ExecutableUnitEnvelope,
    bytecode: u16,
    registry: u16,
) {
    use runmat_execution::ExecutableComponentKind as Kind;
    envelope.manifest.revisions.bytecode_schema = bytecode;
    envelope.manifest.revisions.function_registry_schema = registry;
    for descriptor in &mut envelope.manifest.components {
        match descriptor.kind {
            Kind::Bytecode => descriptor.schema_version = bytecode,
            Kind::FunctionRegistry => descriptor.schema_version = registry,
            _ => {}
        }
    }
}

fn omit_display_attributes(value: &mut serde_json::Value) {
    if let Some(class) = value.get_mut("RegisterClass") {
        class.as_object_mut().unwrap().remove("display");
        for property in class["properties"].as_array_mut().unwrap() {
            let property = property.as_object_mut().unwrap();
            property.remove("is_hidden");
            property.remove("is_abstract");
        }
        for method in class["methods"].as_array_mut().unwrap() {
            method.as_object_mut().unwrap().remove("display");
        }
    }
    match value {
        serde_json::Value::Object(fields) => {
            for child in fields.values_mut() {
                omit_display_attributes(child);
            }
        }
        serde_json::Value::Array(elements) => {
            for child in elements {
                omit_display_attributes(child);
            }
        }
        _ => {}
    }
}

fn replace_component(
    envelope: &mut runmat_execution::ExecutableUnitEnvelope,
    kind: runmat_execution::ExecutableComponentKind,
    value: &impl serde::Serialize,
) {
    let bytes = serde_json::to_vec(value).expect("encode mismatched component");
    envelope
        .payloads
        .iter_mut()
        .find(|payload| payload.kind == kind)
        .expect("component payload")
        .bytes = bytes.clone();
    let descriptor = envelope
        .manifest
        .components
        .iter_mut()
        .find(|descriptor| descriptor.kind == kind)
        .expect("component descriptor");
    *descriptor = runmat_execution::ExecutableComponentDescriptor::from_payload(
        kind,
        descriptor.schema_version,
        &bytes,
    )
    .expect("updated component descriptor");
}

#[test]
fn portable_function_statement_stop_preserves_arguments_and_return_value() {
    use futures::future::{join, select, Either};

    let mut session = RunMatSession::with_options(false, false).unwrap();
    let source = "function output = pausedFunction(input)\ndisp('before-function-stop');\noutput = input + 1;\n% select the next executable line\ndisp('resumed-function');\noutput = output + 1;\nend\n";
    #[cfg(not(target_arch = "wasm32"))]
    let temp = tempfile::tempdir().unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    let unit = {
        let _filesystem = runmat_filesystem::provider_override_lock();
        let file = temp.path().join("pausedFunction.m");
        std::fs::write(&file, source).unwrap();
        let unit = block_on(session.compile_source_for_statement_stop(file.to_str().unwrap()))
            .expect("the session prepares the selected file without execution");
        assert_eq!(unit.source().text, source);
        let location = unit
            .locate_debugger_statement(
                session.runtime_context(),
                None,
                runmat_parser::debugger::DebugStopLocation::Line(
                    std::num::NonZeroUsize::new(4).unwrap(),
                ),
            )
            .unwrap()
            .unwrap();
        let site = location
            .source_site()
            .expect("saved source issues a breakpoint address");
        session
            .runtime_context()
            .record_source_breakpoint(site.clone(), None)
            .unwrap();
        session
            .runtime_context()
            .clone()
            .record_source_breakpoint(site.clone(), Some("input > 0"))
            .unwrap();
        // Both pause routes below must execute the admitted source, not the
        // current file behind the same name.
        std::fs::write(
            &file,
            source.replacen("output = input + 1;", "output = input + 3;", 1),
        )
        .unwrap();
        let edited =
            block_on(session.compile_source_for_statement_stop(file.to_str().unwrap())).unwrap();
        let lookup = |unit: &ExecutableUnit| {
            let runtime = unit
                .bind_runtime_sources(session.runtime_context().clone())
                .unwrap();
            let owner = unit.selected_source_owner(&runtime).unwrap();
            let source = runtime
                .program_source_ref(unit.primary_source_id().unwrap())
                .unwrap();
            runtime.source_breakpoint_at(&owner, source, location.span)
        };
        assert_eq!(lookup(&unit).unwrap().condition(), Some("input > 0"));
        assert!(
            lookup(&edited).is_none(),
            "an edit invalidates the original file revision even when offsets match"
        );
        let worker = session
            .runtime_context()
            .fork_selected_script_worker()
            .unwrap();
        assert!(worker.record_source_breakpoint(site.clone(), None).is_err());
        assert!(!worker.remove_source_breakpoint(site));
        assert!(session.runtime_context().remove_source_breakpoint(site));
        assert!(lookup(&unit).is_none());
        unit
    };
    #[cfg(target_arch = "wasm32")]
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new("core-function-stop-test@1", "pausedFunction.m", source),
        None,
    ))
    .unwrap();
    let envelope = unit.portable_envelope().unwrap();
    let bound = runmat_vm::admit_executable_unit(&envelope.canonical_bytes().unwrap())
        .unwrap()
        .bind_runtime_sources_with_records(
            session.runtime_context().clone(),
            unit.source_map().runtime_records(),
        )
        .unwrap();
    let runtime = bound.runtime();
    let take_console = || {
        let _active = runtime.enter();
        runmat_runtime::console::take_thread_buffer()
    };
    drop(take_console());
    let (prepared, reached) = bound
        .prepare_function_statement_stop(
            runtime,
            runmat_vm::SelectedStatementBody::Entrypoint,
            runmat_vm::SelectedStatementLine::AtOrAfter(std::num::NonZeroUsize::new(4).unwrap()),
        )
        .unwrap()
        .expect("comment line resolves inside the selected function");
    let arguments = runmat_runtime::call::BuiltinArguments::from_borrowed(
        &[runmat_value::Value::Num(40.)],
        Some(runtime),
    )
    .unwrap()
    .into_function_arguments();
    let execution = std::pin::pin!(prepared.invoke(arguments, 1, None));
    let Either::Left((Ok(paused), execution)) = block_on(select(reached, execution)) else {
        panic!("the function must pause before returning");
    };
    assert_eq!(paused.line(), 5);
    assert_eq!(
        paused.origin().function,
        envelope.manifest.identity.entrypoint_function.unwrap()
    );
    let output = take_console();
    assert_eq!(output.len(), 1);
    assert_eq!(output[0].text.trim(), "before-function-stop");
    paused.resume().unwrap();
    let result = block_on(execution).unwrap();
    assert_eq!(result.as_slice(), &[runmat_value::Value::Num(42.)]);
    let output = take_console();
    assert_eq!(output.len(), 1);
    assert_eq!(output[0].text.trim(), "resumed-function");

    #[cfg(not(target_arch = "wasm32"))]
    {
        let owner = bound.selected_source_owner().unwrap();
        let site = |line| {
            let selected = bound
                .selected_statement_site(
                    runtime,
                    runmat_vm::SelectedStatementBody::Entrypoint,
                    runmat_vm::SelectedStatementLine::AtOrAfter(
                        std::num::NonZeroUsize::new(line).unwrap(),
                    ),
                )
                .unwrap()
                .unwrap();
            runtime
                .debugger_source_site(owner, selected.source(), selected.span())
                .unwrap()
        };
        let early = site(2);
        let late = site(5);
        for exercise_conditions in [false, true] {
            runtime
                .record_source_breakpoint(early.clone(), None)
                .unwrap();
            runtime
                .record_source_breakpoint(late.clone(), None)
                .unwrap();
            let Some((runmat_vm::PreparedRegisteredStatementStop::Function(registered), reached)) =
                bound
                    .prepare_registered_statement_stop(
                        runtime,
                        runmat_vm::SelectedStatementBody::Entrypoint,
                    )
                    .unwrap()
            else {
                panic!("registered sites select the admitted function")
            };
            if exercise_conditions {
                runtime
                    .record_source_breakpoint(early.clone(), Some("input < 0"))
                    .unwrap();
                runtime
                    .record_source_breakpoint(late.clone(), Some("output == input + 1"))
                    .unwrap();
            } else {
                assert!(runtime.remove_source_breakpoint(&early));
            }
            let arguments = runmat_runtime::call::BuiltinArguments::from_borrowed(
                &[runmat_value::Value::Num(40.)],
                Some(runtime),
            )
            .unwrap()
            .into_function_arguments();
            let execution = std::pin::pin!(registered.invoke(arguments, 1, None));
            let Either::Left((Ok(paused), execution)) = block_on(select(reached, execution)) else {
                panic!("the reachable registered site should pause the original function")
            };
            assert_eq!(paused.line(), 5);
            let output = take_console();
            assert_eq!(output.len(), 1);
            assert_eq!(output[0].text.trim(), "before-function-stop");
            paused.resume().unwrap();
            assert_eq!(
                block_on(execution).unwrap().as_slice(),
                &[runmat_value::Value::Num(42.)]
            );
            let output = take_console();
            assert_eq!(output.len(), 1);
            assert_eq!(output[0].text.trim(), "resumed-function");
            assert_eq!(
                runtime.remove_source_breakpoint(&early),
                exercise_conditions
            );
            assert!(runtime.remove_source_breakpoint(&late));
        }
        assert!(bound
            .prepare_registered_statement_stop(
                runtime,
                runmat_vm::SelectedStatementBody::Entrypoint
            )
            .unwrap()
            .is_none());
    }

    // The native Core path uses the session's projected registry. It must
    // choose the same function and keep that invocation's original outputs.
    let invocation = || {
        let mut call = crate::ProcedureInvocation::function(
            "pausedFunction",
            vec![runmat_value::Value::Num(40.)],
        );
        call.requested_outputs = 1;
        call
    };
    let control = crate::InvocationControl::default();
    let at = |line| {
        runmat_vm::SelectedStatementLine::AtOrAfter(std::num::NonZeroUsize::new(line).unwrap())
    };
    {
        let (execution, reached) =
            session.invoke_function_with_statement_stop(&unit, invocation(), at(4), &control);
        let execution = std::pin::pin!(execution);
        let Either::Left((Ok(paused), execution)) = block_on(select(reached, execution)) else {
            panic!("Core must pause the selected function before returning");
        };
        assert_eq!(paused.line(), 5);
        let output = take_console();
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].text.trim(), "before-function-stop");
        paused.resume().unwrap();
        assert_eq!(
            block_on(execution).unwrap().as_slice(),
            &[runmat_value::Value::Num(42.)]
        );
        let output = take_console();
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].text.trim(), "resumed-function");
    }

    let (execution, reached) =
        session.invoke_function_with_statement_stop(&unit, invocation(), at(999), &control);
    let (outcome, paused) = block_on(join(execution, reached));
    assert!(paused.is_err());
    assert_eq!(
        outcome.unwrap().as_slice(),
        &[runmat_value::Value::Num(42.)]
    );
    assert_eq!(take_console().len(), 2);

    #[cfg(not(target_arch = "wasm32"))]
    {
        let filename = temp.path().join("pausedFunction.m");
        std::fs::write(&filename, source).unwrap();
        let location = block_on(session.record_file_breakpoint(
            runmat_parser::debugger::DebugStopFile {
                path: filename.to_str().unwrap(),
                function_path: None,
            },
            runmat_parser::debugger::DebugStopLocation::Line(
                std::num::NonZeroUsize::new(4).unwrap(),
            ),
            Some("output == 41"),
        ))
        .unwrap();
        assert_eq!(location.line, 5);
        {
            let (execution, reached) = session.invoke_executable_with_registered_breakpoints(
                &unit,
                invocation(),
                &control,
            );
            let execution = std::pin::pin!(execution);
            let Either::Left((Ok(paused), execution)) = block_on(select(reached, execution)) else {
                panic!("Core must suspend the selected function at the recorded site");
            };
            assert_eq!(paused.line(), 5);
            assert_eq!(paused.origin(), location.origin);
            assert_eq!(take_console()[0].text.trim(), "before-function-stop");
            paused.resume().unwrap();
            assert_eq!(
                block_on(execution).unwrap().as_slice(),
                &[runmat_value::Value::Num(42.)]
            );
            assert_eq!(take_console()[0].text.trim(), "resumed-function");
        }
        let later = block_on(session.record_file_breakpoint(
            runmat_parser::debugger::DebugStopFile {
                path: filename.to_str().unwrap(),
                function_path: None,
            },
            runmat_parser::debugger::DebugStopLocation::Line(
                std::num::NonZeroUsize::new(6).unwrap(),
            ),
            None,
        ))
        .unwrap();
        let prompts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = prompts.clone();
        session.install_async_input_handler(move |request| {
            let index = seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            assert!(matches!(
                request.kind,
                crate::InputRequestKind::Line { echo: true }
            ));
            assert_eq!(
                request.prompt,
                ["Paused at line 5\nK>> ", "Paused at line 6\nK>> "][index]
            );
            async { Ok(crate::InputResponse::Line("dbcont".into())) }
        });
        for ordinary in [false, true] {
            prompts.store(0, std::sync::atomic::Ordering::Relaxed);
            let outcome = if ordinary {
                block_on(session.invoke_executable(&unit, invocation(), &control))
            } else {
                block_on(session.invoke_executable_with_debugger_input(
                    &unit,
                    invocation(),
                    &control,
                ))
            };
            assert_eq!(
                outcome.unwrap().as_slice(),
                &[runmat_value::Value::Num(42.)]
            );
            assert_eq!(prompts.load(std::sync::atomic::Ordering::Relaxed), 2);
            let output = take_console();
            assert_eq!(output.len(), 2);
            assert_eq!(output[0].text.trim(), "before-function-stop");
            assert_eq!(output[1].text.trim(), "resumed-function");
        }
        assert!(session
            .runtime_context()
            .remove_source_breakpoint(location.source_site().unwrap()));
        assert!(session
            .runtime_context()
            .remove_source_breakpoint(later.source_site().unwrap()));
        let (execution, reached) =
            session.invoke_executable_with_registered_breakpoints(&unit, invocation(), &control);
        let (outcome, paused) = block_on(join(execution, reached));
        assert!(paused.is_err());
        assert_eq!(
            outcome.unwrap().as_slice(),
            &[runmat_value::Value::Num(42.)]
        );
        assert_eq!(take_console().len(), 2);

        let script = temp.path().join("pausedScript.m");
        std::fs::write(&script, "debugValue = 41;\ndebugValue = debugValue + 1;\n").unwrap();
        let script_path = script.to_str().unwrap();
        let command_request = |session: &mut RunMatSession, text: &str| {
            block_on(session.execute_request(crate::abi::ExecutionRequest {
                source: crate::abi::SourceInput::Text {
                    name: "<debugger test>".into(),
                    text: text.into(),
                },
                compatibility: crate::CompatMode::RunMat,
                host_policy: crate::abi::HostExecutionPolicy::default(),
                requested_outputs: runmat_hir::RequestedOutputCount::Zero,
                workspace: crate::abi::WorkspaceHandle(uuid::Uuid::from_u128(96)),
                outside_effects: Default::default(),
            }))
            .result
            .unwrap_or_else(|error| panic!("debugger request failed: {text}\n{error:?}"))
        };
        let command = format!(
            "dbstop in '{}' at 2 if debugValue == 41",
            script_path.replace('\'', "''")
        );
        let registration = command_request(&mut session, &command);
        assert!(!registration.has_errors(), "{registration:?}");
        assert!(
            registration.stdin_events.is_empty(),
            "registration must not execute the file"
        );
        drop(registration);
        let requests = prompts.clone();
        prompts.store(0, std::sync::atomic::Ordering::Relaxed);
        session.install_async_input_handler(move |request| {
            requests.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(request.prompt, "Paused at line 2\nK>> ");
            async { Ok(crate::InputResponse::Line("dbcont".into())) }
        });
        let outcome = block_on(session.execute_request(crate::abi::ExecutionRequest {
            source: crate::abi::SourceInput::Path(script_path.into()),
            compatibility: crate::CompatMode::RunMat,
            host_policy: crate::abi::HostExecutionPolicy::default(),
            requested_outputs: runmat_hir::RequestedOutputCount::Zero,
            workspace: crate::abi::WorkspaceHandle(uuid::Uuid::from_u128(96)),
            outside_effects: Default::default(),
        }))
        .result
        .unwrap();
        assert!(!outcome.has_errors(), "{outcome:?}");
        assert_eq!(prompts.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(outcome.stdin_events.len(), 1);
        drop(outcome);
        prompts.store(0, std::sync::atomic::Ordering::Relaxed);
        let through_run = command_request(
            &mut session,
            &format!(
                "debugValue = 0; run('{}'); assert(debugValue == 42);",
                script_path.replace('\'', "''")
            ),
        );
        assert!(!through_run.has_errors(), "{through_run:?}");
        assert_eq!(prompts.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(through_run.stdin_events.len(), 1);
        drop(through_run);
        let script_unit = block_on(session.compile_source_for_statement_stop(script_path)).unwrap();
        let saved = command_request(&mut session,
            "s = dbstatus('-completenames'); assert(isstruct(s) && s.line == 2 && strcmp(s.expression{1},'debugValue == 41'));",
        );
        assert!(!saved.has_errors(), "{saved:?}");
        drop(saved);
        let clear = format!(
            "dbclear('in','{}','at','2');",
            script_path.replace('\'', "''")
        );
        let cleared = command_request(&mut session, &clear);
        assert!(!cleared.has_errors(), "{cleared:?}");
        assert!(!session.runtime_context().has_source_breakpoints());
        drop(cleared);

        let invalid = command_request(
            &mut session,
            "bad = [s s]; bad(2).file = 'missing_breakpoint_fixture.m'; dbstop(bad);",
        );
        assert!(
            invalid
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.code == "RunMat:dbstop:FileNotFound"),
            "a missing file must reject the saved list: {invalid:?}"
        );
        assert!(
            !session.runtime_context().has_source_breakpoints(),
            "restore must not publish only the first file"
        );
        drop(invalid);
        let restored = command_request(&mut session, "dbstop(s);");
        assert!(!restored.has_errors(), "{restored:?}");
        drop(restored);
        prompts.store(0, std::sync::atomic::Ordering::Relaxed);
        assert!(block_on(session.invoke_executable(
            &script_unit,
            crate::ProcedureInvocation::entrypoint(),
            &control,
        ))
        .unwrap()
        .as_slice()
        .is_empty());
        assert_eq!(prompts.load(std::sync::atomic::Ordering::Relaxed), 1);
        let cleared = command_request(
            &mut session,
            "dbclear all; b = dbstatus; assert(isstruct(b) && isempty(b));",
        );
        assert!(!cleared.has_errors(), "{cleared:?}");
        assert!(!session.runtime_context().has_source_breakpoints());
        drop(cleared);

        let event = command_request(&mut session,
            "dbstop if unsuppressed output; savedEvent = dbstatus; dbclear('if','unsuppressed','output'); dbstop(savedEvent);",
        );
        assert!(!event.has_errors(), "{event:?}");
        drop(event);
        let observed = prompts.clone();
        prompts.store(0, std::sync::atomic::Ordering::Relaxed);
        session.install_async_input_handler(move |request| {
            observed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(request.prompt, "Paused at line 3\nK>> ");
            async { Ok(crate::InputResponse::Line("dbcont".into())) }
        });
        let execution = command_request(
            &mut session,
            "quiet = 1;\ndisp('ordinary output');\nvisible = 42\nassert(visible == 42);",
        );
        assert!(!execution.has_errors(), "{execution:?}");
        assert_eq!(prompts.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(execution.stdin_events.len(), 1);
        drop(execution);
        let cleared = command_request(&mut session, "dbclear all;");
        assert!(!cleared.has_errors(), "{cleared:?}");
        assert!(!session.runtime_context().has_debugger_breakpoints());
        drop(cleared);

        let observed = prompts.clone();
        prompts.store(0, std::sync::atomic::Ordering::Relaxed);
        session.install_async_input_handler(move |request| {
            observed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(request.prompt, "Paused at line 6\nK>> ");
            async { Ok(crate::InputResponse::Line("dbcont".into())) }
        });
        let warning = command_request(
            &mut session,
            concat!(
                "dbstop if warning RunMat:Fixture:Match;\n",
                "warning('off','RunMat:Fixture:Match');\n",
                "warning('RunMat:Fixture:Match','suppressed');\n",
                "warning('RunMat:Fixture:Other','unmatched');\n",
                "warning('on','RunMat:Fixture:Match');\n",
                "warning('RunMat:Fixture:Match','pause once');\n",
                "dbclear('if','warning');\n",
                "warning('RunMat:Fixture:Match','cleared');\n",
            ),
        );
        assert!(!warning.has_errors(), "{warning:?}");
        assert_eq!(prompts.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert!(!session.runtime_context().has_debugger_breakpoints());

        let observed = prompts.clone();
        prompts.store(0, std::sync::atomic::Ordering::Relaxed);
        session.install_async_input_handler(move |request| {
            observed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(request.prompt, "Paused at line 1\nK>> ");
            async { Ok(crate::InputResponse::Line("dbcont".into())) }
        });
        let setup = command_request(
            &mut session,
            "dbstop if error; dbstop if caught error RunMat:Fixture:Nested; savedErrors = dbstatus; dbclear all; dbstop(savedErrors);",
        );
        assert!(!setup.has_errors(), "{setup:?}");
        drop(setup);
        let caught = command_request(
            &mut session,
            concat!(
                "fail = @() error('RunMat:Fixture:Nested','nested failure');\n",
                "try\n  value = 1 + fail();\ncatch e\n",
                "  assert(strcmp(e.identifier, 'RunMat:Fixture:Nested'));\nend\n",
                "try\n  error('RunMat:Fixture:Other','unmatched');\ncatch\nend\n",
            ),
        );
        assert!(!caught.has_errors(), "{caught:?}");
        assert_eq!(prompts.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(caught.stdin_events.len(), 1);
        drop(caught);

        let observed = prompts.clone();
        prompts.store(0, std::sync::atomic::Ordering::Relaxed);
        session.install_async_input_handler(move |request| {
            observed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(request.prompt, "Paused at line 2\nK>> ");
            async { Ok(crate::InputResponse::Line("dbcont".into())) }
        });
        let uncaught = command_request(
            &mut session,
            "dbclear if caught error;\nerror('RunMat:Fixture:Final','uncaught');",
        );
        assert!(uncaught
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "RunMat:Fixture:Final"));
        assert_eq!(prompts.load(std::sync::atomic::Ordering::Relaxed), 1);
        drop(uncaught);
        let cleared = command_request(&mut session, "dbclear if error;");
        assert!(!cleared.has_errors(), "{cleared:?}");
        assert!(!session.runtime_context().has_debugger_breakpoints());
        drop(cleared);

        let observed = prompts.clone();
        prompts.store(0, std::sync::atomic::Ordering::Relaxed);
        session.install_async_input_handler(move |request| {
            let index = observed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(
                request.prompt,
                [
                    "Paused at line 4\nK>> ",
                    "Paused at line 5\nK>> ",
                    "Paused at line 6\nK>> ",
                ][index]
            );
            async { Ok(crate::InputResponse::Line("dbcont".into())) }
        });
        let nonfinite = command_request(
            &mut session,
            concat!(
                "zero = 0; seed = zero ./ zero;\n",
                "dbstop if naninf; savedNonfinite = dbstatus; dbclear all; dbstop(savedNonfinite);\n",
                "assert(isnan(seed));\n",
                "assert(all(isnan([zero zero] ./ zero)));\n",
                "assert(isinf(log(zero)));\n",
                "copy = seed;\n",
                "dbclear if naninf;\n",
                "assert(isinf(log(zero)));\n",
            ),
        );
        assert!(!nonfinite.has_errors(), "{nonfinite:?}");
        assert_eq!(prompts.load(std::sync::atomic::Ordering::Relaxed), 3);
        assert_eq!(nonfinite.stdin_events.len(), 3);
        assert!(!session.runtime_context().has_debugger_breakpoints());
        drop(nonfinite);

        let anonymous_file = temp.path().join("anonymousStops.m");
        std::fs::write(
            &anonymous_file,
            concat!(
                "% Two functions share a definition line.\n",
                "first = @(x) x + 1; second = @(x) finishAnonymous(x);\n",
                "assert(first(40) == 41);\n",
                "assert(second(40) == 42);\n",
                "function y = finishAnonymous(x)\n",
                "assert(strcmp(input('expression reached','s'), 'go'));\n",
                "y = x + 2;\nend\n",
            ),
        )
        .unwrap();
        let anonymous_path = anonymous_file.to_str().unwrap();
        let quoted_path = anonymous_path.replace('\'', "''");
        let register = format!("dbstop in '{quoted_path}' at 2@2");
        let recorded = command_request(&mut session, &register);
        assert!(!recorded.has_errors(), "{recorded:?}");
        assert!(recorded.stdin_events.is_empty());
        drop(recorded);
        let saved = command_request(
            &mut session,
            "anonStops = dbstatus; assert(anonStops.line == 2 && anonStops.anonymous == 2); dbclear all; dbstop(anonStops);",
        );
        assert!(!saved.has_errors(), "{saved:?}");
        drop(saved);

        let observed = prompts.clone();
        prompts.store(0, std::sync::atomic::Ordering::Relaxed);
        session.install_async_input_handler(move |request| {
            let reply = match observed.fetch_add(1, std::sync::atomic::Ordering::Relaxed) {
                0 => {
                    assert_eq!(request.prompt, "expression reached");
                    "go"
                }
                1 => {
                    assert_eq!(request.prompt, "Paused at line 2\nK>> ");
                    "dbcont"
                }
                _ => panic!("the anonymous expression or its breakpoint was repeated"),
            };
            async move { Ok(crate::InputResponse::Line(reply.into())) }
        });
        let anonymous = block_on(session.execute_request(crate::abi::ExecutionRequest {
            source: crate::abi::SourceInput::Path(anonymous_path.into()),
            compatibility: crate::CompatMode::RunMat,
            host_policy: crate::abi::HostExecutionPolicy::default(),
            requested_outputs: runmat_hir::RequestedOutputCount::Zero,
            workspace: crate::abi::WorkspaceHandle(uuid::Uuid::from_u128(96)),
            outside_effects: Default::default(),
        }))
        .result
        .unwrap();
        assert!(!anonymous.has_errors(), "{anonymous:?}");
        assert_eq!(prompts.load(std::sync::atomic::Ordering::Relaxed), 2);
        drop(anonymous);
        let clear = format!("dbclear '{quoted_path}' 2@2;");
        let cleared = command_request(&mut session, &clear);
        assert!(!cleared.has_errors(), "{cleared:?}");
        assert!(!session.runtime_context().has_source_breakpoints());
    }
}

#[test]
fn portable_script_entrypoint_rejects_registry_and_layout_identity_mismatches() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let unit = block_on(session.compile_executable_unit(
        ExecutableSource::new(
            "core-script-entrypoint-mismatch-test@1",
            "script_entrypoint_mismatch.m",
            "% script fixture Ω\n\nanswer = localPlusOne(41);\nif answer\ndisp('after-stop');\nelse\ndisp('not reached');\nend\nfunction output = localPlusOne(input)\noutput = input + 1;\nend\n",
        ),
        None,
    ))
    .expect("compile script with a local function");
    let envelope = unit.portable_envelope().expect("portable script product");
    let bound = runmat_vm::admit_executable_unit(&envelope.canonical_bytes().unwrap())
        .unwrap()
        .bind_runtime_sources(session.runtime_context().clone())
        .unwrap();
    let target = runmat_vm::SelectedStatementBody::Entrypoint;
    let at = |line| {
        runmat_vm::SelectedStatementLine::AtOrAfter(std::num::NonZeroUsize::new(line).unwrap())
    };
    for request in [runmat_vm::SelectedStatementLine::First, at(2), at(3)] {
        let site = bound
            .selected_statement_site(bound.runtime(), target, request)
            .unwrap()
            .expect("the selected script needs a statement PC");
        assert_eq!(site.line(), 3);
        assert_eq!(site.revision(), &envelope.manifest.identity.program);
        assert_eq!(
            site.range().statement.function,
            envelope.manifest.identity.entrypoint_function.unwrap()
        );
        assert_eq!(
            site.range().start,
            bound.bytecode().resume_points[&site.range().statement]
        );
        assert!(site.range().start < site.range().end);
    }
    assert!(matches!(
        bound.selected_statement_site(bound.runtime(), target, at(4)),
        Err(runmat_vm::StatementSiteError::UnsupportedBoundary(_))
    ));
    assert_eq!(
        bound
            .selected_statement_site(bound.runtime(), target, at(5))
            .unwrap()
            .unwrap()
            .line(),
        5
    );
    assert!(
        bound
            .selected_statement_site(bound.runtime(), target, at(9))
            .unwrap()
            .is_none(),
        "the selected script body must not fall into its local function"
    );
    let file_site = |line| {
        bound.selected_primary_source_line(
            bound.runtime(),
            std::num::NonZeroUsize::new(line).unwrap(),
        )
    };
    assert_eq!(file_site(2).unwrap().unwrap().line(), 3);
    assert!(matches!(
        file_site(4),
        Err(runmat_vm::StatementSiteError::UnsupportedBoundary(_))
    ));
    let local = file_site(9)
        .unwrap()
        .expect("file-wide search reaches the local function");
    assert_eq!(local.line(), 10);
    let local_direct = unit
        .locate_debugger_statement(
            session.runtime_context(),
            None,
            runmat_parser::debugger::DebugStopLocation::Line(
                std::num::NonZeroUsize::new(9).unwrap(),
            ),
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        (local_direct.origin, local_direct.span),
        (local.origin(), local.span())
    );
    let script_direct = unit
        .locate_debugger_statement(
            session.runtime_context(),
            None,
            runmat_parser::debugger::DebugStopLocation::First,
        )
        .unwrap()
        .unwrap();
    assert_eq!(script_direct.line, 3);
    assert_ne!(
        Some(local.origin().function),
        envelope.manifest.identity.entrypoint_function
    );
    assert!(file_site(99).unwrap().is_none());
    {
        use futures::future::{select, Either};
        use runmat_execution::{CancellationReason, CancellationSource};
        use runmat_runtime::runtime_error::RuntimeFailureOrigin;

        let site = bound
            .selected_statement_site(bound.runtime(), target, at(5))
            .unwrap()
            .unwrap();
        for release in ["resume", "quit", "abandon", "cancel", "replace"] {
            let cancellation = CancellationSource::new();
            let runtime = bound
                .runtime()
                .clone()
                .with_cancellation_token(cancellation.token());
            let take_console = || {
                let _active = runtime.enter();
                runmat_runtime::console::take_thread_buffer()
            };
            drop(take_console());
            let (prepared, reached) = bound
                .prepare_script_statement_stop(&runtime, at(5))
                .unwrap()
                .expect("admit an exact interpreter statement");
            let execution = std::pin::pin!(
                prepared.execute(runmat_vm::InterpreterVars::from_owned(Vec::new()))
            );
            let Either::Left((Ok(paused), execution)) = block_on(select(reached, execution)) else {
                panic!("the interpreter must reach the real stop before completing");
            };
            assert_eq!(paused.line(), site.line());
            assert_eq!(paused.origin(), site.origin());
            assert_eq!(paused.instruction_pc(), site.range().start);
            assert!(
                take_console().is_empty(),
                "the stopped statement has not executed"
            );

            let outcome = match release {
                "resume" => {
                    paused.resume().unwrap();
                    block_on(execution)
                }
                "quit" => {
                    paused.quit().unwrap();
                    block_on(execution)
                }
                "abandon" => {
                    drop(paused);
                    block_on(execution)
                }
                "cancel" => {
                    assert!(cancellation.cancel(CancellationReason::User));
                    let outcome = block_on(execution);
                    assert!(
                        paused.resume().is_err(),
                        "a retired stop cannot release another frame"
                    );
                    outcome
                }
                "replace" => {
                    let replacement = CancellationSource::new();
                    let _scope = runtime.scoped_cancellation_token(replacement.token());
                    paused.resume().unwrap();
                    let outcome = block_on(execution);
                    assert!(!cancellation.token().is_cancelled());
                    outcome
                }
                _ => unreachable!(),
            };
            let output = take_console();
            if release == "resume" {
                assert!(outcome.outcome.is_ok());
                let emitted: Vec<_> = output
                    .iter()
                    .map(|entry| entry.text.as_str().trim())
                    .collect();
                assert_eq!(emitted, ["after-stop"]);
            } else {
                let error = outcome
                    .outcome
                    .expect_err("the original frame must retire without completing");
                if release == "replace" {
                    assert_eq!(error.identifier(), Some("RunMat:Debug:StaleStatementStop"));
                } else {
                    assert_eq!(
                        error.failure_origin(),
                        RuntimeFailureOrigin::ExecutionControlCancellation
                    );
                }
                assert!(
                    output.is_empty(),
                    "{release} must not execute the pending statement"
                );
            }
        }
    }
    {
        use futures::future::{join, select, Either};

        let runtime = session.runtime_context().clone();
        let take_console = || {
            let _active = runtime.enter();
            runmat_runtime::console::take_thread_buffer()
        };
        let assert_console = |expected: &[&str]| {
            let output = take_console();
            let messages: Vec<_> = output.iter().map(|entry| entry.text.trim()).collect();
            assert_eq!(messages, expected);
        };
        let before = session.stats().total_executions;
        let control = crate::InvocationControl::default();
        drop(take_console());
        for (line, hit) in [(5, true), (7, false), (100, false)] {
            let (execution, reached) =
                session.invoke_script_with_statement_stop(&unit, at(line), &control);
            let execution = std::pin::pin!(execution);
            if hit {
                let Either::Left((Ok(paused), execution)) = block_on(select(reached, execution))
                else {
                    panic!("Core must hold the real compiled script before it writes");
                };
                assert_eq!(paused.line(), 5);
                assert_console(&[]);
                paused.resume().unwrap();
                block_on(execution).expect("resume the original Core invocation");
            } else {
                let (terminal, event) = block_on(join(execution, reached));
                terminal.expect("Core must report success for an unhit statement");
                assert!(event.is_err());
            }
            assert_console(&["after-stop"]);
        }

        {
            let (execution, reached) =
                session.invoke_script_with_statement_stop(&unit, at(5), &control);
            let execution = std::pin::pin!(execution);
            let Either::Left((Ok(paused), execution)) = block_on(select(reached, execution)) else {
                panic!("Core must publish the reached stop before quit");
            };
            paused.quit().unwrap();
            let error =
                block_on(execution).expect_err("quit must retire the original Core invocation");
            assert!(
                matches!(error, crate::RunError::Runtime(error) if error.failure_origin()
                == runmat_runtime::runtime_error::RuntimeFailureOrigin::ExecutionControlCancellation)
            );
            assert_console(&[]);
        }

        block_on(session.invoke_executable(
            &unit,
            crate::ProcedureInvocation::entrypoint(),
            &control,
        ))
        .expect("an ordinary invocation still runs without any retained pause");
        assert_eq!(session.stats().total_executions, before + 5);
        assert_console(&["after-stop"]);
    }
    let registry_payload = envelope
        .component(runmat_execution::ExecutableComponentKind::FunctionRegistry)
        .expect("function registry payload");
    let registry: runmat_vm::FunctionRegistry =
        serde_json::from_slice(&registry_payload.bytes).expect("decode function registry");
    let local_function = crate::tests::local_function_named(&registry, "localPlusOne")
        .and_then(|function| registry.get(function))
        .expect("local function body");

    let mut registry_identity = envelope.clone();
    registry_identity.manifest.identity.entrypoint_function =
        Some(local_function.portable_function);
    let error = runmat_vm::admit_executable_unit(
        &registry_identity
            .canonical_bytes()
            .expect("canonical registry-identity mismatch"),
    )
    .expect_err("a script entrypoint cannot name a registry function body");
    assert!(
        error
            .to_string()
            .contains("script entrypoint does not identify synthetic MIR"),
        "{error}"
    );

    let local_mir_function = unit
        .native_function_id("localPlusOne")
        .expect("local MIR function identity");
    assert_ne!(
        unit.mir().functions[&local_mir_function].kind,
        runmat_hir::FunctionKind::SyntheticEntrypoint
    );
    let mut nonsynthetic_identity = envelope.clone();
    nonsynthetic_identity.manifest.identity.entrypoint_function = Some(
        unit.functions()
            .get(local_mir_function)
            .unwrap()
            .portable_function,
    );
    let error = runmat_vm::admit_executable_unit(
        &nonsynthetic_identity
            .canonical_bytes()
            .expect("canonical nonsynthetic MIR mismatch"),
    )
    .expect_err("a script entrypoint must identify synthetic MIR");
    assert!(
        error
            .to_string()
            .contains("script entrypoint does not identify synthetic MIR"),
        "{error}"
    );

    let mut kind_mismatch = envelope.clone();
    kind_mismatch.manifest.identity.entrypoint_kind =
        runmat_execution::ExecutableEntrypointKind::Function;
    let error = runmat_vm::admit_executable_unit(
        &kind_mismatch
            .canonical_bytes()
            .expect("canonical entrypoint-kind mismatch"),
    )
    .expect_err("a synthetic script entrypoint is not a registry function");
    assert!(
        error
            .to_string()
            .contains("executable entrypoint identity disagrees with its admitted function body: original origin is absent"),
        "{error}"
    );

    let mut layout_mismatch = envelope.clone();
    let layout_payload = layout_mismatch
        .component(runmat_execution::ExecutableComponentKind::VmLayout)
        .expect("VM layout payload");
    let mut layout: runmat_vm::VmAssemblyLayout =
        serde_json::from_slice(&layout_payload.bytes).expect("decode VM layout");
    let script_function = runmat_hir::FunctionId(
        usize::try_from(
            layout_mismatch
                .manifest
                .identity
                .entrypoint_function
                .unwrap()
                .0,
        )
        .expect("script function identity fits this host"),
    );
    let local_function = crate::tests::local_function_named(&registry, "localPlusOne")
        .expect("local function identity");
    let script_layout = layout
        .entrypoints
        .values_mut()
        .find(|entrypoint| entrypoint.target == script_function)
        .expect("script VM entrypoint");
    script_layout.target = local_function;
    replace_component(
        &mut layout_mismatch,
        runmat_execution::ExecutableComponentKind::VmLayout,
        &layout,
    );

    let error = runmat_vm::admit_executable_unit(
        &layout_mismatch
            .canonical_bytes()
            .expect("canonical VM-layout mismatch"),
    )
    .expect_err("script MIR and VM entrypoints must agree");
    assert!(
        error
            .to_string()
            .contains("script entrypoint identity disagrees with its admitted VM layout"),
        "{error}"
    );

    let bytecode_payload = envelope
        .component(runmat_execution::ExecutableComponentKind::Bytecode)
        .expect("bytecode payload");
    let bytecode: runmat_vm::Bytecode =
        serde_json::from_slice(&bytecode_payload.bytes).expect("decode bytecode");
    for source in [
        None,
        Some(runmat_vm::BytecodeSourceRef::Program(
            runmat_types::ProgramSourceId(1),
        )),
    ] {
        let mut source_mismatch = envelope.clone();
        let mut mismatched_bytecode = bytecode.clone();
        mismatched_bytecode.source_id = source;
        replace_component(
            &mut source_mismatch,
            runmat_execution::ExecutableComponentKind::Bytecode,
            &mismatched_bytecode,
        );
        let error = runmat_vm::admit_executable_unit(
            &source_mismatch
                .canonical_bytes()
                .expect("canonical source-identity mismatch"),
        )
        .expect_err("script bytecode must retain its exact primary source");
        assert!(
            error
                .to_string()
                .contains("script bytecode does not identify its primary MIR source"),
            "{error}"
        );
    }
}
