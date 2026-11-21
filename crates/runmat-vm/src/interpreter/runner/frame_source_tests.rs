use super::*;
use std::{collections::HashMap, rc::Rc};

use runmat_execution::{Digest, ExecutableSourceMapV2, ExecutableSourceRecordV2};
use runmat_types::{ProgramFunctionId, ProgramSourceId};

fn selected_runtime() -> runmat_runtime::context::RuntimeContext {
    selected_runtime_for("value = 1;")
}

fn selected_runtime_for(text: &str) -> runmat_runtime::context::RuntimeContext {
    let runtime = runmat_runtime::context::RuntimeContext::new(Rc::new(
        runmat_runtime::execution::RuntimeExecutionService::new(),
    ));
    let map = ExecutableSourceMapV2::new(vec![ExecutableSourceRecordV2 {
        source_id: ProgramSourceId(0),
        owner_identity: "fixture".into(),
        relative_path: "selected.m".into(),
        content_revision: Digest::sha256(text.as_bytes()),
        display_name: "selected.m".into(),
        text: text.into(),
    }])
    .expect("valid portable map");
    runmat_runtime::source_context::bind_portable_source_map_v2(runtime, &map)
        .expect("one selected source issuance")
}

#[test]
fn call_frame_basis_uses_selected_body_or_exact_script_table() {
    let runtime = selected_runtime();
    let issued = runtime
        .program_source_ref(ProgramSourceId(0))
        .expect("issued source");
    let mut script = Bytecode::with_instructions(Vec::new(), 0);
    script.source_id = Some(crate::BytecodeSourceRef::Runtime(issued));
    let expected = runtime
        .call_frame_source_owner_for_program_source(ProgramSourceId(0))
        .expect("selected table basis");
    let (script_basis, script_diagnostic) =
        selected_frame_source_basis(&script, &runtime).expect("selected script basis");
    assert_eq!(script_basis, expected);
    assert_eq!(script_diagnostic.display_name(), "selected.m");
    assert_eq!(script_diagnostic.line_column(Some((8, 8))), Some((1, 9)));

    let portable = runtime
        .portable_program_source_map()
        .expect("selected portable map");
    let owner =
        runmat_runtime::source_context::SelectedProgramSourceOwner::capture(&runtime, portable)
            .expect("bound owner");
    let program = Digest::sha256("selected program");
    let function = runmat_hir::FunctionId(7);
    let mut body = crate::FunctionBytecode {
        function,
        source_id: script.source_id,
        binding_origin: Some(runmat_execution::FunctionBindingOrigin {
            program,
            function: ProgramFunctionId(7),
        }),
        ..crate::FunctionBytecode::default()
    };
    body.display_name = "selected".into();
    let mut registry = crate::FunctionRegistry::new(HashMap::from([(function, body)]));
    registry
        .attach_selected_program_source_owner([function], program, &owner)
        .expect("exact function/source admission");
    script.active_function = Some(function);
    script.function_registry = registry;
    let (function_basis, function_diagnostic) =
        selected_frame_source_basis(&script, &runtime).expect("selected function basis");
    assert_eq!(function_basis, expected);
    assert_eq!(function_diagnostic.display_name(), "selected.m");
    assert_eq!(function_diagnostic.line_column(Some((8, 8))), Some((1, 9)));

    let rebound =
        runmat_runtime::source_context::bind_portable_source_map_v2(runtime.clone(), portable)
            .expect("same session may admit a separate identical source table");
    let new_basis = rebound
        .call_frame_source_owner_for_program_source(ProgramSourceId(0))
        .expect("new table basis");
    assert_ne!(expected, new_basis);
    let (rebound_basis, rebound_diagnostic) =
        selected_frame_source_basis(&script, &rebound).expect("retained function basis");
    assert_eq!(
        rebound_basis, expected,
        "a retained function keeps its old exact table through a later admission"
    );
    assert_eq!(rebound_diagnostic.display_name(), "selected.m");
    assert_eq!(rebound_diagnostic.line_column(Some((8, 8))), Some((1, 9)));

    script.source_id = None;
    assert!(selected_frame_source_basis(&script, &runtime).is_none());
    script.source_id = Some(crate::BytecodeSourceRef::Runtime(issued));
    script.active_function = Some(runmat_hir::FunctionId(8));
    assert!(selected_frame_source_basis(&script, &runtime).is_none());
    let script_runtime = runtime.with_invocation_arity(RuntimeInvocationArity::Script);
    let (script_basis, diagnostic) =
        selected_frame_source_basis(&script, &script_runtime).expect("synthetic script entry");
    assert_eq!(script_basis, expected);
    assert_eq!(diagnostic.line_column(Some((8, 8))), Some((1, 9)));
}

#[test]
fn ordered_semantic_entry_preserves_positions_source_and_legacy_frame() {
    use runmat_runtime::{call::RootedFunctionArguments, execution::RootedValues};
    use runmat_types::{
        FunctionInputLayout,
        FunctionInputTarget::{Bind, Ignore},
    };
    let source = r#"
function [counts, result] = selected(x, y)
    arguments
        x (1,1) double {mustBePositive}
        y (1,1) double = 5
    end
    if x > 40
        error('ordered fixture source');
    end
    counts = 10 * nargin + nargout;
    result = x + y;
end
function result = variadic(x, varargin)
    result = x + varargin{1} + nargin;
end
"#;
    let ast = runmat_parser::parse(source).unwrap();
    let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty()).unwrap();
    let mir = runmat_mir::lowering::lower_assembly(&hir.assembly).unwrap();
    let layout = crate::derive_layout(&hir.assembly, &mir).unwrap();
    let program = Digest::sha256(source.as_bytes());
    let mut bodies = crate::compile_semantic_function_registry(&hir.assembly, &mir).unwrap();
    let functions = bodies.keys().copied().collect::<Vec<_>>();
    for body in bodies.values_mut() {
        assert_eq!(
            body.source_id,
            Some(crate::BytecodeSourceRef::Program(ProgramSourceId(0))),
        );
        body.binding_origin = Some(runmat_execution::FunctionBindingOrigin {
            program,
            function: body.portable_function,
        });
    }
    let selected = hir
        .assembly
        .functions
        .iter()
        .find(|body| body.name.0 == "selected")
        .unwrap()
        .id;
    let variadic = hir
        .assembly
        .functions
        .iter()
        .find(|body| body.name.0 == "variadic")
        .unwrap()
        .id;
    let project = |function, body: &crate::FunctionBytecode| {
        let abi = &mir.bodies[&function].abi;
        let (positions, minimum) = if function == selected {
            (
                vec![
                    Ignore,
                    Bind(abi.fixed_inputs[0]),
                    Ignore,
                    Bind(abi.fixed_inputs[1]),
                ],
                2,
            )
        } else {
            (vec![Ignore, Bind(abi.fixed_inputs[0]), Ignore], 0)
        };
        let inputs =
            FunctionInputLayout::checked(function, positions, minimum, abi.varargin).unwrap();
        let projected = mir.project_ordered_function_inputs(&inputs).unwrap();
        layout.functions[&function]
            .project_ordered_function_inputs(&projected, body)
            .unwrap()
    };
    // Encode the compiler's portable body before issuing any live source
    // authority. Creating a projection does not change either portable codec.
    let compiled_body = &bodies[&selected];
    let body_bytes = serde_json::to_vec(compiled_body).unwrap();
    let abi_bytes = serde_json::to_vec(&layout.functions[&selected].frame_abi).unwrap();
    assert_eq!(project(selected, compiled_body).targets().fixed().len(), 4);
    assert_eq!(serde_json::to_vec(compiled_body).unwrap(), body_bytes);
    assert_eq!(
        serde_json::to_vec(&layout.functions[&selected].frame_abi).unwrap(),
        abi_bytes
    );
    let runtime = selected_runtime_for(source);
    let source_ref = runtime.program_source_ref(ProgramSourceId(0)).unwrap();
    let owner = runmat_runtime::source_context::SelectedProgramSourceOwner::capture(
        &runtime,
        runtime.portable_program_source_map().unwrap(),
    )
    .unwrap();
    let mut registry = FunctionRegistry::new(bodies);
    registry
        .project_current_source_ids(|source| {
            source
                .program()
                .and_then(|ordinal| runtime.program_source_ref(ordinal))
                .map(crate::BytecodeSourceRef::Runtime)
        })
        .unwrap();
    registry
        .attach_selected_program_source_owner(functions, program, &owner)
        .unwrap();
    let body = registry.get_current(selected).unwrap();
    assert_eq!(
        body.source_id,
        Some(crate::BytecodeSourceRef::Runtime(source_ref))
    );
    let refusal = serde_json::to_vec(body).unwrap_err();
    assert!(refusal
        .to_string()
        .contains("session source authority cannot enter portable bytecode"));
    let run = |function: runmat_hir::FunctionId, values, count, ordered| {
        futures::executor::block_on(invoke_rooted_semantic_function(
            function.0,
            RootedFunctionArguments::ordinary(RootedValues::in_context(values, &runtime).unwrap()),
            count,
            &registry,
            runtime.clone(),
            FunctionExecutionOptions {
                ordered_inputs: ordered,
                ..FunctionExecutionOptions::ordinary(None)
            },
            None,
        ))
    };
    let input = |x| vec![Value::string("ignored"), Value::Num(x)];
    let ordered = || Some(project(selected, body));
    assert_eq!(
        run(selected, input(7.), 2, ordered()).unwrap().as_slice(),
        &[Value::Num(22.), Value::Num(12.)]
    );
    assert_eq!(
        run(selected, vec![Value::Num(7.)], 1, None)
            .unwrap()
            .as_slice(),
        &[Value::Num(11.)]
    );
    let missing = run(selected, vec![Value::string("ignored")], 2, ordered()).unwrap_err();
    assert_eq!(missing.identifier(), Some("RunMat:NotEnoughInputs"));
    let invalid = run(selected, input(-1.), 2, ordered()).unwrap_err();
    assert_eq!(
        invalid.identifier(),
        Some("RunMat:ArgumentValidationFunction")
    );
    assert!(invalid.message().contains("argument #2"));
    let error = run(selected, input(41.), 1, ordered()).unwrap_err();
    assert!(error.context.call_frames.iter().any(|frame| {
        frame.function == "selected"
            && frame.source_id == runtime.program_source_id(ProgramSourceId(0)).map(|id| id.0)
    }));
    let rest = project(variadic, registry.get_current(variadic).unwrap());
    let args = vec![
        Value::string("ignored"),
        Value::Num(3.),
        Value::string("ignored"),
        Value::Num(8.),
    ];
    assert_eq!(
        run(variadic, args, 1, Some(rest)).unwrap().as_slice(),
        &[Value::Num(15.)]
    );
    let mut replacement = body.clone();
    replacement.definition_owner = std::sync::Arc::default();
    assert!(project(selected, body).verify_entry(&replacement).is_err());
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn semantic_profiler_records_selected_bodies_nested_parents_and_language_error_exit() {
    use runmat_runtime::context::{ProfilerCapacities, ProfilerHistoryMode};
    let runtime = selected_runtime();
    let issued = runtime.program_source_ref(ProgramSourceId(0)).unwrap();
    let source = runmat_runtime::source_context::SelectedProgramSourceOwner::capture(
        &runtime,
        runtime.portable_program_source_map().unwrap(),
    )
    .unwrap();
    let program = Digest::sha256("profile selected body");
    let leaf = crate::FunctionBytecode {
        function: runmat_hir::FunctionId(1),
        display_name: "profile_selected_leaf".into(),
        source_id: Some(crate::BytecodeSourceRef::Runtime(issued)),
        binding_origin: Some(runmat_execution::FunctionBindingOrigin {
            program,
            function: ProgramFunctionId(1),
        }),
        instructions: vec![Instr::LoadConst(1.), Instr::StoreVar(0), Instr::Return],
        var_count: 1,
        output_slots: vec![0],
        ..crate::FunctionBytecode::default()
    };
    let failed = crate::FunctionBytecode {
        function: runmat_hir::FunctionId(2),
        display_name: "profile_error".into(),
        instructions: vec![
            Instr::LoadString("profiling fixture failure".into()),
            Instr::CallBuiltinMulti("error".into(), 1, 0),
            Instr::Return,
        ],
        ..crate::FunctionBytecode::default()
    };
    let parent = crate::FunctionBytecode {
        function: runmat_hir::FunctionId(3),
        display_name: "profile_parent".into(),
        instructions: vec![
            Instr::CallSemanticFunctionMulti(runmat_hir::FunctionId(1), 0, 1),
            Instr::StoreVar(0),
            Instr::Return,
        ],
        var_count: 1,
        output_slots: vec![0],
        ..crate::FunctionBytecode::default()
    };
    let owners =
        [&leaf, &failed, &parent].map(|body| std::sync::Arc::clone(&body.definition_owner));
    let mut registry = FunctionRegistry::new(HashMap::from([
        (runmat_hir::FunctionId(1), leaf),
        (runmat_hir::FunctionId(2), failed),
        (runmat_hir::FunctionId(3), parent),
    ]));
    registry
        .attach_selected_program_source_owner([runmat_hir::FunctionId(1)], program, &source)
        .unwrap();
    let baseline = futures::executor::block_on(invoke_semantic_function_value_in_context(
        2,
        &[],
        0,
        &registry,
        runtime.clone(),
    ))
    .unwrap_err();
    assert!(owners.iter().all(|owner| !owner.has_handles()));
    let prepared = runtime
        .prepare_profiler_collector(
            ProfilerCapacities {
                invocations: 8,
                history: 16,
                lines: 0,
            },
            ProfilerHistoryMode::Timestamp,
        )
        .unwrap();
    runtime.commit_profiler_collector(prepared).unwrap();
    let result = futures::executor::block_on(invoke_semantic_function_value_in_context(
        3,
        &[],
        1,
        &registry,
        runtime.clone(),
    ))
    .unwrap();
    assert_eq!(result.as_slice(), &[Value::Num(1.)]);
    let error = futures::executor::block_on(invoke_semantic_function_value_in_context(
        2,
        &[],
        0,
        &registry,
        runtime.clone(),
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), baseline.identifier());
    assert_eq!(error.message(), baseline.message());
    let status = runtime.profiler_collector_status().unwrap();
    assert_eq!(
        (
            status.invocations,
            status.completed,
            status.failed,
            status.active
        ),
        (3, 3, 1, 0)
    );
    assert_eq!(
        (status.semantic, status.source_backed, status.parented),
        (3, 1, 1)
    );
    assert_eq!(status.history, 6);
    assert_eq!(status.fault, None);
    assert!(
        owners.iter().all(|owner| owner.has_handles()),
        "records retain the exact definition leases until collector retirement"
    );
    runtime.clear_profiler_collector().unwrap();
    assert!(owners.iter().all(|owner| !owner.has_handles()));
}

#[test]
fn inactive_semantic_profiler_needs_no_clock_and_retains_no_definition_lease() {
    let runtime = runmat_runtime::context::RuntimeContext::new(Rc::new(
        runmat_runtime::execution::RuntimeExecutionService::new(),
    ))
    .with_service_ports(runmat_runtime::context::RuntimeServicePorts::default().without_timing());
    let body = crate::FunctionBytecode {
        function: runmat_hir::FunctionId(1),
        display_name: "unobserved".into(),
        instructions: vec![Instr::LoadConst(7.), Instr::StoreVar(0), Instr::Return],
        var_count: 1,
        output_slots: vec![0],
        ..crate::FunctionBytecode::default()
    };
    let owner = std::sync::Arc::clone(&body.definition_owner);
    let registry = FunctionRegistry::new(HashMap::from([(runmat_hir::FunctionId(1), body)]));
    let result = futures::executor::block_on(invoke_semantic_function_value_in_context(
        1,
        &[],
        1,
        &registry,
        runtime.clone(),
    ))
    .unwrap();
    assert_eq!(result.as_slice(), &[Value::Num(7.)]);
    assert!(runtime.profiler_collector_status().is_none());
    assert!(!owner.has_handles());
    assert!(
        runtime.service_ports().timing().is_err(),
        "the inactive observer cannot restore an absent clock"
    );
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn semantic_profiler_lines_use_compiler_statements_and_retained_definition_keys() {
    use runmat_runtime::context::{ProfilerCapacities, ProfilerHistoryMode, ProfilerLineKind};
    let text = "out=profile_lines(2);\nfunction y=profile_lines(x)\n tmp=x+1; tmp=tmp-1;\n if tmp > 3\n  tmp=x+0;\n elseif tmp == 2\n  tmp=x;\n end\n y=tmp;\nend\n";
    let ast = runmat_parser::parse(text).unwrap();
    let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty()).unwrap();
    let mir = runmat_mir::lowering::lower_assembly(&hir.assembly).unwrap();
    let compiled =
        crate::bytecode::compile(&hir.assembly, &mir, hir.assembly.entrypoints[0].id).unwrap();
    let mut body = compiled
        .bound_functions
        .values()
        .find(|body| body.display_name == "profile_lines")
        .unwrap()
        .clone();
    let test_pc = body
        .instructions
        .iter()
        .position(|instruction| matches!(instruction, Instr::JumpIfFalse(_)))
        .expect("compiled condition");
    let test_span = body.instr_spans[test_pc];
    assert_eq!(text.get(test_span.start..test_span.end), Some("tmp > 3"));
    let statement_ranges = body.statement_pc_ranges().unwrap();
    assert!(statement_ranges
        .iter()
        .all(|range| !(range.start..range.end).contains(&test_pc)));
    assert_eq!(
        statement_ranges
            .iter()
            .filter(|range| range.start < range.end)
            .filter(|range| {
                let span = body.instr_spans[range.start];
                text.get(span.start..span.end).is_some_and(|source| {
                    source.starts_with("tmp=x+1") || source.starts_with("tmp=tmp-1")
                })
            })
            .count(),
        2,
        "the adjacent source statements have distinct compiler entries"
    );
    assert!(body
        .instructions
        .iter()
        .enumerate()
        .any(|(pc, instruction)| {
            let span = body.instr_spans[pc];
            matches!(instruction, Instr::JumpIfFalse(_))
                && text.get(span.start..span.end) == Some("tmp == 2")
        }));
    let transfer_span = body.instr_spans[test_pc + 1];
    assert_eq!(transfer_span.start, transfer_span.end);
    let runtime = selected_runtime_for(text).with_acceleration_policy(
        runmat_runtime::context::RuntimeAccelerationPolicy {
            enabled: false,
            provider: runmat_runtime::context::RuntimeProviderPreference::InProcess,
            automatic_offload: false,
            allow_host_fallback: true,
            calibrate: false,
        },
    );
    let source = runmat_runtime::source_context::SelectedProgramSourceOwner::capture(
        &runtime,
        runtime.portable_program_source_map().unwrap(),
    )
    .unwrap();
    body.source_id = Some(crate::BytecodeSourceRef::Runtime(
        runtime.program_source_ref(ProgramSourceId(0)).unwrap(),
    ));
    let program = Digest::sha256("profile compiled lines");
    body.binding_origin = Some(runmat_execution::FunctionBindingOrigin {
        program,
        function: ProgramFunctionId(u32::try_from(body.function.0).unwrap()),
    });
    let function = body.function;
    let owner = std::sync::Arc::clone(&body.definition_owner);
    let mut registry = FunctionRegistry::new(HashMap::from([(function, body.clone())]));
    registry
        .attach_selected_program_source_owner([function], program, &source)
        .unwrap();
    let prepared = runtime
        .prepare_profiler_collector(
            ProfilerCapacities {
                invocations: 4,
                history: 0,
                lines: 32,
            },
            ProfilerHistoryMode::None,
        )
        .unwrap();
    runtime.commit_profiler_collector(prepared).unwrap();
    for x in [2., 0.] {
        let result = futures::executor::block_on(invoke_semantic_function_value_in_context(
            function.0,
            &[Value::Num(x)],
            1,
            &registry,
            runtime.clone(),
        ))
        .unwrap();
        assert_eq!(result.as_slice(), &[Value::Num(x)]);
    }
    body.definition_owner = std::sync::Arc::new(runmat_value::FunctionDefinitionOwner::default());
    let new_owner = std::sync::Arc::clone(&body.definition_owner);
    let mut replacement = FunctionRegistry::new(HashMap::from([(function, body)]));
    replacement
        .attach_selected_program_source_owner([function], program, &source)
        .unwrap();
    futures::executor::block_on(invoke_semantic_function_value_in_context(
        function.0,
        &[Value::Num(8.)],
        1,
        &replacement,
        runtime.clone(),
    ))
    .unwrap();
    let status = runtime.profiler_collector_status().unwrap();
    assert_eq!(
        (
            status.completed,
            status.line_sites,
            status.open_lines,
            status.abandoned_lines
        ),
        (3, 3, 0, 0)
    );
    let rows = (0..status.line_records)
        .map(|index| runtime.profiler_line_observation(index).unwrap())
        .collect::<Vec<_>>();
    for line in [3, 4, 9] {
        let old = rows
            .iter()
            .find(|row| {
                row.kind() == ProfilerLineKind::SourceLine(line) && row.matches_definition(&owner)
            })
            .unwrap();
        let new = rows
            .iter()
            .find(|row| {
                row.kind() == ProfilerLineKind::SourceLine(line)
                    && row.matches_definition(&new_owner)
            })
            .unwrap();
        assert_eq!(old.visits(), 2);
        assert_eq!(new.visits(), 1);
        let (started, completed, failed) = old.instructions().unwrap();
        assert!(
            started > old.visits(),
            "multiple opcodes do not become multiple line visits"
        );
        assert_eq!((completed, failed), (started, 0));
        assert!(old.completed_elapsed().is_some());
        if line == 3 {
            let old_evidence = old.statement_evidence().unwrap();
            let new_evidence = new.statement_evidence().unwrap();
            assert_eq!((old_evidence.entries, new_evidence.entries), (4, 2));
            assert_eq!(old_evidence.instructions_started, started);
            assert_eq!(old_evidence.instructions_completed, completed);
            assert_eq!(
                Some(old_evidence.completed_elapsed),
                old.completed_elapsed()
            );
        }
        assert!(
            old.same_source_as(new),
            "equal source does not collapse distinct definition identity"
        );
    }
    let old_elseif = rows
        .iter()
        .find(|row| row.kind() == ProfilerLineKind::SourceLine(6) && row.matches_definition(&owner))
        .expect("elseif condition mapped to its own line");
    assert_eq!(old_elseif.visits(), 2);
    assert!(
        old_elseif
            .statement_evidence()
            .unwrap()
            .instructions_started
            < old_elseif.instructions().unwrap().0,
        "source-mapped branch work is present but not all owned by MIR statements"
    );
    assert!(!rows.iter().any(|row| {
        row.kind() == ProfilerLineKind::SourceLine(6) && row.matches_definition(&new_owner)
    }));
    assert!(rows.iter().any(|row| matches!(row.kind(),
        ProfilerLineKind::UnavailableVmSpan { start, end }
        if start == test_pc + 1 && end == test_pc + 2
    )));
    runtime.pause_profiler_collector().unwrap();
    let snapshot = futures::executor::block_on(runtime.snapshot_stopped_profiler()).unwrap();
    assert_eq!(snapshot.functions().len(), 2);
    let mut total_gap_visits = 0;
    for (definition, calls) in [(&owner, 2), (&new_owner, 1)] {
        let (index, row) = snapshot
            .functions()
            .iter()
            .enumerate()
            .find(|(_, row)| row.matches_definition(definition))
            .expect("separate row for the exact issued definition");
        let coverage = row.observed_line_coverage();
        assert_eq!(row.calls, calls);
        assert_eq!(coverage.calls_with_line_sites, calls);
        assert_eq!(coverage.calls_without_line_sites, 0);
        let mut mapped = 0;
        let mut gaps = 0;
        for line in snapshot.lines_for_function(index) {
            assert!(line.matches_definition(definition));
            if let Some((started, completed, failed)) = line.instructions() {
                assert_eq!((completed, failed), (started, 0));
                mapped += started;
            } else {
                gaps += line.visits();
            }
        }
        assert!(mapped > 0);
        assert_eq!(coverage.mapped_instructions_started, mapped);
        assert_eq!(coverage.mapped_instructions_completed, mapped);
        assert_eq!(coverage.mapped_instructions_failed, 0);
        assert_eq!(coverage.mapped_instructions_control_stopped, 0);
        assert_eq!(coverage.mapped_instructions_unsettled, 0);
        assert_eq!(coverage.unavailable_vm_span_visits, gaps);
        total_gap_visits += gaps;
    }
    assert!(
        total_gap_visits > 0,
        "compiled unmapped transfers remain visible"
    );
    assert!(!snapshot.complete_call_coverage());
    assert!(!snapshot.matlab_line_counts_qualified());
    drop(snapshot);
    runtime.clear_profiler_collector().unwrap();
    assert!(
        owner.has_handles(),
        "read observations retain immutable identity independently"
    );
    drop(rows);
    assert!(!owner.has_handles());
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn compiled_workspace_profiler_retains_exact_script_source_and_parents_real_children() {
    use runmat_runtime::context::{ProfilerCapacities, ProfilerHistoryMode};
    let text = "answer=profile_script_child();\nfunction y=profile_script_child()\n y=3;\nend\n";
    let ast = runmat_parser::parse(text).unwrap();
    let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty()).unwrap();
    let mir = runmat_mir::lowering::lower_assembly(&hir.assembly).unwrap();
    let mut compiled =
        crate::bytecode::compile(&hir.assembly, &mir, hir.assembly.entrypoints[0].id).unwrap();
    let entry = hir.assembly.entrypoints[0].target;
    assert_eq!(compiled.active_function, Some(entry));
    assert!(matches!(
        hir.assembly
            .functions
            .iter()
            .find(|function| function.id == entry)
            .unwrap()
            .kind,
        runmat_hir::FunctionKind::SyntheticEntrypoint
    ));
    let runtime = selected_runtime_for(text).with_acceleration_policy(
        runmat_runtime::context::RuntimeAccelerationPolicy {
            enabled: false,
            provider: runmat_runtime::context::RuntimeProviderPreference::InProcess,
            automatic_offload: false,
            allow_host_fallback: true,
            calibrate: false,
        },
    );
    compiled.source_id = Some(crate::BytecodeSourceRef::Runtime(
        runtime.program_source_ref(ProgramSourceId(0)).unwrap(),
    ));
    let prepared = runtime
        .prepare_profiler_collector(
            ProfilerCapacities {
                invocations: 4,
                history: 8,
                lines: 64,
            },
            ProfilerHistoryMode::Timestamp,
        )
        .unwrap();
    runtime.commit_profiler_collector(prepared).unwrap();
    let result = futures::executor::block_on(interpret_workspace(
        &compiled,
        InterpreterVars::from_owned(Vec::new()),
        None,
        runtime.clone(),
        None,
        None,
    ));
    result.outcome.unwrap();
    drop(result.workspace);
    let status = runtime.profiler_collector_status().unwrap();
    assert_eq!(
        (status.invocations, status.completed, status.active),
        (2, 2, 0)
    );
    assert_eq!(
        (
            status.semantic,
            status.unidentified_scripts,
            status.parented
        ),
        (2, 0, 1)
    );
    assert_eq!(status.fault, None);
    runtime.pause_profiler_collector().unwrap();
    let snapshot = futures::executor::block_on(runtime.snapshot_stopped_profiler()).unwrap();
    assert_eq!(snapshot.functions().len(), 2);
    assert_eq!(snapshot.invocations().len(), 2);
    assert!(!snapshot.invocations()[0].unidentified_script);
    let script = snapshot.invocations()[0].script_definition().unwrap();
    assert_eq!(script.source_info().unwrap().name(), "selected.m");
    assert_eq!(script.source_info().unwrap().text(), text);
    assert!(
        script.source_info().unwrap().fullpath_name().is_none(),
        "no invented absolute file name"
    );
    let mut selected_owner =
        crate::interpreter::bytecode_owner::BytecodeOwner::direct(compiled.clone(), String::new());
    let first = selected_owner.profiler_script_definition(&runtime).unwrap();
    let lease = selected_owner.shared_lease().unwrap();
    let alias = lease.profiler_script_definition(&runtime).unwrap();
    assert!(first.same_definition(&alias));
    let mut replacement =
        crate::interpreter::bytecode_owner::BytecodeOwner::direct(compiled.clone(), String::new());
    assert!(
        !first.same_definition(&replacement.profiler_script_definition(&runtime).unwrap()),
        "a new frozen product has a new observation identity"
    );
    assert!(
        !first.is_issued_in(&selected_runtime_for(text)),
        "source text does not authenticate another session"
    );
    assert_eq!(snapshot.invocations()[0].function, Some(0));
    assert_eq!(snapshot.invocations()[1].parent, Some(0));
    assert_eq!(snapshot.invocations()[1].function, Some(1));
    assert!(snapshot.functions()[0]
        .script_definition()
        .unwrap()
        .same_definition(script));
    assert_eq!(snapshot.functions()[0].source_facts().unwrap().text(), text);
    assert!(snapshot.functions()[1].script_definition().is_none());
    let child_metadata = snapshot.functions()[1].definition_metadata().unwrap();
    assert_eq!(child_metadata.display_name(), "profile_script_child");
    assert_eq!(child_metadata.local_name(), Some("profile_script_child"));
    assert_eq!(child_metadata.qualified_binding_name(), None);
    assert!(
        child_metadata.name_owner().is_none(),
        "a script-local label has no fabricated primary-function container"
    );
    assert!(child_metadata.class_owner().is_none());
    assert_eq!(
        child_metadata.source_role(),
        runmat_types::FunctionSourceRole::Local
    );
    let source_line = snapshot
        .lines_for_function(0)
        .find(|line| {
            line.matches_script(script)
                && line.kind() == runmat_runtime::context::ProfilerLineKind::SourceLine(1)
        })
        .expect("compiled script statement retains exact selected line");
    assert!(snapshot
        .lines_for_function(0)
        .all(|line| line.matches_script(script)));
    assert!(snapshot
        .lines_for_function(1)
        .all(|line| !line.matches_script(script)));
    assert_eq!(
        snapshot.lines_for_function(0).count() + snapshot.lines_for_function(1).count(),
        snapshot.lines().len(),
        "each raw observation is linked to exactly one function row"
    );
    assert!(snapshot.lines_for_function(2).next().is_none());
    assert!(source_line.visits() > 0);
    let (started, completed, failed) = source_line.instructions().unwrap();
    assert_eq!(started, completed);
    assert_eq!(failed, 0);
    assert_eq!(source_line.source_facts().unwrap().text(), text);
    assert!(source_line.completed_elapsed().is_some());
    assert_eq!(source_line.statement_evidence().unwrap().entries, 1);
    assert!(snapshot
        .invocations()
        .iter()
        .all(|entry| entry.completed_elapsed.is_some()));
    assert_eq!(snapshot.history().len(), 4);
    assert_eq!(snapshot.history()[0].function, Some(0));
    assert_eq!(snapshot.history()[1].function, Some(1));
    assert_eq!(snapshot.history()[2].function, Some(1));
    assert_eq!(snapshot.history()[3].function, Some(0));
    assert_eq!(
        snapshot
            .history()
            .iter()
            .map(|event| event.exit)
            .collect::<Vec<_>>(),
        [false, false, true, true]
    );
    assert_eq!(snapshot.edges().len(), 1);
    assert_eq!(
        (snapshot.edges()[0].parent, snapshot.edges()[0].child),
        (0, 1)
    );
    assert_eq!(
        snapshot.edges()[0].elapsed,
        snapshot.invocations()[1].completed_elapsed.unwrap()
    );
    assert_eq!(
        snapshot.functions()[0].child_elapsed,
        snapshot.edges()[0].elapsed
    );
    assert!(!snapshot.complete_call_coverage());
    runtime.resume_profiler_collector().unwrap();
    let failing = "error('workspace profiling failure');";
    let ast = runmat_parser::parse(failing).unwrap();
    let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty()).unwrap();
    let mir = runmat_mir::lowering::lower_assembly(&hir.assembly).unwrap();
    let compiled =
        crate::bytecode::compile(&hir.assembly, &mir, hir.assembly.entrypoints[0].id).unwrap();
    let failure = futures::executor::block_on(interpret_workspace(
        &compiled,
        InterpreterVars::from_owned(Vec::new()),
        None,
        runtime.clone(),
        None,
        None,
    ));
    assert!(failure
        .outcome
        .unwrap_err()
        .message()
        .contains("workspace profiling failure"));
    drop(failure.workspace);
    let status = runtime.profiler_collector_status().unwrap();
    assert_eq!((status.completed, status.failed, status.active), (3, 1, 0));
    assert_eq!(
        status.fault, None,
        "a language exception is an observed exit"
    );
    assert_eq!(
        snapshot.status.completed, 2,
        "retained snapshot is immutable"
    );
    runtime.pause_profiler_collector().unwrap();
    let failed_snapshot = futures::executor::block_on(runtime.snapshot_stopped_profiler()).unwrap();
    let no_source = failed_snapshot
        .invocations()
        .last()
        .unwrap()
        .script_definition()
        .unwrap();
    assert_eq!(
        no_source.source_evidence(),
        runmat_runtime::context::ProfilerScriptSourceEvidence::Unavailable
    );
    assert!(no_source.source_info().is_none());
    let missing_lines = failed_snapshot
        .lines()
        .iter()
        .filter(|line| line.matches_script(no_source))
        .collect::<Vec<_>>();
    assert!(!missing_lines.is_empty());
    assert!(missing_lines.iter().all(|line| matches!(
        line.kind(),
        runmat_runtime::context::ProfilerLineKind::UnavailableVmSpan { .. }
    ) && line.completed_elapsed().is_none()
        && line.instructions().is_none()));
    runtime.clear_profiler_collector().unwrap();
    assert_eq!(snapshot.status.unidentified_scripts, 0);
    // Locally issued sources are valid execution inputs without a selected
    // portable binding. Profiling keeps that evidence gap instead of failing.
    let local_runtime = runmat_runtime::context::RuntimeContext::new(Rc::new(
        runmat_runtime::execution::RuntimeExecutionService::new(),
    ));
    let local_source = runmat_runtime::source_context::lease_source_context_in_context(
        &local_runtime,
        "local.m",
        None,
        text,
    )
    .unwrap();
    assert!(local_runtime.portable_program_source_map().is_none());
    let mut local_script = Bytecode::with_instructions(
        vec![Instr::LoadConst(3.), Instr::StoreVar(0), Instr::Return],
        1,
    );
    local_script.source_id = Some(crate::BytecodeSourceRef::Runtime(local_source.source_ref()));
    let prepared = local_runtime
        .prepare_profiler_collector(
            ProfilerCapacities {
                invocations: 2,
                history: 2,
                lines: 2,
            },
            ProfilerHistoryMode::Sequence,
        )
        .unwrap();
    local_runtime.commit_profiler_collector(prepared).unwrap();
    let result = futures::executor::block_on(interpret_workspace(
        &local_script,
        InterpreterVars::from_owned(Vec::new()),
        None,
        local_runtime.clone(),
        None,
        None,
    ));
    let InterpreterOutcome::Completed(completion) = result.outcome.unwrap();
    assert_eq!(
        completion.value().values.get(0).as_deref(),
        Some(&Value::Num(3.))
    );
    drop(result.workspace);
    assert_eq!(
        local_runtime.profiler_collector_status().unwrap().fault,
        None
    );
    local_runtime.pause_profiler_collector().unwrap();
    let observed = futures::executor::block_on(local_runtime.snapshot_stopped_profiler()).unwrap();
    let definition = observed.invocations()[0].script_definition().unwrap();
    assert_eq!(
        definition.source_evidence(),
        runmat_runtime::context::ProfilerScriptSourceEvidence::IssuedWithoutSelectedLease
    );
    assert!(definition.source_info().is_none());
    assert_eq!(observed.functions().len(), 1);
    assert_eq!(observed.invocations()[0].function, Some(0));
    assert!(observed.functions()[0].source_facts().is_none());
    assert!(
        !observed.lines().is_empty(),
        "unavailable source has an explicit coverage record"
    );
    assert!(observed.lines().iter().all(|line| matches!(
        line.kind(),
        runmat_runtime::context::ProfilerLineKind::UnavailableVmSpan { .. }
    ) && line.completed_elapsed().is_none()
        && line.instructions().is_none()));
    assert!(
        matches!(
            local_runtime.prepare_profiler_script_definition(script.source_ref()),
            Err(runmat_runtime::context::ProfilerCollectorError::InvalidSemanticSource)
        ),
        "foreign references still fail closed"
    );
    local_runtime.clear_profiler_collector().unwrap();
}
