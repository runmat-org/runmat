use super::*;
use std::{collections::HashMap, rc::Rc};

use runmat_execution::{Digest, ExecutableSourceMapV2, ExecutableSourceRecordV2};
use runmat_types::{ProgramFunctionId, ProgramSourceId};

fn selected_runtime() -> runmat_runtime::context::RuntimeContext {
    let runtime = runmat_runtime::context::RuntimeContext::new(Rc::new(
        runmat_runtime::execution::RuntimeExecutionService::new(),
    ));
    let text = "value = 1;";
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
