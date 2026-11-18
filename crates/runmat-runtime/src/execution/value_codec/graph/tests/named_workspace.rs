use super::*;
use crate::context::{RuntimeContext, RuntimeWorkspaceService};
use crate::workspace::{
    BaseWorkspaceOwner, BaseWorkspaceService, CapturedWorkspaceReadView, WorkspaceDelta,
};

fn runtime() -> RuntimeContext {
    RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
}

fn capture(runtime: &RuntimeContext, owner: &BaseWorkspaceOwner) -> CapturedWorkspaceReadView {
    let service = Rc::new(BaseWorkspaceService::new(owner.clone()));
    let weak = Rc::downgrade(&service);
    let capture = service
        .clone()
        .capture_dynamic_workspace_target_with_context(runtime)
        .unwrap()
        .unwrap();
    let view = capture.into_read_view();
    drop(service);
    assert!(
        weak.upgrade().is_none(),
        "read view must release its completion service"
    );
    view
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn retained_named_view_encodes_frozen_values_and_aliases_without_caller_authority() {
    let runtime = runtime();
    let owner = BaseWorkspaceOwner::new();
    let closure = Value::Closure(Closure::from_data(runmat_value::ClosureData {
        function_name: "anonymous".into(),
        binding: Some(BoundFunctionBinding::portable(3, origin(3))),
        source_role: FunctionSourceRole::Anonymous,
        source_file: None,
        captures: vec![Value::Num(4.)].into(),
        lexical_environment: None,
    }));
    let mut seed = WorkspaceDelta::new();
    seed.assign("left", closure.clone()).unwrap();
    seed.assign("right", closure).unwrap();
    seed.assign("value", Value::Num(7.)).unwrap();
    seed.bind_global_target(
        "global_alias",
        crate::workspace::GlobalBindingTarget::Named(crate::workspace::WorkspaceName::unbounded(
            "target",
        )),
    );
    runtime
        .session_variable_authority()
        .store_global_with_context(&runtime, "target", Value::Num(9.))
        .unwrap();
    owner.apply(seed).unwrap();
    let view = capture(&runtime, &owner);
    let mut later = WorkspaceDelta::new();
    later.assign("value", Value::Num(100.)).unwrap();
    owner.apply(later).unwrap();
    runtime
        .session_variable_authority()
        .store_global_with_context(&runtime, "target", Value::Num(99.))
        .unwrap();
    assert_eq!(view.get("value"), Some(&Value::Num(7.)));
    assert_eq!(view.get("global_alias"), Some(&Value::Num(9.)));

    let issuer = GraphSourceIssuer::capture_session(&runtime);
    let (prepared, roots) =
        prepare_named_workspace_graph(&view, &runtime, &issuer, ValueLimits::default()).unwrap();
    let units = prepared
        .bound_authorities()
        .iter()
        .map(|(node, _, _)| (*node, GraphProgramUnitId(0)))
        .collect();
    let graph = prepared
        .finish(&issuer, &source_map(), &layouts(), &proofs(), &units)
        .unwrap();
    let GraphInvocationRoots::ScriptWorkspace { workspace } = roots else {
        panic!("named role")
    };
    assert_eq!(graph.roots, [workspace]);
    let fields = graph
        .named_workspace_fields(ValueLimits::default())
        .unwrap();
    assert_eq!(
        fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        ["global_alias", "left", "right", "value"]
    );
    assert_eq!(
        fields[1].value, fields[2].value,
        "one callable instance remains aliased"
    );
    let decoded = decode_payload_graph_in_context(
        &graph,
        &runtime,
        &source_map(),
        &layouts(),
        &proofs(),
        &bindings(),
        ValueLimits::default(),
    )
    .unwrap();
    let Value::Struct(values) = &decoded.values()[0] else {
        panic!("named snapshot")
    };
    assert_eq!(values.fields.get("value"), Some(&Value::Num(7.)));
    assert_eq!(values.fields.get("global_alias"), Some(&Value::Num(9.)));
    assert_eq!(
        values.fields.get("left").unwrap().callable_instance_key(),
        values.fields.get("right").unwrap().callable_instance_key()
    );
    // Names and Values are encoded; no global destination, context ID or
    // workspace completion token is present in the graph wire.
    let wire = serde_json::to_string(&graph).unwrap();
    assert!(!wire.contains("global_target"));
    assert!(!wire.contains("completion"));
    assert_eq!(owner.lookup("value").unwrap(), Some(Value::Num(100.)));
    // An explicit caller Struct uses the same identity traversal and one
    // canonical field projection for wire values and compiler slot names.
    let mut explicit = runmat_value::UnboundedStructValueBuilder::new();
    explicit
        .fields
        .insert("aliasZ".into(), view.get("left").unwrap().clone());
    explicit.fields.insert("snapshot".into(), Value::Num(7.));
    explicit
        .fields
        .insert("aliasA".into(), view.get("left").unwrap().clone());
    let explicit = Value::Struct(explicit.finish());
    let prepared =
        prepare_explicit_batch_script_inputs(&explicit, &runtime, &issuer, ValueLimits::default())
            .unwrap();
    assert_eq!(
        prepared.binding_names().collect::<Vec<_>>(),
        [("aliasA", 0), ("aliasZ", 1), ("snapshot", 2)]
    );
    let other = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    assert!(prepared.check_issuing_context(&other).is_err());
    let (prepared, roots) = prepared.into_parts(&runtime).unwrap();
    let units = prepared
        .bound_authorities()
        .iter()
        .map(|(node, _, _)| (*node, GraphProgramUnitId(0)))
        .collect();
    let explicit_graph = prepared
        .finish(&issuer, &source_map(), &layouts(), &proofs(), &units)
        .unwrap();
    assert!(matches!(
        roots,
        GraphInvocationRoots::ScriptWorkspace { .. }
    ));
    let fields = explicit_graph
        .named_workspace_fields(ValueLimits::default())
        .unwrap();
    assert_eq!(fields[0].name, "aliasA");
    assert_eq!(
        fields[0].value, fields[1].value,
        "explicit field aliases retain one callable identity"
    );
    assert_eq!(fields[2].name, "snapshot");
}

struct Finite(crate::context::host_effect::ManagedHostEffectLedger);
impl crate::context::RuntimeParallelService for Finite {
    fn supports(&self, _: crate::context::ParallelCapability) -> bool {
        false
    }
    fn placement_resources(&self) -> crate::context::RuntimeParallelResources {
        let state = self.0.snapshot();
        crate::context::RuntimeParallelResources {
            memory_available_bytes: Some(state.free_bytes()),
            epoch: state.epoch,
            ..Default::default()
        }
    }
    fn managed_host_effect_ledger(
        &self,
    ) -> Option<crate::context::host_effect::ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn named_view_refuses_foreign_finite_and_cancelled_producers_including_late_finish() {
    use crate::context::host_allocation::HostAllocationError;
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let original = runtime().with_cancellation_token(cancellation.token());
    let view = capture(&original, &BaseWorkspaceOwner::new());
    let issuer = GraphSourceIssuer::capture_session(&original);
    let foreign = runtime();
    let foreign_issuer = GraphSourceIssuer::capture_session(&foreign);
    assert!(
        prepare_named_workspace_graph(&view, &foreign, &issuer, ValueLimits::default()).is_err()
    );
    assert!(prepare_named_workspace_graph(
        &view,
        &original,
        &foreign_issuer,
        ValueLimits::default()
    )
    .is_err());
    let ledger = crate::context::host_effect::ManagedHostEffectLedger::new(1024 * 1024);
    let finite = original.clone().with_service_ports(
        crate::context::RuntimeServicePorts::default()
            .with_parallel(Rc::new(Finite(ledger.clone()))),
    );
    let before = ledger.snapshot().free_bytes();
    assert!(matches!(
        prepare_named_workspace_graph(&view, &finite, &issuer, ValueLimits::default()),
        Err(ValueCodecError::Allocation { .. })
    ));
    assert_eq!(ledger.snapshot().free_bytes(), before);
    let (prepared, _) =
        prepare_named_workspace_graph(&view, &original, &issuer, ValueLimits::default()).unwrap();
    cancellation.cancel(runmat_execution::CancellationReason::User);
    assert!(matches!(
        prepared.finish(
            &issuer,
            &source_map(),
            &layouts(),
            &proofs(),
            &HashMap::new()
        ),
        Err(ValueCodecError::Allocation {
            source: HostAllocationError::Cancelled,
            ..
        })
    ));
    assert!(matches!(
        prepare_named_workspace_graph(&view, &original, &issuer, ValueLimits::default()),
        Err(ValueCodecError::Allocation {
            source: HostAllocationError::Cancelled,
            ..
        })
    ));
}
