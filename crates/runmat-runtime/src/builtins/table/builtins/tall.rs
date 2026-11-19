//! Session-owned in-memory tall sources and their explicit evaluation boundary.

use runmat_macros::runtime_builtin;
use runmat_types::{standard, StaticClassIdentity};
use runmat_value::{DeferredTallPlan, ObjectInstance, Value};

use crate::context::{
    host_allocation::{host_allocation_runtime_error, CapturedHostAllocation},
    RuntimeContext,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

#[runtime_builtin(
    name = "tall",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::tall"
)]
pub(crate) fn tall_builtin(runtime: Option<RuntimeContext>, source: Value) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::TALL_DESCRIPTOR,
        &runmat_builtins::TALL_TOO_MANY_OUTPUTS,
        "tall",
    )?;
    let (runtime, captured) = require_unbounded_session(runtime.as_ref(), "tall")?;
    let class = source_class(&source).ok_or_else(|| {
        error(
            "tall",
            "RunMat:tall:UnsupportedSource",
            "expected an in-memory host numeric or logical array, table, or timetable; datastore sources are not supported",
        )
    })?;
    if let Value::Object(object) = &source {
        super::super::object::validate_tabular_geometry(object)?;
    }
    // The builtin argument already owns the source roots. Validate the
    // retained edge before attaching it to a new immutable object generation.
    runmat_value::validate_no_transient_sequence(&source).map_err(|error| {
        crate::runtime_error::semantic_error_with_source(
            "RunMat:tall:InvalidSource",
            "tall: cannot retain a transient array source",
            error,
        )
    })?;
    captured
        .check(runtime)
        .map_err(|source| allocation_error(runtime, "tall", source))?;
    let plan = DeferredTallPlan::in_memory(runtime.session_lease(), source, class);
    let object = ObjectInstance::new(standard::TALL.display_name()).with_deferred_tall(plan);
    let rooted = crate::execution::RootedValue::in_captured_context(
        Value::Object(object),
        runtime,
        &captured,
    )?;
    Ok(rooted.into_value_and_lease().0)
}

fn source_class(source: &Value) -> Option<StaticClassIdentity> {
    match source {
        Value::Object(object) if super::is_tabular_object(object) => {
            // A table with device-backed data would require a placement
            // conversion. The in-memory plan retains host data only.
            if crate::dispatcher::value_contains_gpu(source) {
                return None;
            }
            if object.is_class(standard::TABLE) {
                return Some(standard::TABLE);
            }
            return Some(standard::TIMETABLE);
        }
        Value::Num(_)
        | Value::Int(_)
        | Value::Complex(_, _)
        | Value::Tensor(_)
        | Value::ComplexTensor(_)
        | Value::Bool(_)
        | Value::LogicalArray(_) => {}
        _ => return None,
    }
    let actual = crate::builtins::introspection::class_identity::class_name_view(source);
    [
        standard::DOUBLE,
        standard::SINGLE,
        standard::INT8,
        standard::UINT8,
        standard::INT16,
        standard::UINT16,
        standard::INT32,
        standard::UINT32,
        standard::INT64,
        standard::UINT64,
        standard::LOGICAL,
    ]
    .into_iter()
    .find(|class| class.display_name() == actual)
}

pub(crate) fn gather_tall(
    runtime: Option<&RuntimeContext>,
    value: &Value,
) -> Result<Option<Value>, RuntimeError> {
    let Value::Object(object) = value else {
        return Ok(None);
    };
    if !object.is_class(standard::TALL) {
        return Ok(None);
    }
    let (runtime, captured) = require_unbounded_session(runtime, "gather")?;
    let plan = object.deferred_tall().ok_or_else(|| {
        error(
            "gather",
            "RunMat:tall:MissingPlan",
            "the tall value has no deferred execution plan",
        )
    })?;
    let materialized = plan.evaluate_in(&runtime.session_lease()).ok_or_else(|| {
        error(
            "gather",
            "RunMat:tall:WrongSession",
            "the tall value belongs to a different or ended execution session",
        )
    })?;
    captured
        .check(runtime)
        .map_err(|source| allocation_error(runtime, "gather", source))?;
    Ok(Some(materialized))
}

fn require_unbounded_session<'a>(
    runtime: Option<&'a RuntimeContext>,
    caller: &'static str,
) -> Result<(&'a RuntimeContext, CapturedHostAllocation), RuntimeError> {
    let runtime = runtime.ok_or_else(|| {
        error(
            caller,
            "RunMat:tall:MissingSession",
            "a tall plan requires a selected execution session",
        )
    })?;
    let captured = CapturedHostAllocation::capture(runtime)
        .map_err(|source| allocation_error(runtime, caller, source))?;
    // Finite admission needs to certify the complete retained backing graph,
    // not just the plan header. Decline before tracing or retaining the source.
    if captured.control_owner().is_some() {
        return Err(error(
            caller,
            "RunMat:tall:ManagedUnsupported",
            "tall plans are unavailable in finite-managed execution",
        ));
    }
    Ok((runtime, captured))
}

fn allocation_error(
    runtime: &RuntimeContext,
    caller: &'static str,
    source: crate::context::host_allocation::HostAllocationError,
) -> RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        "RunMat:tall:HostAllocation",
        format!("{caller}: tall plan admission failed"),
        source,
    )
}

fn error(caller: &'static str, identifier: &'static str, message: &'static str) -> RuntimeError {
    build_runtime_error(format!("{caller}: {message}"))
        .with_builtin(caller)
        .with_identifier(identifier)
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{
        host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
        RuntimeParallelService, RuntimeServicePorts,
    };
    use crate::execution::{value_codec, RuntimeExecutionService};
    use runmat_gc_api::{GcHandle, Trace, Tracer};
    use std::rc::Rc;

    #[derive(Default)]
    struct Marks(Vec<GcHandle>);

    impl Tracer for Marks {
        fn mark(&mut self, handle: GcHandle) {
            self.0.push(handle);
        }
    }

    struct Finite(ManagedHostEffectLedger);

    impl RuntimeParallelService for Finite {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }

        fn placement_resources(&self) -> RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..Default::default()
            }
        }

        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn tall_plan_keeps_shape_session_and_deferred_predicate_authority() {
        let owner = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        let other = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        let source = Value::Tensor(runmat_value::Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap());
        let tall = tall_builtin(Some(owner.clone()), source.clone()).unwrap();
        let Value::Object(object) = &tall else {
            panic!("expected the tall plan object")
        };
        let plan = object.deferred_tall().expect("native plan");
        assert_eq!(plan.underlying_class(), standard::DOUBLE);
        let predicate = plan.is_tabular_plan();
        assert_eq!(predicate.underlying_class(), standard::LOGICAL);
        assert_eq!(
            predicate.evaluate_in(&owner.session_lease()),
            Some(Value::Bool(false))
        );
        assert_eq!(predicate.evaluate_in(&other.session_lease()), None);
        let empty_table =
            crate::builtins::table::table_from_columns(Vec::new(), Vec::new()).unwrap();
        let table = tall_builtin(Some(owner.clone()), empty_table).unwrap();
        let Value::Object(table) = table else {
            panic!("expected a tall table plan")
        };
        let table_plan = table.deferred_tall().expect("tall table plan");
        assert_eq!(table_plan.underlying_class(), standard::TABLE);
        let table_predicate = table_plan.is_tabular_plan();
        assert_eq!(
            table_predicate.evaluate_in(&owner.session_lease()),
            Some(Value::Bool(true))
        );
        assert_eq!(
            table_predicate
                .is_tabular_plan()
                .evaluate_in(&owner.session_lease()),
            Some(Value::Bool(false))
        );
        let handle = runmat_gc::gc_allocate(Value::Num(7.0)).unwrap();
        let handles = Value::Cell(
            runmat_value::CellArray::new(
                vec![Value::HandleObject(runmat_value::HandleRef {
                    class_name: standard::TABLE.owned().into(),
                    target: handle,
                    valid: true,
                })],
                1,
                1,
            )
            .unwrap(),
        );
        let table_with_handle =
            crate::builtins::table::table_from_columns(vec!["Child".into()], vec![handles])
                .unwrap();
        let tall_with_handle = tall_builtin(Some(owner.clone()), table_with_handle).unwrap();
        let mut marks = Marks::default();
        runmat_value::ValueTraceWorkspace::unbounded()
            .try_trace(&tall_with_handle, &mut marks)
            .unwrap();
        assert!(marks.0.contains(&handle));
        let Value::Object(tall_with_handle) = tall_with_handle else {
            panic!("expected tall table")
        };
        let mut marks = Marks::default();
        tall_with_handle.trace(&mut marks);
        assert!(marks.0.contains(&handle));
        let alias = tall.clone();
        let materialized = gather_tall(Some(&owner), &alias).unwrap().unwrap();
        assert_eq!(materialized, source);
        let (Value::Tensor(before), Value::Tensor(after)) = (&source, &materialized) else {
            panic!("expected dense tensors")
        };
        assert_eq!(
            before.as_f64_slice().unwrap().as_ptr(),
            after.as_f64_slice().unwrap().as_ptr()
        );
        assert_eq!(
            gather_tall(Some(&other), &alias).unwrap_err().identifier(),
            Some("RunMat:tall:WrongSession")
        );
        assert!(matches!(
            value_codec::encode_inline_value(&alias),
            Err(value_codec::ValueCodecError::Unsupported { .. })
        ));
        let file_datastore = Value::Object(ObjectInstance::new("fileDatastore"));
        assert_eq!(
            tall_builtin(Some(owner.clone()), file_datastore)
                .unwrap_err()
                .identifier(),
            Some("RunMat:tall:UnsupportedSource")
        );
        let ledger = ManagedHostEffectLedger::new(1024 * 1024);
        let before = ledger.snapshot().free_bytes();
        let managed = owner.clone().with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
        assert_eq!(
            tall_builtin(Some(managed.clone()), Value::Num(1.0))
                .unwrap_err()
                .identifier(),
            Some("RunMat:tall:ManagedUnsupported")
        );
        assert_eq!(
            gather_tall(Some(&managed), &alias)
                .unwrap_err()
                .identifier(),
            Some("RunMat:tall:ManagedUnsupported")
        );
        assert_eq!(ledger.snapshot().free_bytes(), before);
        drop(managed);
        let ended = owner.session_lease();
        drop(owner);
        assert_eq!(plan.evaluate_in(&ended), None);
    }
}
