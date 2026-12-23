use super::*;
use crate::context::{
    host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
    RuntimeParallelService, RuntimeServicePorts,
};
use crate::execution::{value_codec, RuntimeExecutionService};
use futures::executor::block_on;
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

fn assert_deferred_boundaries(owner: &RuntimeContext, tall: &Value) {
    use crate::builtins::introspection::object_serialization::prepare_mat_object_element;
    use crate::class_registry::{self, RuntimeClass, RuntimeMethod};
    use crate::object::protocol::{self, ObjectAccessContext, ObjectProtocol};
    use futures::executor::block_on;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    let _active = owner.enter();
    let portable = block_on(crate::gather_if_needed_async(tall)).unwrap();
    assert_eq!(&portable, tall, "provider inputs retain the deferred plan");

    for class in ["tall", "TallMatParentFixture"] {
        class_registry::register_class(RuntimeClass {
            display: None,
            events: Default::default(),
            name: class.into(),
            parent: None,
            properties: Default::default(),
            methods: ["saveobj", "subsref"]
                .into_iter()
                .map(|name| {
                    (
                        name.into(),
                        RuntimeMethod {
                            display: None,
                            name: name.into(),
                            is_static: false,
                            is_abstract: false,
                            is_sealed: false,
                            access: runmat_types::MemberAccess::Public,
                            function_name: "tall_test_ambient_hook".into(),
                            implicit_class_argument: None,
                            role: runmat_types::ClassMethodRole::Ordinary,
                        },
                    )
                })
                .collect(),
        });
    }
    let resolved = Arc::new(AtomicUsize::new(0));
    let probe = Arc::clone(&resolved);
    let _resolver =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(move |_| {
            probe.fetch_add(1, Ordering::SeqCst);
            None
        })))
        .unwrap();
    assert!(class_registry::lookup_method(&standard::TALL.owned(), &"saveobj".into()).is_some());
    assert!(protocol::selected_receiver_has_authority(tall).unwrap());
    assert!(protocol::resolve_declared_object_method(
        tall,
        &"saveobj".into(),
        &ObjectAccessContext::default()
    )
    .unwrap()
    .is_none());
    assert_eq!(
        protocol::resolve_object_protocol(
            tall,
            ObjectProtocol::Subsref,
            &ObjectAccessContext::default()
        )
        .unwrap_err()
        .identifier(),
        Some("RunMat:tall:UnsupportedOperation")
    );
    let stub = Value::Object(ObjectInstance::new(standard::TALL.display_name()));
    assert_eq!(
        block_on(gather_tall(Some(owner), &stub))
            .unwrap_err()
            .identifier(),
        Some("RunMat:tall:MissingPlan")
    );

    let mut nested = runmat_value::UnboundedStructValueBuilder::new();
    nested.insert("Plan", tall.clone());
    let nested = Value::Cell(
        runmat_value::CellArray::new(vec![Value::Struct(nested.finish())], 1, 1).unwrap(),
    );
    let table =
        crate::builtins::table::table_from_columns(vec!["Data".into()], vec![nested]).unwrap();
    let mut parent = runmat_value::UnboundedObjectBuilder::new("TallMatParentFixture");
    parent.insert("Table".into(), table);
    let parent = Value::Object(parent.finish());
    for value in [tall.clone(), parent.clone()] {
        let error = block_on(prepare_mat_object_element(value, Some(owner))).unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:tall:PersistenceUnsupported")
        );
    }

    let entries = [
        (
            "earlier".into(),
            Value::Object(ObjectInstance::new("TallMatParentFixture")),
        ),
        ("later".into(), parent),
    ];
    let error = block_on(crate::builtins::io::mat::save::encode_workspace_to_mat_bytes(&entries))
        .unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:tall:PersistenceUnsupported")
    );
    assert_eq!(resolved.load(Ordering::SeqCst), 0);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn count_on_tall_text_defers_to_the_ordinary_count_owner() {
    let owner = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let call = |name: &str, args: &[Value]| {
        block_on(crate::call_builtin_async_in_context(&owner, name, args))
            .map(|value| value.value().clone())
    };
    let text = Value::StringArray(
        runmat_value::StringArray::new(vec!["aAa".into(), "b".into(), "aa".into()], vec![3, 1])
            .unwrap(),
    );
    let tall = tall_builtin(Some(owner.clone()), text).unwrap();
    let counted = call("count", &[tall.clone(), Value::from("a")]).unwrap();
    let Value::Object(object) = &counted else {
        panic!("expected a tall result")
    };
    assert_eq!(
        object.deferred_tall().unwrap().underlying_class(),
        Some(standard::DOUBLE)
    );
    let Value::Tensor(gathered) = call("gather", &[counted]).unwrap() else {
        panic!("expected counts")
    };
    assert_eq!(gathered.shape(), &[3, 1]);
    assert_eq!(gathered.as_f64_slice().unwrap(), &[2.0, 0.0, 2.0]);
    let ignored = call(
        "count",
        &[
            tall.clone(),
            Value::from("a"),
            Value::from("IgnoreCase"),
            Value::Bool(true),
        ],
    )
    .unwrap();
    let Value::Tensor(gathered) = call("gather", &[ignored]).unwrap() else {
        panic!("expected counts")
    };
    assert_eq!(gathered.as_f64_slice().unwrap(), &[3.0, 0.0, 2.0]);
    let numbers = tall_builtin(
        Some(owner.clone()),
        Value::Tensor(runmat_value::Tensor::new(vec![1.0], vec![1, 1]).unwrap()),
    )
    .unwrap();
    assert_eq!(
        call("count", &[numbers, Value::from("a")])
            .unwrap_err()
            .identifier(),
        Some("RunMat:tall:UnsupportedSource")
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn istabular_returns_a_tall_logical_that_gathers_from_the_class() {
    let owner = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let other = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let call = |runtime: &RuntimeContext, name: &str, args: &[Value]| {
        block_on(crate::call_builtin_async_in_context(runtime, name, args))
            .map(|value| value.value().clone())
    };
    let column = Value::Tensor(runmat_value::Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap());
    let table =
        crate::builtins::table::table_from_columns(vec!["x".to_owned()], vec![column.clone()])
            .unwrap();
    for (source, expected) in [(table, true), (column, false)] {
        let tall = tall_builtin(Some(owner.clone()), source).unwrap();
        let predicate = call(&owner, "istabular", std::slice::from_ref(&tall)).unwrap();
        let Value::Object(object) = &predicate else {
            panic!("expected a tall logical")
        };
        assert!(object.is_class(standard::TALL));
        assert_eq!(
            object.deferred_tall().unwrap().underlying_class(),
            Some(standard::LOGICAL)
        );
        assert_eq!(
            call(&owner, "gather", &[predicate]).unwrap(),
            Value::Bool(expected)
        );
        assert_eq!(
            call(&other, "istabular", &[tall]).unwrap_err().identifier(),
            Some("RunMat:tall:WrongSession")
        );
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn tall_plan_keeps_shape_session_and_deferred_predicate_authority() {
    // The fixture handle lives in the process GC heap; a concurrent GC
    // reset would invalidate it, so hold the GC test lock.
    let _gc = runmat_gc::gc_test_lock();
    let owner = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let other = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let source = Value::Tensor(runmat_value::Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap());
    let tall = tall_builtin(Some(owner.clone()), source.clone()).unwrap();
    let Value::Object(object) = &tall else {
        panic!("expected the tall plan object")
    };
    let plan = object.deferred_tall().expect("native plan");
    assert_eq!(plan.underlying_class(), Some(standard::DOUBLE));
    let predicate = plan.is_tabular_plan().unwrap();
    assert_eq!(predicate.underlying_class(), Some(standard::LOGICAL));
    assert!(matches!(
        predicate.evaluation_in(&owner.session_lease()),
        Some(DeferredTallEvaluation::Logical(false))
    ));
    assert!(predicate.evaluation_in(&other.session_lease()).is_none());
    assert_eq!(
        unary_tall(Some(&other), object, DeferredTallUnary::Minus)
            .unwrap_err()
            .identifier(),
        Some("RunMat:tall:WrongSession")
    );
    let empty_table = crate::builtins::table::table_from_columns(Vec::new(), Vec::new()).unwrap();
    let table = tall_builtin(Some(owner.clone()), empty_table).unwrap();
    let Value::Object(table) = table else {
        panic!("expected a tall table plan")
    };
    let table_plan = table.deferred_tall().expect("tall table plan");
    assert_eq!(table_plan.underlying_class(), Some(standard::TABLE));
    let table_predicate = table_plan.is_tabular_plan().unwrap();
    assert!(matches!(
        table_predicate.evaluation_in(&owner.session_lease()),
        Some(DeferredTallEvaluation::Logical(true))
    ));
    assert!(matches!(
        table_predicate
            .is_tabular_plan()
            .unwrap()
            .evaluation_in(&owner.session_lease()),
        Some(DeferredTallEvaluation::Logical(false))
    ));
    let fixture_root = runmat_gc::gc_allocate_rooted(Value::Num(7.0)).unwrap();
    let handle = fixture_root.handle();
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
        crate::builtins::table::table_from_columns(vec!["Child".into()], vec![handles]).unwrap();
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
    let materialized = block_on(gather_tall(Some(&owner), &alias))
        .unwrap()
        .unwrap();
    assert_eq!(materialized.value(), &source);
    let (Value::Tensor(before), Value::Tensor(after)) = (&source, materialized.value()) else {
        panic!("expected dense tensors")
    };
    assert_eq!(
        before.as_f64_slice().unwrap().as_ptr(),
        after.as_f64_slice().unwrap().as_ptr()
    );
    assert_eq!(
        block_on(gather_tall(Some(&other), &alias))
            .unwrap_err()
            .identifier(),
        Some("RunMat:tall:WrongSession")
    );
    assert!(matches!(
        value_codec::encode_inline_value(&alias),
        Err(value_codec::ValueCodecError::Unsupported { .. })
    ));
    assert_deferred_boundaries(&owner, &alias);
    let file_datastore = Value::Object(ObjectInstance::new("fileDatastore"));
    assert_eq!(
        tall_builtin(Some(owner.clone()), file_datastore)
            .unwrap_err()
            .identifier(),
        Some("RunMat:tall:FileDatastoreInput")
    );
    let exact_source = Value::Tensor(
        runmat_value::Tensor::new_integer(
            runmat_value::IntegerStorage::U64(vec![(1u64 << 53) + 1, u64::MAX, 7, 0]),
            vec![2, 2],
        )
        .unwrap(),
    );
    let numeric_datastore = futures::executor::block_on(crate::call_builtin_async_in_context(
        &owner,
        "arrayDatastore",
        &[
            exact_source.clone(),
            Value::from("OutputType"),
            Value::from("same"),
            Value::from("ReadSize"),
            Value::Num(1.0),
        ],
    ))
    .unwrap();
    let tall_numeric_datastore = numeric_datastore
        .with_owned(|value| tall_builtin(Some(owner.clone()), value))
        .unwrap();
    assert_eq!(
        block_on(gather_tall(Some(&owner), &tall_numeric_datastore))
            .unwrap()
            .as_ref()
            .map(RootedValue::value),
        Some(&exact_source)
    );
    let select = |value, count| {
        futures::executor::block_on(super::super::selectors::tail_builtin(
            Some(owner.clone()),
            value,
            crate::call::BuiltinArguments::from_borrowed(&[Value::Num(count)], Some(&owner))
                .unwrap(),
        ))
        .unwrap()
    };
    let suffix = select(select(tall_numeric_datastore.clone(), 1.0), 2.0);
    let Value::Object(suffix_object) = &suffix else {
        panic!("assigned tail must preserve a deferred tall plan")
    };
    let suffix_plan = suffix_object.deferred_tall().expect("owned tall suffix");
    assert_eq!(suffix_plan.underlying_class(), Some(standard::UINT64));
    let Some(DeferredTallEvaluation::RowSuffix { source, count }) =
        suffix_plan.evaluation_in(&owner.session_lease())
    else {
        panic!("suffix plan must retain its unevaluated input")
    };
    assert_eq!(count, 1);
    assert_eq!(source, &exact_source);
    let expected = Value::Tensor(
        runmat_value::Tensor::new_integer(
            runmat_value::IntegerStorage::U64(vec![u64::MAX, 0]),
            vec![1, 2],
        )
        .unwrap(),
    );
    assert_eq!(
        block_on(gather_tall(Some(&owner), &suffix))
            .unwrap()
            .as_ref()
            .map(RootedValue::value),
        Some(&expected)
    );
    assert_eq!(
        block_on(gather_tall(Some(&other), &suffix))
            .unwrap_err()
            .identifier(),
        Some("RunMat:tall:WrongSession")
    );
    let Value::Object(tall_numeric_datastore) = tall_numeric_datastore else {
        panic!("expected a tall plan for the numeric datastore")
    };
    let numeric_plan = tall_numeric_datastore.deferred_tall().unwrap();
    assert_eq!(numeric_plan.underlying_class(), Some(standard::UINT64));
    assert!(matches!(
        numeric_plan
            .is_tabular_plan()
            .unwrap()
            .evaluation_in(&owner.session_lease()),
        Some(DeferredTallEvaluation::Logical(false))
    ));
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
        block_on(gather_tall(Some(&managed), &alias))
            .unwrap_err()
            .identifier(),
        Some("RunMat:tall:ManagedUnsupported")
    );
    assert_eq!(ledger.snapshot().free_bytes(), before);
    drop(managed);
    let ended = owner.session_lease();
    drop(owner);
    assert!(plan.evaluation_in(&ended).is_none());
    assert!(suffix_plan.evaluation_in(&ended).is_none());
}
