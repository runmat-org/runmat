use super::*;
use futures::channel::oneshot;
use futures::task::noop_waker_ref;
use runmat_value::{
    BoundFunctionBinding, FunctionDefinitionOwner, LocalExport, SelectedObjectClassFacts,
    SelectedReceiverClassDeclaration, SelectedReceiverDeclarationSeal,
    SelectedReceiverDeclarations, SelectedReceiverMethodDeclaration,
    SelectedReceiverPropertyDeclaration,
};
use std::cell::Cell;
use std::collections::HashMap;
use std::future::Future;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

const METHOD_ID: usize = 947_802;
const LOAD_METHOD_ID: usize = 947_803;

fn install_pending_saveobj(
    gate: oneshot::Receiver<()>,
    calls: Arc<AtomicUsize>,
) -> (
    crate::user_functions::FunctionResolverGuard,
    crate::user_functions::FunctionInvokerGuard,
) {
    let resolver =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "pending_mat_saveobj").then_some(METHOD_ID)
        })))
        .expect("call-port scope");
    let gate = Arc::new(Mutex::new(Some(gate)));
    let invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        move |function, arguments, outputs| {
            assert_eq!(function, METHOD_ID);
            assert_eq!(outputs, 1);
            assert_eq!(arguments.len(), 1);
            calls.fetch_add(1, Ordering::SeqCst);
            let receiver = arguments[0].clone();
            let gate = gate
                .lock()
                .expect("saveobj gate")
                .take()
                .expect("no replay");
            Box::pin(async move {
                gate.await.map_err(|_| {
                    crate::runtime_error::semantic_error(
                        "PendingSaveAbandoned",
                        "saveobj gate abandoned",
                    )
                })?;
                let Value::Object(object) = receiver else {
                    panic!("saveobj receiver must be the typed MAT object");
                };
                let mut object = object
                    .into_unbounded_builder()
                    .expect("fixture receiver is ordinary");
                let fresh = runmat_gc::gc_allocate_rooted(Value::String("from callback".into()))
                    .expect("allocate independent callback output child");
                object.insert(
                    "callbackChild".into(),
                    Value::HandleObject(runmat_value::HandleRef {
                        class_name: "PendingMatChild".into(),
                        target: fresh.handle(),
                        valid: true,
                    }),
                );
                let result = crate::user_functions::test_support::rooted_single_value_sequence(
                    Value::Struct(StructValue::from_fields_unbounded(
                        object.into_properties_unbounded(),
                    )),
                );
                fresh
                    .unroot()
                    .expect("transfer callback output publication roots");
                result
            })
        },
    )))
    .expect("call-port scope");
    (resolver, invoker)
}

fn register_pending_class() {
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: "PendingMatSave".into(),
        parent: None,
        properties: Default::default(),
        methods: [(
            "saveobj".into(),
            crate::class_registry::RuntimeMethod {
                display: None,
                name: "saveobj".into(),
                is_static: false,
                is_abstract: false,
                is_sealed: false,
                access: runmat_types::MemberAccess::Public,
                function_name: "pending_mat_saveobj".into(),
                implicit_class_argument: None,
                role: runmat_types::ClassMethodRole::Ordinary,
            },
        )]
        .into(),
    });
}

#[test]
fn typed_mat_object_preparation_retains_pending_callback_receiver_and_retires_on_drop() {
    runmat_gc::gc_test_context(|| {
        let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let _activation = runtime.enter();
        register_pending_class();

        for complete in [true, false] {
            let setup = runmat_gc::gc_allocate_rooted(Value::String("pending child".into()))
                .expect("allocate managed child");
            let target = setup.handle();
            let mut object = runmat_value::UnboundedObjectBuilder::new("PendingMatSave");
            object.insert(
                "child".into(),
                Value::HandleObject(runmat_value::HandleRef {
                    class_name: "PendingMatChild".into(),
                    target,
                    valid: true,
                }),
            );
            let (release, gate) = oneshot::channel();
            let calls = Arc::new(AtomicUsize::new(0));
            let (_resolver, _invoker) = install_pending_saveobj(gate, Arc::clone(&calls));
            let mut future = Box::pin(prepare_mat_object_element(
                Value::Object(object.finish()),
                Some(&runtime),
            ));
            for _ in 0..8 {
                let mut context = Context::from_waker(noop_waker_ref());
                assert!(matches!(future.as_mut().poll(&mut context), Poll::Pending));
                if calls.load(Ordering::SeqCst) == 1 {
                    break;
                }
            }
            assert_eq!(calls.load(Ordering::SeqCst), 1, "saveobj not reached");
            setup
                .unroot()
                .expect("transfer setup root to pending saveobj");
            runmat_gc::gc_collect_major().expect("collect while callback is pending");
            assert!(runmat_gc::gc_clone_value(&target).is_ok());
            if complete {
                release.send(()).expect("resume saveobj");
                let saved = futures::executor::block_on(future).expect("saveobj result");
                let Value::Struct(payload) = saved.value() else {
                    panic!("expected saveobj property envelope");
                };
                assert!(matches!(payload.fields.get("child"),
                    Some(Value::HandleObject(handle)) if handle.target == target));
                let Some(Value::HandleObject(fresh)) = payload.fields.get("callbackChild") else {
                    panic!("expected the new callback output child");
                };
                let fresh = fresh.target;
                assert_ne!(fresh, target);
                runmat_gc::gc_collect_major().unwrap();
                assert!(runmat_gc::gc_clone_value(&fresh).is_ok());
                drop(saved);
                runmat_gc::gc_collect_major().unwrap();
                assert!(runmat_gc::gc_clone_value(&fresh).is_err());
            } else {
                drop(future);
                assert!(
                    release.send(()).is_err(),
                    "dropped callback retained its gate"
                );
            }
            assert_eq!(calls.load(Ordering::SeqCst), 1, "saveobj replayed");
            runmat_gc::gc_collect_major().expect("collect after final owner retires");
            assert!(runmat_gc::gc_clone_value(&target).is_err());
        }
    });
}

fn selected_load_product(
    runtime: &crate::context::RuntimeContext,
    class_name: &str,
) -> Rc<SelectedObjectClassFacts> {
    let class = runmat_types::ClassIdentity::new(class_name).expect("class identity");
    let method = LOADOBJ_METHOD.owned();
    let owner = runmat_types::ClassMethodOwner {
        declaring_class: class.clone(),
        method: method.clone(),
        is_static: true,
        role: runmat_types::ClassMethodRole::Ordinary,
    };
    let declarations = Arc::new(
        SelectedReceiverDeclarations::new(
            class.clone(),
            false,
            vec![class.clone()],
            HashMap::from([(
                class.clone(),
                SelectedReceiverClassDeclaration {
                    inferior_classes: Vec::new(),
                    display: None,
                    is_sealed: false,
                    constructor: Default::default(),
                    direct_superclasses: Vec::new(),
                    properties: HashMap::from([(
                        runmat_types::MemberName::from("child"),
                        SelectedReceiverPropertyDeclaration {
                            transient_default: None,
                            display: None,
                            is_static: false,
                            is_constant: false,
                            is_dependent: false,
                            get_access: runmat_types::MemberAccess::Public,
                            set_access: runmat_types::MemberAccess::Public,
                            constant: None,
                        },
                    )]),
                    events: HashMap::new(),
                },
            )]),
            HashMap::from([(
                owner.clone(),
                Arc::new(SelectedReceiverMethodDeclaration {
                    display: None,
                    owner: owner.clone(),
                    is_abstract: false,
                    is_sealed: false,
                    access: runmat_types::MemberAccess::Public,
                    standard_substruct: false,
                    host_builtin: None,
                }),
            )]),
        )
        .expect("selected class declarations"),
    );
    let definition = Arc::new(FunctionDefinitionOwner::default());
    let (seal, key) = SelectedReceiverDeclarationSeal::issue();
    assert!(definition.admit_selected_receiver_seal(Arc::clone(&seal)));
    assert!(seal.fill(&key, Arc::clone(&declarations)));
    let binding = |function| {
        BoundFunctionBinding::local(
            function,
            runtime.session_lease(),
            FunctionDefinitionOwner::issue(&definition, function),
            Vec::new(),
            LocalExport::Ephemeral,
        )
    };
    Rc::new(
        SelectedObjectClassFacts::new(
            declarations,
            binding(LOAD_METHOD_ID + 1),
            HashMap::from([(owner, Some(binding(LOAD_METHOD_ID)))]),
        )
        .expect("selected class product"),
    )
}

fn typed_object_record(
    class_name: &str,
    handle: bool,
    payload: crate::builtins::io::mat::format::MatArray,
) -> crate::builtins::io::mat::format::MatArray {
    use crate::builtins::io::mat::format::{MatArray, MatClass, MatData};
    MatArray {
        class: MatClass::Object,
        dims: vec![1, 1],
        data: MatData::Object {
            class_name: class_name.to_owned(),
            field_names: vec![
                "__runmat_saved_kind".into(),
                "__runmat_saved_payload".into(),
            ],
            field_values: vec![
                MatArray {
                    class: MatClass::Logical,
                    dims: vec![1, 1],
                    data: MatData::Logical {
                        data: vec![u8::from(handle)],
                    },
                },
                payload,
            ],
        },
    }
}

fn pending_load_record(class_name: &str) -> crate::builtins::io::mat::format::MatArray {
    use crate::builtins::io::mat::format::{MatArray, MatClass, MatData};
    let child = typed_object_record(
        "PendingMatChild",
        true,
        MatArray {
            class: MatClass::Struct,
            dims: vec![1, 1],
            data: MatData::Struct {
                field_names: Vec::new(),
                field_values: Vec::new(),
            },
        },
    );
    typed_object_record(
        class_name,
        false,
        MatArray {
            class: MatClass::Struct,
            dims: vec![1, 1],
            data: MatData::Struct {
                field_names: vec!["child".into()],
                field_values: vec![child],
            },
        },
    )
}

fn pending_load_record_with_later_depth(
    class_name: &str,
) -> crate::builtins::io::mat::format::MatArray {
    use crate::builtins::io::mat::format::{MatArray, MatClass, MatData};
    let mut later = MatArray {
        class: MatClass::Double,
        dims: vec![1, 1],
        data: MatData::Numeric {
            real: runmat_value::NumericStorage::F64(vec![1.0]),
            imag: None,
        },
    };
    for _ in 0..=MAX_SERIALIZATION_DEPTH {
        later = MatArray {
            class: MatClass::Struct,
            dims: vec![1, 1],
            data: MatData::Struct {
                field_names: vec!["next".into()],
                field_values: vec![later],
            },
        };
    }
    MatArray {
        class: MatClass::Struct,
        dims: vec![1, 1],
        data: MatData::Struct {
            field_names: vec!["first".into(), "later".into()],
            field_values: vec![pending_load_record(class_name), later],
        },
    }
}

#[test]
fn typed_mat_load_keeps_decoded_child_rooted_during_pending_selected_loadobj() {
    runmat_gc::gc_test_context(|| {
        let runtime = crate::context::RuntimeContext::new(Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let _activation = runtime.enter();
        crate::class_registry::register_builtin_class(
            runmat_types::StaticClassIdentity::new("PendingMatChild"),
            crate::class_registry::RuntimeClass {
                display: None,
                events: Default::default(),
                name: "PendingMatChild".into(),
                parent: None,
                properties: Default::default(),
                methods: Default::default(),
            },
        );
        for (class_name, complete, later_depth) in [
            ("PendingMatLoad", true, false),
            ("PendingMatLoad", false, false),
            ("PendingMatLoad", true, true),
            ("datetime", true, false),
        ] {
            let selected = selected_load_product(&runtime, class_name);
            runtime.set_current_class_product_resolver(Some(Rc::new(move |runtime, class| {
                let selected = Rc::clone(&selected);
                crate::context::admit_current_class_product_with(
                    &runtime.clone(),
                    move || async move {
                        if class.display_name() == class_name {
                            return Ok(crate::context::CurrentClassProductResolution::Selected(
                                selected,
                            ));
                        }
                        crate::class_registry::issue_builtin_class_in_context(&runtime, &class)
                            .map(crate::context::CurrentClassProductResolution::RegisteredBuiltin)
                            .ok_or_else(|| {
                                crate::build_runtime_error("test class product is absent").build()
                            })
                    },
                )
            })));
            let (release, gate) = oneshot::channel();
            let calls = Rc::new(Cell::new(0));
            let observed = Rc::clone(&calls);
            let target = Rc::new(Cell::new(None));
            let observed_target = Rc::clone(&target);
            let gate = Rc::new(std::cell::RefCell::new(Some(gate)));
            let callback_gate = Rc::clone(&gate);
            let _invoker = crate::user_functions::install_local_bound_function_invoker(Rc::new(
                move |bound_runtime, binding, arguments, outputs, _| {
                    assert_eq!(binding.function, LOAD_METHOD_ID);
                    assert_eq!(outputs, 1);
                    let Value::Struct(payload) = &arguments.supplied()[0] else {
                        panic!("selected loadobj requires decoded property struct");
                    };
                    let Some(Value::HandleObject(handle)) = payload.fields.get("child") else {
                        panic!("typed child object must be a handle");
                    };
                    observed_target.set(Some(handle.target));
                    observed.set(observed.get() + 1);
                    let gate = callback_gate.borrow_mut().take().expect("one callback");
                    crate::execution::admit_executable_sequence_with(
                        &bound_runtime.clone(),
                        move || async move {
                            gate.await.map_err(|_| {
                                crate::runtime_error::semantic_error(
                                    "PendingLoadAbandoned",
                                    "loadobj gate abandoned",
                                )
                            })?;
                            let Value::Struct(payload) = arguments.supplied()[0].clone() else {
                                panic!("selected loadobj payload changed");
                            };
                            let mut object = runmat_value::UnboundedObjectBuilder::new(class_name);
                            for (name, value) in payload.clone().into_fields_unbounded() {
                                object.insert(name, value);
                            }
                            if class_name == "datetime" {
                                object.insert(
                                    runmat_types::standard::DATETIME_SERIAL_PROPERTY.into(),
                                    Value::Num(3.),
                                );
                            }
                            crate::user_functions::test_support::rooted_single_value_sequence(
                                Value::Object(object.finish()),
                            )
                        },
                    )
                },
            ))
            .expect("bound call port");
            let mut future = if later_depth {
                crate::builtins::io::mat::load::restore_typed_mat_entry_for_test(
                    pending_load_record_with_later_depth(class_name),
                    &runtime,
                )
            } else {
                crate::builtins::io::mat::load::restore_typed_mat_array_for_test(
                    pending_load_record(class_name),
                    &runtime,
                )
            };
            for _ in 0..8 {
                let mut context = Context::from_waker(noop_waker_ref());
                assert!(matches!(future.as_mut().poll(&mut context), Poll::Pending));
                if calls.get() == 1 {
                    break;
                }
            }
            assert_eq!(calls.get(), 1, "selected loadobj not reached");
            let target = target.get().expect("decoded child target");
            runmat_gc::gc_collect_major().expect("collect during typed loadobj");
            assert!(runmat_gc::gc_clone_value(&target).is_ok());
            if complete {
                release.send(()).expect("resume loadobj");
                if later_depth {
                    let error = futures::executor::block_on(future)
                        .expect_err("later structure depth must fail after callback");
                    assert_eq!(error.identifier(), SERIALIZATION_ERROR_RECURSION.identifier);
                } else {
                    let restored =
                        futures::executor::block_on(future).expect("typed object result");
                    assert!(matches!(restored.value(), Value::Object(object)
                        if matches!(object.property("child"), Some(Value::HandleObject(handle)) if handle.target == target)));
                    if class_name == "datetime" {
                        let saved = futures::executor::block_on(prepare_mat_object_element(
                            restored.value().clone(),
                            Some(&runtime),
                        ))
                        .expect("selected datetime uses its selected class save route");
                        assert!(matches!(saved.value(), Value::Struct(payload)
                            if matches!(payload.fields.get("child"), Some(Value::HandleObject(handle)) if handle.target == target)));
                        // The selected object has a convincing private serial,
                        // but the direct built-in fallback cannot consume it.
                        let mut built_in = runmat_value::UnboundedObjectBuilder::new("datetime");
                        built_in.insert(
                            runmat_types::standard::DATETIME_SERIAL_PROPERTY.into(),
                            Value::Num(3.),
                        );
                        let built_in = Value::Object(built_in.finish());
                        let selected = restored.value();
                        let low = Value::Num(f64::NEG_INFINITY);
                        let high = Value::Num(f64::INFINITY);
                        for (x, lower, upper) in [
                            (selected, &low, &high),
                            (&built_in, selected, &high),
                            (&built_in, &low, selected),
                        ] {
                            let error = futures::executor::block_on(
                                crate::builtins::math::elementwise::clip::evaluate(
                                    Some(&runtime),
                                    x,
                                    lower,
                                    upper,
                                ),
                            )
                            .unwrap_err();
                            assert!(error
                                .message()
                                .contains("built-in datetime or duration storage"));
                        }
                    }
                    drop(restored);
                }
            } else {
                drop(future);
                assert!(
                    release.send(()).is_err(),
                    "dropped loadobj retained its gate"
                );
            }
            assert_eq!(calls.get(), 1, "loadobj replayed");
            runmat_gc::gc_collect_major().expect("collect after typed result retires");
            assert!(runmat_gc::gc_clone_value(&target).is_err());
        }
    });
}

#[test]
fn builtin_datetime_rejects_nested_wire_values_before_resolving_the_child_class() {
    use crate::builtins::io::mat::format::{MatArray, MatClass, MatData};
    let runtime = crate::context::RuntimeContext::new(Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    runtime.set_current_class_product_resolver(Some(Rc::new(|runtime, class| {
        assert!(
            class.is(runmat_types::standard::DATETIME),
            "nested class must not resolve"
        );
        let builtin = crate::class_registry::issue_builtin_class_in_context(&runtime, &class)
            .expect("registered datetime class");
        crate::context::admit_current_class_product_with(&runtime, || async move {
            Ok(crate::context::CurrentClassProductResolution::RegisteredBuiltin(builtin))
        })
    })));
    let payload = MatArray {
        class: MatClass::Struct,
        dims: vec![1, 1],
        data: MatData::Struct {
            field_names: vec!["__serial".into(), "Format".into()],
            field_values: vec![
                MatArray {
                    class: MatClass::Double,
                    dims: vec![1, 1],
                    data: MatData::Numeric {
                        real: runmat_value::NumericStorage::F64(vec![1.0]),
                        imag: None,
                    },
                },
                pending_load_record("PendingMatLoad"),
            ],
        },
    };
    let malformed = typed_object_record("datetime", false, payload);
    let error = futures::executor::block_on(
        crate::builtins::io::mat::load::restore_typed_mat_array_for_test(malformed, &runtime),
    )
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:MAT:InvalidZonedDatetime"));
}
