use std::collections::HashMap;
use std::rc::Rc;
use std::task::Poll;

use runmat_types::{ClassIdentity, ClassMethodRole, MemberAccess, MemberName, MethodName};
use runmat_value::{SelectedReceiverConstructorDisplay, Value};

use super::super::{
    prepare_selected_class_projection, CheckedClassRegistration, RuntimeClass, RuntimeMethod,
    RuntimeProperty,
};

fn product(seed: f64) -> Rc<super::SelectedClassProjection> {
    let base = ClassIdentity::new("RetainedBase").expect("class identity");
    let derived = ClassIdentity::new("RetainedDerived").expect("class identity");
    let property = RuntimeProperty {
        display: None,
        name: MemberName::from("seed"),
        is_static: false,
        is_constant: false,
        is_dependent: false,
        get_access: MemberAccess::Public,
        set_access: MemberAccess::Public,
        default_value: Some(Value::Num(seed)),
    };
    let class = |name, parent, properties| CheckedClassRegistration {
        class: RuntimeClass {
            display: None,
            name,
            parent,
            properties,
            methods: HashMap::new(),
            events: HashMap::new(),
        },
        method_bindings: HashMap::new(),
        is_sealed: false,
        is_abstract: false,
        enumerations: Vec::new(),
    };
    prepare_selected_class_projection(vec![
        class(
            base.clone(),
            None,
            HashMap::from([(property.name.clone(), property)]),
        ),
        class(derived, Some(base), HashMap::new()),
    ])
    .expect("closed selected product")
}

async fn pause_once() {
    let mut first = true;
    futures::future::poll_fn(move |cx| {
        if std::mem::take(&mut first) {
            cx.waker().wake_by_ref();
            Poll::Pending
        } else {
            Poll::Ready(())
        }
    })
    .await
}

#[test]
fn suspended_sibling_constructors_keep_distinct_selected_defaults() {
    let runtime = crate::context::RuntimeContext::new(Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    let old = runtime
        .clone()
        .with_selected_class_projection(product(11.0));
    let new = runtime
        .clone()
        .with_selected_class_projection(product(31.0));
    let identity = ClassIdentity::new("RetainedDerived").expect("class identity");
    let make = |context: crate::context::RuntimeContext| {
        let identity = identity.clone();
        context.scope(async move {
            pause_once().await;
            let value = crate::create_class_object_by_identity(identity)
                .await
                .expect("selected object");
            let Value::Object(object) = value else {
                panic!("selected value class must be an object");
            };
            object.property("seed").cloned()
        })
    };
    let (old_seed, new_seed) =
        futures::executor::block_on(async { futures::future::join(make(old), make(new)).await });
    assert_eq!(old_seed, Some(Value::Num(11.0)));
    assert_eq!(new_seed, Some(Value::Num(31.0)));
    assert!(super::super::get_class(&identity).is_none());
}

#[test]
fn selected_receiver_retains_canonical_dynamicprops_ancestry() {
    let base = ClassIdentity::new("SelectedDynamicBase").expect("class identity");
    let derived = ClassIdentity::new("SelectedDynamicDerived").expect("class identity");
    let registration = |name, parent| CheckedClassRegistration {
        class: RuntimeClass {
            display: None,
            name,
            parent,
            properties: HashMap::new(),
            methods: HashMap::new(),
            events: HashMap::new(),
        },
        method_bindings: HashMap::new(),
        is_sealed: false,
        is_abstract: false,
        enumerations: Vec::new(),
    };
    let constructor = |name: &str, is_static| {
        let name = MethodName::from(name);
        (
            name.clone(),
            RuntimeMethod {
                display: Some(runmat_types::DisplayAttributeFacts {
                    is_hidden: Some(false),
                    is_abstract: Some(false),
                }),
                function_name: name.display_name().to_owned(),
                name,
                role: ClassMethodRole::Constructor,
                is_static,
                is_abstract: false,
                is_sealed: false,
                access: MemberAccess::Public,
                implicit_class_argument: None,
            },
        )
    };
    let mut base_registration = registration(
        base.clone(),
        Some(runmat_types::standard::DYNAMIC_PROPERTIES.owned()),
    );
    base_registration
        .class
        .methods
        .extend([constructor(base.display_name(), true)]);
    let mut derived_registration = registration(derived.clone(), Some(base.clone()));
    derived_registration.class.methods.extend([
        constructor(derived.display_name(), false),
        constructor("LegacyConstructorAlias", false),
    ]);
    let product = prepare_selected_class_projection(vec![base_registration, derived_registration])
        .expect("checked selected ancestry");
    let facts = product
        .receiver_declarations(&derived)
        .expect("complete selected receiver declarations");
    assert_eq!(
        facts.class_declarations()[&base].constructor,
        SelectedReceiverConstructorDisplay::Absent,
        "the host static factory is not a language constructor"
    );
    assert_eq!(
        facts.class_declarations()[&derived].constructor,
        SelectedReceiverConstructorDisplay::Ambiguous,
        "legacy candidates cannot invalidate an otherwise valid receiver"
    );
    for name in [
        base.display_name(),
        derived.display_name(),
        "LegacyConstructorAlias",
    ] {
        assert!(!facts.methods().contains_key(name));
    }
    assert_eq!(
        facts.ancestry(),
        &[
            derived,
            base,
            runmat_types::standard::DYNAMIC_PROPERTIES.owned(),
        ]
    );
    assert!(facts.is_handle_class());
    assert_eq!(
        facts
            .class_declarations()
            .get(&runmat_types::standard::DYNAMIC_PROPERTIES.owned())
            .map(|class| class.direct_superclasses.as_slice()),
        Some([runmat_types::standard::HANDLE.owned()].as_slice())
    );
}

#[test]
fn selected_stored_property_wait_latches_a_transient_commit() {
    use crate::call::BuiltinArguments;
    use runmat_value::{
        BoundFunctionBinding, CellArray, FunctionDefinitionOwner, HandleRef, IntValue, LocalExport,
        ObjectInstance, SelectedObjectClassFacts, SelectedReceiverDeclarationSeal, StructArray,
        StructValue,
    };
    use std::future::Future;
    use std::sync::Arc;
    use std::task::Context;

    runmat_gc::gc_test_context(|| {
        let runtime = crate::user_functions::test_support::exact_fixture_runtime();
        let class = ClassIdentity::new("StoredWaitFixture").unwrap();
        let property = |name: &str, get_access, is_dependent| RuntimeProperty {
            display: None,
            name: MemberName::from(name),
            is_static: false,
            is_constant: false,
            is_dependent,
            get_access,
            set_access: MemberAccess::Public,
            default_value: None,
        };
        let projection = prepare_selected_class_projection(vec![CheckedClassRegistration {
            class: RuntimeClass {
                display: None,
                name: class.clone(),
                parent: Some(runmat_types::standard::DYNAMIC_PROPERTIES.owned()),
                properties: [
                    property("level", MemberAccess::Public, false),
                    property("packet", MemberAccess::Public, false),
                    property("hiddenLevel", MemberAccess::Private, false),
                    property("computed", MemberAccess::Public, true),
                ]
                .map(|entry| (entry.name.clone(), entry))
                .into_iter()
                .collect(),
                methods: HashMap::new(),
                events: HashMap::new(),
            },
            method_bindings: HashMap::new(),
            is_sealed: false,
            is_abstract: false,
            enumerations: Vec::new(),
        }])
        .unwrap();
        let declarations = projection.receiver_declarations(&class).unwrap();
        let definition = Arc::new(FunctionDefinitionOwner::default());
        let (seal, key) = SelectedReceiverDeclarationSeal::issue();
        assert!(definition.admit_selected_receiver_seal(seal.clone()));
        assert!(seal.fill(&key, declarations.clone()));
        let binding = BoundFunctionBinding::local(
            1,
            runtime.session_lease(),
            FunctionDefinitionOwner::issue(&definition, 1),
            Vec::new(),
            LocalExport::Ephemeral,
        );
        let facts = SelectedObjectClassFacts::new(declarations, binding, HashMap::new()).unwrap();
        let runtime = runtime.with_selected_class_projection(projection);
        let _scope = runtime.enter();
        let mut object = ObjectInstance::new(class.clone())
            .with_selected_class(Rc::new(facts))
            .unwrap();
        let exact_boundary = 1_u64 << 53;
        let initial = exact_boundary + 1;
        object.replace_property_unbounded("level".into(), Value::Int(IntValue::U64(initial)));
        let packet = |number, reverse| {
            let mut fields = [
                (
                    "values".to_owned(),
                    Value::Cell(CellArray::new(vec![Value::Num(number)], 1, 1).unwrap()),
                ),
                ("label".to_owned(), Value::from("fixed")),
            ];
            if reverse {
                fields.reverse();
            }
            let record = StructValue::from_fields_unbounded(fields);
            Value::StructArray(StructArray::new(vec![record.clone(), record], vec![2, 1]).unwrap())
        };
        object.replace_property_unbounded("packet".into(), packet(3.0, false));
        let root = runmat_gc::gc_allocate_rooted(Value::Object(object)).unwrap();
        let receiver = Value::HandleObject(HandleRef {
            class_name: class.into(),
            target: root.handle(),
            valid: true,
        });
        let wait = |name: &str, expected: Option<Value>| {
            let mut args = vec![receiver.clone(), Value::from(name)];
            args.extend(expected);
            Box::pin(runtime.wait_for_selected_ordinary_handle(
                BuiltinArguments::from_borrowed(&args, Some(&runtime)).unwrap(),
            ))
        };
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(matches!(
            wait("level", Some(Value::Int(IntValue::U64(initial))))
                .as_mut()
                .poll(&mut cx),
            Poll::Ready(Ok(()))
        ));
        assert!(matches!(
            wait("packet", Some(packet(3.0, true)))
                .as_mut()
                .poll(&mut cx),
            Poll::Ready(Ok(()))
        ));
        let handles = Value::Cell(CellArray::new(vec![receiver.clone()], 1, 1).unwrap());
        assert!(matches!(
            wait("packet", Some(handles)).as_mut().poll(&mut cx),
            Poll::Ready(Err(error))
                if error.identifier() == Some("RunMat:waitfor:StoredPropertyUnavailable")
        ));
        // waitfor.html: an invalid property name keeps execution blocked.
        // A private property is not a valid name outside the class.
        let mut blocked: Vec<_> = ["hiddenLevel", "noSuchProperty"]
            .map(|name| wait(name, None))
            .into_iter()
            .collect();
        for waiting in &mut blocked {
            assert!(waiting.as_mut().poll(&mut cx).is_pending());
        }
        // A dependent property re-runs its getter after each object commit.
        // This fixture has no get method, so the read is the stored value.
        let publish_computed = |value: f64| {
            let Value::HandleObject(handle) = &receiver else {
                unreachable!("fixture receiver")
            };
            let mutation = crate::object::handle_mutation::SelectedHandleMutation::capture(
                Some(&runtime),
                handle,
            )
            .unwrap();
            let mut successor = mutation.original().clone();
            successor.replace_property_unbounded("computed".into(), Value::Num(value));
            assert!(mutation.publish_object(successor, |_| Ok(())).is_ok());
        };
        publish_computed(1.0);
        assert!(matches!(
            wait("computed", Some(Value::Num(1.0)))
                .as_mut()
                .poll(&mut cx),
            Poll::Ready(Ok(()))
        ));
        let mut computed_change = wait("computed", None);
        let mut computed_value = wait("computed", Some(Value::Num(5.0)));
        assert!(computed_change.as_mut().poll(&mut cx).is_pending());
        assert!(computed_value.as_mut().poll(&mut cx).is_pending());
        futures::executor::block_on(crate::object::resolve::store_member_traced_in_context(
            &runtime,
            receiver.clone(),
            "level".into(),
            Value::Int(IntValue::U64(initial)),
            None,
        ))
        .unwrap();
        // Another property's commit re-runs the getter; its value is unchanged.
        assert!(computed_change.as_mut().poll(&mut cx).is_pending());
        assert!(computed_value.as_mut().poll(&mut cx).is_pending());
        publish_computed(4.0);
        assert!(matches!(
            computed_change.as_mut().poll(&mut cx),
            Poll::Ready(Ok(()))
        ));
        assert!(computed_value.as_mut().poll(&mut cx).is_pending());
        publish_computed(5.0);
        assert!(matches!(
            computed_value.as_mut().poll(&mut cx),
            Poll::Ready(Ok(()))
        ));
        let mut transient = wait("level", Some(Value::Num(exact_boundary as f64)));
        assert!(transient.as_mut().poll(&mut cx).is_pending());
        for level in [exact_boundary, initial] {
            futures::executor::block_on(crate::object::resolve::store_member_traced_in_context(
                &runtime,
                receiver.clone(),
                "level".into(),
                Value::Int(IntValue::U64(level)),
                None,
            ))
            .unwrap();
        }
        assert!(matches!(
            transient.as_mut().poll(&mut cx),
            Poll::Ready(Ok(()))
        ));
        let mut nested = wait("packet", Some(packet(8.0, true)));
        assert!(nested.as_mut().poll(&mut cx).is_pending());
        for number in [8.0, 3.0] {
            futures::executor::block_on(crate::object::resolve::store_member_traced_in_context(
                &runtime,
                receiver.clone(),
                "packet".into(),
                packet(number, false),
                None,
            ))
            .unwrap();
        }
        assert!(matches!(nested.as_mut().poll(&mut cx), Poll::Ready(Ok(()))));
        {
            use crate::builtins::introspection::dynamicprops::operations::{
                addprop_builtin, dynamic_property_delete_builtin,
            };
            let metadata = futures::executor::block_on(addprop_builtin(
                Some(runtime.clone()),
                receiver.clone(),
                "gain".into(),
            ))
            .unwrap();
            let mut removed = wait("gain", Some(Value::Num(99.0)));
            assert!(removed.as_mut().poll(&mut cx).is_pending());
            futures::executor::block_on(dynamic_property_delete_builtin(
                Some(runtime.clone()),
                metadata.value().clone(),
            ))
            .unwrap();
            assert!(matches!(
                removed.as_mut().poll(&mut cx),
                Poll::Ready(Err(error))
                    if error.identifier() == Some("RunMat:waitfor:StoredPropertyUnavailable")
            ));
        }
        let mut retired = wait("level", Some(Value::Num(0.0)));
        assert!(retired.as_mut().poll(&mut cx).is_pending());
        futures::executor::block_on(crate::call_builtin_async_with_outputs_in_context(
            &runtime,
            "delete",
            std::slice::from_ref(&receiver),
            0,
        ))
        .unwrap();
        assert!(matches!(
            retired.as_mut().poll(&mut cx),
            Poll::Ready(Ok(()))
        ));
        // Deleting the object ends the waits on invalid property names.
        for mut waiting in blocked {
            assert!(matches!(
                waiting.as_mut().poll(&mut cx),
                Poll::Ready(Ok(()))
            ));
        }
    });
}
