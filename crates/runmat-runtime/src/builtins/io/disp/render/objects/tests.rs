use super::*;
use crate::user_functions::test_support::{exact_fixture_runtime, rooted_single_value_sequence};
use runmat_types::{
    ClassIdentity, ClassMethodOwner, ClassMethodRole, DisplayAttributeFacts, EventAccess,
    EventAttributes, EventDeclaration, MemberName, PropertyDisplayFacts,
};
use runmat_value::{
    BoundFunctionBinding, FunctionDefinitionOwner, LocalExport, ObjectInstance,
    SelectedObjectClassFacts, SelectedReceiverClassDeclaration, SelectedReceiverConstant,
    SelectedReceiverConstructorDisplay, SelectedReceiverDeclarationSeal,
    SelectedReceiverDeclarations, SelectedReceiverMethodDeclaration,
    SelectedReceiverPropertyDeclaration,
};
use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

const ORDINARY: DisplayAttributeFacts = DisplayAttributeFacts {
    is_hidden: Some(false),
    is_abstract: Some(false),
};

fn event_declarations<const N: usize>(
    specs: [(&str, bool, EventAccess); N],
) -> HashMap<MemberName, EventDeclaration> {
    specs
        .into_iter()
        .map(|(name, is_hidden, listen_access)| {
            let name = MemberName::from(name);
            let event = EventDeclaration {
                name: name.clone(),
                attributes: EventAttributes {
                    is_hidden,
                    listen_access,
                    notify_access: EventAccess::Private,
                },
                declared_attributes: Vec::new(),
                span: Default::default(),
            };
            (name, event)
        })
        .collect()
}

fn selected_receiver(
    runtime: &RuntimeContext,
    known_visibility: bool,
    is_handle: bool,
) -> (ObjectInstance, BoundFunctionBinding) {
    selected_receiver_with_ancestry(runtime, known_visibility, is_handle, false, true, None)
}

enum ConstantFixture {
    Literal,
    Text,
    Unavailable,
}

fn selected_receiver_with_ancestry(
    runtime: &RuntimeContext,
    known_visibility: bool,
    is_handle: bool,
    inherited: bool,
    dependent_zeta: bool,
    static_constant: Option<ConstantFixture>,
) -> (ObjectInstance, BoundFunctionBinding) {
    selected_receiver_with_handle_base(
        runtime,
        known_visibility,
        is_handle.then_some(runmat_types::standard::HANDLE),
        inherited,
        dependent_zeta,
        static_constant,
    )
}

fn selected_receiver_with_handle_base(
    runtime: &RuntimeContext,
    known_visibility: bool,
    handle_base: Option<runmat_types::StaticClassIdentity>,
    inherited: bool,
    dependent_zeta: bool,
    static_constant: Option<ConstantFixture>,
) -> (ObjectInstance, BoundFunctionBinding) {
    let is_handle = handle_base.is_some();
    let class = ClassIdentity::new("example.DetailedObject").unwrap();
    let ancestor = ClassIdentity::new("example.DisplayBase").unwrap();
    let hidden_ancestor = ClassIdentity::new("example.HiddenDisplayBase").unwrap();
    let fields = [
        ("zeta", MemberAccess::Public, dependent_zeta, Some(false)),
        ("hidden", MemberAccess::Public, false, Some(true)),
        ("secret", MemberAccess::Private, false, Some(false)),
        (
            "alpha",
            MemberAccess::Public,
            false,
            known_visibility.then_some(false),
        ),
    ];
    let mut properties = fields
        .into_iter()
        .enumerate()
        .map(
            |(declaration_index, (name, get_access, is_dependent, is_hidden))| {
                (
                    MemberName::from(name),
                    SelectedReceiverPropertyDeclaration {
                        transient_default: None,
                        display: Some(PropertyDisplayFacts {
                            events: Default::default(),
                            is_transient: false,
                            declaration_index,
                            is_hidden,
                            is_abstract: Some(false),
                        }),
                        is_static: false,
                        is_constant: false,
                        is_dependent,
                        get_access,
                        set_access: MemberAccess::Private,
                        constant: None,
                    },
                )
            },
        )
        .collect::<HashMap<_, _>>();
    if let Some(static_constant) = static_constant {
        let declaration_index = properties.len();
        properties.insert(
            MemberName::from("sharedConstant"),
            SelectedReceiverPropertyDeclaration {
                transient_default: None,
                display: Some(PropertyDisplayFacts {
                    events: Default::default(),
                    is_transient: false,
                    declaration_index,
                    is_hidden: Some(false),
                    is_abstract: Some(false),
                }),
                is_static: true,
                is_constant: true,
                is_dependent: false,
                get_access: MemberAccess::Public,
                set_access: MemberAccess::Private,
                constant: match static_constant {
                    ConstantFixture::Literal => {
                        Some(SelectedReceiverConstant::DoubleBits(42.5_f64.to_bits()))
                    }
                    ConstantFixture::Text => {
                        Some(SelectedReceiverConstant::Text("kept \"é\"".into()))
                    }
                    ConstantFixture::Unavailable => None,
                },
            },
        );
    }
    let ancestor_properties = if inherited {
        let mut getter = properties.remove(&MemberName::from("zeta")).unwrap();
        for property in properties.values_mut() {
            property.display.as_mut().unwrap().declaration_index -= 1;
        }
        let mut abstract_property = getter.clone();
        let facts = abstract_property.display.as_mut().unwrap();
        facts.declaration_index = 1;
        facts.is_abstract = Some(true);
        let mut shadowed = getter.clone();
        shadowed.display.as_mut().unwrap().declaration_index = 2;
        shadowed.is_dependent = false;
        getter.display.as_mut().unwrap().declaration_index = 0;
        Some(HashMap::from([
            (MemberName::from("zeta"), getter),
            (MemberName::from("baseAbstract"), abstract_property),
            (MemberName::from("secret"), shadowed),
        ]))
    } else {
        None
    };
    let definition = Arc::new(FunctionDefinitionOwner::default());
    let bind = |function| {
        BoundFunctionBinding::local(
            function,
            runtime.session_lease(),
            FunctionDefinitionOwner::issue(&definition, function),
            Vec::new(),
            LocalExport::Ephemeral,
        )
    };
    let mut methods = HashMap::new();
    let mut bindings = HashMap::new();
    let getter_name = if dependent_zeta {
        "get.zeta"
    } else {
        "get.hidden"
    };
    for (index, (name, display)) in [
        (getter_name, Some(ORDINARY)),
        (
            "subsref",
            Some(DisplayAttributeFacts {
                is_hidden: Some(true),
                ..ORDINARY
            }),
        ),
        ("disp", None),
        ("display", Some(ORDINARY)),
    ]
    .into_iter()
    .enumerate()
    {
        let owner = ClassMethodOwner {
            declaring_class: if inherited && name == "get.zeta" {
                ancestor.clone()
            } else {
                class.clone()
            },
            method: name.into(),
            is_static: false,
            role: ClassMethodRole::Ordinary,
        };
        methods.insert(
            owner.clone(),
            Arc::new(SelectedReceiverMethodDeclaration {
                display,
                owner: owner.clone(),
                is_abstract: false,
                is_sealed: false,
                access: MemberAccess::Public,
                standard_substruct: name == "subsref",
                host_builtin: None,
            }),
        );
        bindings.insert(owner, Some(bind(index + 1)));
    }
    if inherited {
        for (index, (declaring_class, name, is_static, access)) in [
            (&ancestor, "assemble", true, MemberAccess::Public),
            (&ancestor, "shadowedMethod", false, MemberAccess::Public),
            (&class, "shadowedMethod", false, MemberAccess::Private),
        ]
        .into_iter()
        .enumerate()
        {
            let owner = ClassMethodOwner {
                declaring_class: declaring_class.clone(),
                method: name.into(),
                is_static,
                role: ClassMethodRole::Ordinary,
            };
            methods.insert(
                owner.clone(),
                Arc::new(SelectedReceiverMethodDeclaration {
                    display: Some(ORDINARY),
                    owner: owner.clone(),
                    is_abstract: false,
                    is_sealed: false,
                    access,
                    standard_substruct: false,
                    host_builtin: None,
                }),
            );
            bindings.insert(owner, Some(bind(index + 6)));
        }
    }
    let getter = bindings
        .iter()
        .find(|(owner, _)| owner.method.display_name() == getter_name)
        .unwrap()
        .1
        .clone()
        .unwrap();
    let builtin_parent = handle_base.map(|base| base.owned());
    let mut classes = HashMap::from([(
        class.clone(),
        SelectedReceiverClassDeclaration {
            inferior_classes: Vec::new(),
            display: Some(ORDINARY),
            is_sealed: false,
            constructor: SelectedReceiverConstructorDisplay::Declared(
                SelectedReceiverMethodDeclaration {
                    display: Some(DisplayAttributeFacts {
                        is_hidden: Some(!inherited),
                        is_abstract: Some(false),
                    }),
                    owner: ClassMethodOwner {
                        declaring_class: class.clone(),
                        method: "DetailedObject".into(),
                        is_static: false,
                        role: ClassMethodRole::Constructor,
                    },
                    is_abstract: false,
                    is_sealed: false,
                    access: if inherited {
                        MemberAccess::Public
                    } else {
                        MemberAccess::Protected
                    },
                    standard_substruct: false,
                    host_builtin: None,
                },
            ),
            direct_superclasses: inherited
                .then(|| ancestor.clone())
                .or_else(|| builtin_parent.clone())
                .into_iter()
                .collect(),
            properties,
            events: if inherited && is_handle {
                event_declarations([
                    ("DetailChanged", false, EventAccess::Public),
                    ("PrivateShadow", false, EventAccess::Private),
                    ("HiddenShadow", true, EventAccess::Public),
                    ("ProtectedEvent", false, EventAccess::Protected),
                    (
                        "ListedClasses",
                        false,
                        EventAccess::Classes(vec![ancestor.clone()]),
                    ),
                ])
            } else {
                HashMap::new()
            },
        },
    )]);
    let mut ancestry = vec![class.clone()];
    if let Some(properties) = ancestor_properties {
        ancestry.push(ancestor.clone());
        ancestry.push(hidden_ancestor.clone());
        classes.insert(
            ancestor,
            SelectedReceiverClassDeclaration {
                inferior_classes: Vec::new(),
                is_sealed: false,
                display: Some(DisplayAttributeFacts {
                    is_hidden: known_visibility.then_some(false),
                    is_abstract: Some(true),
                }),
                constructor: SelectedReceiverConstructorDisplay::Absent,
                direct_superclasses: vec![hidden_ancestor.clone()],
                properties,
                events: if is_handle {
                    event_declarations([
                        ("InheritedChanged", false, EventAccess::Public),
                        ("DetailChanged", false, EventAccess::Public),
                        ("PrivateShadow", false, EventAccess::Public),
                        ("HiddenShadow", false, EventAccess::Public),
                    ])
                } else {
                    HashMap::new()
                },
            },
        );
        classes.insert(
            hidden_ancestor,
            SelectedReceiverClassDeclaration {
                inferior_classes: Vec::new(),
                is_sealed: false,
                display: Some(DisplayAttributeFacts {
                    is_hidden: Some(true),
                    ..ORDINARY
                }),
                constructor: SelectedReceiverConstructorDisplay::Absent,
                direct_superclasses: builtin_parent.iter().cloned().collect(),
                properties: HashMap::new(),
                events: HashMap::new(),
            },
        );
    }
    if let Some(base) = builtin_parent.filter(|base| !base.is(runmat_types::standard::HANDLE)) {
        ancestry.push(base.clone());
        classes.insert(
            base,
            SelectedReceiverClassDeclaration {
                inferior_classes: Vec::new(),
                is_sealed: false,
                display: Some(ORDINARY),
                constructor: SelectedReceiverConstructorDisplay::Absent,
                direct_superclasses: vec![runmat_types::standard::HANDLE.owned()],
                properties: HashMap::new(),
                events: HashMap::new(),
            },
        );
    }
    let declarations = Arc::new(
        SelectedReceiverDeclarations::new(class.clone(), is_handle, ancestry, classes, methods)
            .unwrap(),
    );
    let (seal, key) = SelectedReceiverDeclarationSeal::issue();
    assert!(definition.admit_selected_receiver_seal(Arc::clone(&seal)));
    assert!(seal.fill(&key, Arc::clone(&declarations)));
    let selected = Rc::new(SelectedObjectClassFacts::new(declarations, bind(5), bindings).unwrap());
    let mut object = ObjectInstance::new(class);
    for (name, text) in [
        ("alpha", "stored"),
        ("zeta", "not the getter result"),
        ("hidden", "hidden"),
        ("secret", "private"),
        ("undeclared", "storage only"),
        ("baseAbstract", "unavailable abstract declaration"),
    ] {
        object.replace_property_unbounded(name.into(), Value::string(text));
    }
    (object.with_selected_class(selected).unwrap(), getter)
}

#[test]
fn selected_object_report_inherits_public_values_and_rechecks_dynamic_visibility() {
    // The GC heap is process-wide; hold it so a parallel test's reset
    // cannot invalidate this test's handles.
    let _gc = runmat_gc::gc_test_guard();
    let runtime = exact_fixture_runtime();
    let _scope = runtime.enter();
    let (object, getter) = selected_receiver_with_ancestry(&runtime, true, true, true, true, None);
    let class = object.class_name().clone();
    let selected = crate::class_registry::checked_receiver_projection(&object)
        .unwrap()
        .unwrap();
    let layout = selected.display_layout().unwrap();
    let inventory = layout.public_method_inventory();
    assert!(inventory.needs_more_evidence());
    let mut methods = inventory.declared_public_methods().collect::<Vec<_>>();
    methods.sort_unstable_by(|left, right| left.owner.method.cmp(&right.owner.method));
    assert_eq!(
        methods
            .iter()
            .map(|method| method.owner.method.display_name())
            .collect::<Vec<_>>(),
        ["DetailedObject", "assemble", "display"]
    );
    let [constructor, inherited_static, ordinary] = methods.as_slice() else {
        unreachable!("confirmed exact declared method inventory")
    };
    assert_eq!(constructor.owner.role, ClassMethodRole::Constructor);
    assert!(!selected.receiver_declares_method(&class, &constructor.owner.method));
    assert!(inherited_static.owner.is_static);
    assert_eq!(
        inherited_static.owner.declaring_class.display_name(),
        "example.DisplayBase"
    );
    assert_eq!(&ordinary.owner.declaring_class, &class);
    assert!(layout.event_inventory_needs_intrinsics());
    let mut events = layout
        .declared_public_events()
        .map(|(event, owner)| (event.name.display_name(), owner.display_name()))
        .collect::<Vec<_>>();
    events.sort_unstable();
    assert_eq!(
        events,
        [
            ("DetailChanged", "example.DetailedObject"),
            ("InheritedChanged", "example.DisplayBase"),
        ]
    );
    for (name, owner) in [
        ("DetailChanged", "example.DetailedObject"),
        ("InheritedChanged", "example.DisplayBase"),
        ("HiddenShadow", "example.DetailedObject"),
        ("PrivateShadow", "example.DetailedObject"),
    ] {
        let (_, effective_owner) = selected
            .receiver_event(&class, &MemberName::from(name))
            .unwrap();
        assert_eq!(effective_owner.display_name(), owner);
    }
    let mut builder = object.into_unbounded_builder().ok().unwrap();
    for (name, hidden, get_access) in [
        ("zDynamic", false, MemberAccess::Public),
        ("hiddenDynamic", true, MemberAccess::Public),
        ("secretDynamic", false, MemberAccess::Private),
        ("aDynamic", false, MemberAccess::Public),
    ] {
        let mut property = DynamicPropertyDef::new(name.to_owned(), class.clone());
        property.hidden = hidden;
        property.get_access = get_access;
        property.set_access = MemberAccess::Private;
        assert!(builder.insert_dynamic(name.to_owned(), property).is_none());
        assert!(builder
            .insert(name.to_owned(), Value::string(name))
            .is_none());
    }
    let target = runmat_gc::gc_allocate(Value::Object(builder.finish())).unwrap();
    let value = RootedValue::in_context(
        Value::HandleObject(runmat_value::HandleRef {
            class_name: class.clone().into(),
            target,
            valid: true,
        }),
        &runtime,
    )
    .unwrap();
    let calls = Rc::new(Cell::new(0));
    let observed = Rc::clone(&calls);
    let _port = crate::user_functions::install_local_bound_function_invoker(Rc::new(
        move |runtime, binding, arguments, outputs, _| {
            assert_eq!(
                binding, getter,
                "only the real inherited default getter can run"
            );
            assert_eq!(outputs, 1);
            assert_eq!(arguments.view().len(), 1);
            let Some(Value::HandleObject(handle)) = arguments.view().get(0) else {
                panic!("getter must receive the exact original handle");
            };
            assert_eq!(handle.target, target);
            let call = observed.get();
            observed.set(call + 1);
            crate::execution::admit_executable_sequence_with(&runtime, move || async move {
                if call == 1 {
                    let mut first = true;
                    std::future::poll_fn(|cx| {
                        if std::mem::take(&mut first) {
                            cx.waker().wake_by_ref();
                            std::task::Poll::Pending
                        } else {
                            std::task::Poll::Ready(())
                        }
                    })
                    .await;
                    runmat_gc::gc_with_value_mut(&target, |slot| {
                        let Value::Object(object) = slot else {
                            panic!("expected the selected backing object");
                        };
                        let mut builder = object.clone().into_unbounded_builder().ok().unwrap();
                        builder.dynamic_property_mut("zDynamic").unwrap().get_access =
                            MemberAccess::Private;
                        *object = builder.finish();
                    })
                    .unwrap();
                }
                rooted_single_value_sequence(Value::string("inherited"))
            })
        },
    ))
    .unwrap();

    let capture = crate::console::begin_capture().unwrap();
    let array =
        runmat_value::ObjectArray::row(class, vec![value.value().clone(), value.value().clone()])
            .unwrap();
    futures::executor::block_on(
        super::report::prepare_report(&runtime, Value::ObjectArray(array)).unwrap(),
    )
    .unwrap();
    assert_eq!(calls.get(), 0, "nonscalar names do not invoke getters");
    futures::executor::block_on(
        super::report::prepare_report(&runtime, value.value().clone()).unwrap(),
    )
    .unwrap();
    let error = futures::executor::block_on(
        super::report::prepare_report(&runtime, value.value().clone()).unwrap(),
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("dynamic properties changed"),
        "{error}"
    );
    assert_eq!(calls.get(), 2);
    let entries = capture.finish_entries();
    assert_eq!(entries.len(), 2, "no partial report on a visibility change");
    assert_eq!(
        entries[0].text.as_str(),
        concat!(
            "1×2 example.DetailedObject (handle) array with properties:\n",
            "    alpha\n    zeta\n",
            "  Verified public method declarations: DetailedObject, assemble, display\n",
            "  Verified public event declarations: DetailChanged, InheritedChanged\n",
            "  Superclasses: example.DisplayBase, handle\n"
        )
    );
    assert_eq!(
        entries[1].text.as_str(),
        concat!(
            "example.DetailedObject (handle) with properties:\n",
            "       alpha: \"stored\"\n",
            "        zeta: \"inherited\"\n",
            "    zDynamic: \"zDynamic\"\n",
            "    aDynamic: \"aDynamic\"\n",
            "  Verified public method declarations: DetailedObject, assemble, display\n",
            "  Verified public event declarations: DetailChanged, InheritedChanged\n",
            "  Superclasses: example.DisplayBase, handle\n"
        )
    );
}

#[test]
fn selected_object_report_uses_exact_superclass_visibility_and_constants() {
    // The GC heap is process-wide; hold it so a parallel test's reset
    // cannot invalidate this test's handles.
    let _gc = runmat_gc::gc_test_guard();
    let runtime = exact_fixture_runtime();
    let _scope = runtime.enter();
    runtime
        .display_format_owner()
        .set(runmat_value::FormatMode::Short);
    let (object, getter) = selected_receiver_with_ancestry(
        &runtime,
        true,
        false,
        true,
        true,
        Some(ConstantFixture::Literal),
    );
    let class = object.class_name().clone();
    let value = Value::Object(object);
    let (unknown_ancestor, _) =
        selected_receiver_with_ancestry(&runtime, false, false, true, true, None);
    let (unknown_constant, _) = selected_receiver_with_ancestry(
        &runtime,
        true,
        false,
        true,
        true,
        Some(ConstantFixture::Unavailable),
    );
    // A nominal class lookup now sees a different initializer. The exact
    // receiver still has the constant from its original constructor seal.
    let name = MemberName::from("sharedConstant");
    let replacement = crate::class_registry::RuntimeProperty {
        display: None,
        name: name.clone(),
        is_static: true,
        is_constant: true,
        is_dependent: false,
        get_access: MemberAccess::Public,
        set_access: MemberAccess::Private,
        default_value: Some(Value::Num(999.0)),
    };
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        name: class.clone(),
        parent: None,
        display: None,
        properties: HashMap::from([(name, replacement)]),
        events: HashMap::new(),
        methods: HashMap::new(),
    });
    assert_eq!(
        crate::object::resolve::load_static_member(&class, "sharedConstant", None).unwrap(),
        Value::Num(999.0),
    );
    let calls = Rc::new(Cell::new(0));
    let observed = Rc::clone(&calls);
    let _port = crate::user_functions::install_local_bound_function_invoker(Rc::new(
        move |runtime, binding, arguments, outputs, _| {
            assert_eq!(binding, getter);
            assert_eq!(outputs, 1);
            assert!(matches!(arguments.view().get(0), Some(Value::Object(_))));
            observed.set(observed.get() + 1);
            crate::execution::admit_executable_sequence_with(&runtime, || async {
                rooted_single_value_sequence(Value::string("inherited"))
            })
        },
    ))
    .unwrap();
    let report = |value| {
        futures::executor::block_on(super::report::prepare_report(&runtime, value).unwrap())
    };
    let capture = crate::console::begin_capture().unwrap();
    report(Value::ObjectArray(
        runmat_value::ObjectArray::row(class, vec![value.clone(), value.clone()]).unwrap(),
    ))
    .unwrap();
    assert_eq!(calls.get(), 0, "array details list names only");
    report(value.clone()).unwrap();
    runtime
        .display_format_owner()
        .set(runmat_value::FormatMode::ShortG);
    report(value).unwrap();
    let error = report(Value::Object(unknown_constant)).unwrap_err();
    assert!(error.to_string().contains("issuing declaration"), "{error}");
    let error = report(Value::Object(unknown_ancestor)).unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:ClassDisplayMetadataUnavailable")
    );
    assert!(
        error.to_string().contains("superclass display visibility"),
        "{error}"
    );
    assert_eq!(
        calls.get(),
        2,
        "only scalar details with complete facts run the getter"
    );
    let entries = capture.finish_entries();
    assert_eq!(entries.len(), 3, "unknown or missing facts do not publish");
    assert_eq!(
        entries[0].text.as_str(),
        concat!(
            "1×2 example.DetailedObject array with properties:\n",
            "    alpha\n    sharedConstant\n    zeta\n",
            "  Verified public method declarations: DetailedObject, assemble, display\n",
            "  Superclasses: example.DisplayBase\n"
        )
    );
    assert_eq!(
        entries[1].text.as_str(),
        concat!(
            "example.DetailedObject with properties:\n",
            "             alpha: \"stored\"\n    sharedConstant: 42.5000\n              zeta: \"inherited\"\n",
            "  Verified public method declarations: DetailedObject, assemble, display\n",
            "  Superclasses: example.DisplayBase\n"
        )
    );
    assert_eq!(
        entries[2].text.as_str(),
        concat!(
            "example.DetailedObject with properties:\n",
            "             alpha: \"stored\"\n    sharedConstant: 42.5\n              zeta: \"inherited\"\n",
            "  Verified public method declarations: DetailedObject, assemble, display\n",
            "  Superclasses: example.DisplayBase\n"
        )
    );
}

#[test]
fn selected_object_property_section_uses_exact_getter_without_overloads() {
    // The GC heap is process-wide; hold it so a parallel test's reset
    // cannot invalidate this test's handles.
    let _gc = runmat_gc::gc_test_guard();
    for is_handle in [false, true] {
        selected_scalar_property_section(is_handle);
    }
}

fn selected_scalar_property_section(is_handle: bool) {
    let runtime = exact_fixture_runtime();
    let _scope = runtime.enter();
    let (object, getter) = selected_receiver(&runtime, true, is_handle);
    let receipt = crate::class_registry::checked_receiver_projection(&object)
        .unwrap()
        .unwrap();
    let layout = receipt.display_layout().unwrap();
    assert_eq!(layout.class().display_name(), "example.DetailedObject");
    let constructor = layout
        .constructor()
        .declaration()
        .expect("exact constructor declaration");
    assert_eq!(&constructor.owner.declaring_class, layout.class());
    assert_eq!(constructor.owner.role, ClassMethodRole::Constructor);
    assert_eq!(constructor.display.unwrap().is_hidden, Some(true));
    assert_eq!(constructor.access, MemberAccess::Protected);
    assert!(!receipt.receiver_declares_method(layout.class(), &constructor.owner.method));
    assert_eq!(layout.ordinary_methods().count(), 4);
    let subscript = layout
        .ordinary_methods()
        .find(|method| method.owner.method.display_name() == "subsref")
        .unwrap();
    assert_eq!(subscript.display.unwrap().is_hidden, Some(true));
    assert_eq!(subscript.access, MemberAccess::Public);
    assert_eq!(subscript.owner.role, ClassMethodRole::Ordinary);
    assert!(layout
        .ordinary_methods()
        .any(|method| method.owner.method.display_name() == "disp" && method.display.is_none()));
    let inventory = layout.public_method_inventory();
    assert!(inventory.needs_more_evidence());
    assert_eq!(
        inventory
            .declared_public_methods()
            .map(|method| method.owner.method.display_name())
            .collect::<Vec<_>>(),
        ["display"]
    );

    let calls = Rc::new(Cell::new(0));
    let observed = Rc::clone(&calls);
    let _port = crate::user_functions::install_local_bound_function_invoker(Rc::new(
        move |runtime, binding, arguments, outputs, _| {
            assert_eq!(
                binding, getter,
                "display and indexing overloads must not run"
            );
            assert_eq!(arguments.view().len(), 1);
            assert_eq!(outputs, 1);
            let handle = match &arguments.view()[0] {
                Value::HandleObject(handle) if is_handle => Some(handle.clone()),
                Value::Object(_) if !is_handle => None,
                _ => panic!("getter did not receive its original representation"),
            };
            let call = observed.get();
            observed.set(call + 1);
            crate::execution::admit_executable_sequence_with(&runtime, move || async move {
                match call {
                    0 => rooted_single_value_sequence(Value::string("computed")),
                    1 => Err(crate::runtime_error::semantic_error(
                        "DetailFixtureGetterFailed",
                        "fixture getter failed",
                    )),
                    2 => {
                        let mut first_poll = true;
                        std::future::poll_fn(|cx| {
                            if std::mem::take(&mut first_poll) {
                                cx.waker().wake_by_ref();
                                std::task::Poll::Pending
                            } else {
                                std::task::Poll::Ready(())
                            }
                        })
                        .await;
                        let handle = handle.expect("only a handle can be deleted");
                        assert!(crate::set_handle_valid(&handle, false));
                        rooted_single_value_sequence(Value::string("retired during read"))
                    }
                    _ => panic!("a retired receiver must never invoke a getter"),
                }
            })
        },
    ))
    .unwrap();

    let value = if is_handle {
        let class_name = object.class_name().clone().into();
        let target = runmat_gc::gc_allocate(Value::Object(object)).unwrap();
        Value::HandleObject(runmat_value::HandleRef {
            class_name,
            target,
            valid: true,
        })
    } else {
        Value::Object(object)
    };
    let value = RootedValue::in_context(value, &runtime).unwrap();
    let section = |runtime| {
        selected_object_property_section(runtime, value.value().clone())
            .map(|result| result.expect("issued scalar must select the object renderer"))
    };
    let class = layout.class().clone();
    let issued_array = |len| {
        Value::ObjectArray(
            runmat_value::ObjectArray::row(class.clone(), vec![value.value().clone(); len])
                .unwrap(),
        )
    };
    if is_handle {
        let names = selected_object_property_section(&runtime, issued_array(2))
            .unwrap()
            .unwrap();
        assert_eq!(
            futures::executor::block_on(names).unwrap(),
            ["    zeta", "    alpha"]
        );
        assert_eq!(
            calls.get(),
            0,
            "names-only handle list cannot call the getter"
        );
    }
    let work = selected_object_property_section(&runtime, issued_array(1))
        .unwrap()
        .unwrap();
    let foreign = exact_fixture_runtime();
    let _foreign = foreign.enter();
    let lines = futures::executor::block_on(work).expect("read in the issuing scope");
    assert_eq!(lines, ["     zeta: \"computed\"", "    alpha: \"stored\""]);
    assert_eq!(calls.get(), 1);

    let foreign_work = section(&foreign).unwrap();
    let error = futures::executor::block_on(foreign_work).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:SelectedObjectInvalid"));
    assert_eq!(calls.get(), 1);

    let error = futures::executor::block_on(section(&runtime).unwrap()).unwrap_err();
    assert!(
        error.to_string().contains("fixture getter failed"),
        "{error}"
    );
    assert_eq!(calls.get(), 2);
    if is_handle {
        let deleted_during_getter =
            futures::executor::block_on(section(&runtime).unwrap()).unwrap_err();
        assert_eq!(
            deleted_during_getter.identifier(),
            Some("RunMat:details:DisplayUnavailable")
        );
        assert!(deleted_during_getter.to_string().contains("no longer live"));
        let _scope = runtime.enter();
        let capture = crate::console::begin_capture().unwrap();
        for retired in [value.value().clone(), issued_array(1)] {
            let work = super::report::prepare_report(&runtime, retired).unwrap();
            futures::executor::block_on(work).unwrap();
        }
        let work = super::report::prepare_report(&runtime, issued_array(2)).unwrap();
        futures::executor::block_on(work).unwrap();
        let foreign_report =
            super::report::prepare_report(&foreign, value.value().clone()).unwrap();
        let rejected = futures::executor::block_on(foreign_report).unwrap_err();
        assert_eq!(rejected.identifier(), Some("RunMat:SelectedObjectInvalid"));
        let Value::HandleObject(retired) = value.value() else {
            unreachable!("handle fixture")
        };
        let spoofed = Value::HandleObject(runmat_value::HandleRef {
            class_name: ClassIdentity::new("spoofed.Different").unwrap().into(),
            target: retired.target,
            valid: false,
        });
        let work = super::report::prepare_report(&runtime, spoofed).unwrap();
        assert!(futures::executor::block_on(work).is_err());
        let entries = capture.finish_entries();
        assert_eq!(entries.len(), 3);
        for entry in &entries[..2] {
            assert_eq!(
                entry.text.as_str(),
                "handle to deleted example.DetailedObject\n"
            );
        }
        let names = entries[2].text.as_str();
        assert!(names.starts_with("1×2 example.DetailedObject (handle) array with properties:\n"));
        assert!(names.contains("    zeta\n    alpha\n"));
        assert_eq!(calls.get(), 3);
    }
}

#[test]
fn selected_object_property_section_refuses_unknown_or_managed_layout_before_getters() {
    // The GC heap is process-wide; hold it so a parallel test's reset
    // cannot invalidate this test's handles.
    let _gc = runmat_gc::gc_test_guard();
    let runtime = exact_fixture_runtime();
    let _scope = runtime.enter();
    let (object, _) = selected_receiver(&runtime, false, false);
    let future = selected_object_property_section(&runtime, Value::Object(object))
        .unwrap()
        .unwrap();
    assert_eq!(
        futures::executor::block_on(future)
            .unwrap_err()
            .identifier(),
        Some("RunMat:ClassDisplayMetadataUnavailable")
    );

    let (managed, ledger) = crate::builtins::io::disp::tests::managed_display_context(16_384);
    let (object, _) = selected_receiver(&managed, true, false);
    let error = selected_object_property_section(&managed, Value::Object(object.clone()))
        .err()
        .expect("finite workspace must refuse at preparation");
    assert_eq!(
        error.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence")
    );
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let _scope = managed.enter();
    let capture = crate::console::begin_capture().unwrap();
    let report = super::report::prepare_report(&managed, Value::Object(object)).unwrap();
    let report_error = futures::executor::block_on(report).unwrap_err();
    assert_eq!(
        report_error.identifier(),
        Some("RunMat:ClassDisplayMetadataUnavailable")
    );
    assert!(report_error
        .to_string()
        .contains("exact public stored member"));
    assert!(capture.finish_entries().is_empty());
}

#[test]
fn selected_scalar_details_is_a_console_command_with_no_result_values() {
    // The GC heap is process-wide; hold it so a parallel test's reset
    // cannot invalidate this test's handles.
    let _gc = runmat_gc::gc_test_guard();
    use super::invocation::details_binding;
    use crate::builtin::RuntimeBuiltinInvocation;
    use crate::dispatcher::call_selected_builtin_async_with_outputs;

    assert!(runmat_builtins::public_builtin_catalog_entry_by_name("details").is_some());
    let binding = details_binding();
    let (managed, _) = crate::builtins::io::disp::tests::managed_display_context(262_144);
    for (runtime, finite) in [(exact_fixture_runtime(), false), (managed, true)] {
        let _scope = runtime.enter();
        let capture = crate::console::begin_capture().unwrap();
        let arguments = [Value::string("selected scalar details")];
        let call = |arguments: &[Value], requested_outputs| {
            futures::executor::block_on(call_selected_builtin_async_with_outputs(
                binding,
                arguments,
                requested_outputs,
                Some(runtime.clone()),
            ))
        };
        assert_eq!(
            call(&arguments, 1).unwrap_err().identifier(),
            Some("RunMat:details:TooManyOutputs")
        );
        assert_eq!(
            call(&[], 0).unwrap_err().identifier(),
            Some("RunMat:details:ArgumentCount")
        );
        assert_eq!(
            call(&[Value::Num(1.0), Value::Num(2.0)], 0)
                .unwrap_err()
                .identifier(),
            Some("RunMat:details:ArgumentCount")
        );
        assert!(call(&arguments, 0).unwrap().is_empty());
        let implicit = (binding.implementation)(RuntimeBuiltinInvocation::new(
            &arguments,
            Some(runtime.clone()),
            None,
        ));
        assert!(futures::executor::block_on(implicit).unwrap().is_empty());
        let entries = capture.finish_entries();
        assert_eq!(entries.len(), 2, "rejected calls emit no report or value");
        for entry in entries.iter() {
            assert_eq!(entry.stream, crate::console::ConsoleStream::Stdout);
            assert_eq!(entry.text.as_str(), "selected scalar details\n");
            assert_eq!(entry.text.has_managed_backing(), finite);
        }
    }
}

#[test]
fn managed_intrinsic_report_matches_ordinary_output_and_retains_only_admitted_text() {
    // The GC heap is process-wide; hold it so a parallel test's reset
    // cannot invalidate this test's handles.
    let _gc = runmat_gc::gc_test_guard();
    let (managed, ledger) = crate::builtins::io::disp::tests::managed_display_context(16_384);
    let ordinary = exact_fixture_runtime();
    let structure =
        runmat_value::StructValue::from_fields_unbounded([("data".to_owned(), Value::string("é"))]);
    let caught = crate::runtime_error::exception_from_error(
        crate::build_runtime_error("échec 🙂")
            .with_identifier("RunMat:DetailsFixture")
            .with_call_frames(vec![
                crate::CallFrame {
                    function: "worker".into(),
                    source_id: None,
                    span: Some((5, 9)),
                    source_owner: None,
                    diagnostic_source: Some(crate::CallFrameDiagnosticSource::new(
                        "é🙂.m".into(),
                        "% é\nfail".into(),
                    )),
                },
                crate::CallFrame {
                    function: "main".into(),
                    source_id: None,
                    span: None,
                    source_owner: None,
                    diagnostic_source: Some(crate::CallFrameDiagnosticSource::detached(
                        "main.m".into(),
                        8,
                        1,
                    )),
                },
            ])
            .build(),
    );
    let unthrown = runmat_value::MException::new("RunMat:DetailsFixture".into(), String::new());
    let caught = crate::runtime_error::add_exception_cause_in_context(None, &caught, &unthrown)
        .expect("retain one authored child in the fixture");
    {
        let _scope = managed.enter();
        let baseline = ledger.snapshot();
        let causes = crate::object::resolve::exception_property_value(
            Some(&managed),
            &caught,
            runmat_types::ExceptionProperty::Cause,
        )
        .expect("admit the existing language cause list's cell projection");
        let Value::Cell(array) = causes.value() else {
            panic!("expected a typed cause cell");
        };
        assert_eq!((array.rows, array.cols), (1, 1));
        assert!(array.shape.is_admitted());
        assert_eq!(array.data(), &[Value::MException(unthrown.clone())]);
        drop(causes);
        for (exception, rows) in [(&caught, 2), (&unthrown, 0)] {
            let stack =
                futures::executor::block_on(crate::object::resolve::load_member_with_context(
                    Some(&managed),
                    Value::MException(exception.clone()),
                    "stack".into(),
                    false,
                    None,
                ))
                .expect("managed stack member");
            let Value::StructArray(array) = stack.value() else {
                panic!("expected the typed structure-array stack");
            };
            assert_eq!(array.shape(), &[rows, 1]);
            assert!(array.shape_owner().is_admitted());
            assert!(array.field_names().eq(["file", "name", "line"]));
            assert!(array.column_owners().all(|(_, values)| values.is_exact()));
            if rows != 0 {
                let file = &array.field_values("file").unwrap()[0];
                assert_eq!(
                    file,
                    &Value::CharArray(runmat_value::CharArray::new_row("é🙂.m"))
                );
                let Value::CharArray(file) = file else {
                    panic!("expected an admitted UTF-16 character row");
                };
                assert!(file.data_owner().is_exact() && file.shape.is_admitted());
                assert_eq!(
                    array.field_values("line").unwrap(),
                    [Value::Num(2.0), Value::Num(8.0)]
                );
            }
            assert!(ledger.snapshot().live_claimed_bytes > baseline.live_claimed_bytes);
            drop(stack);
            assert_eq!(
                ledger.snapshot().live_claimed_bytes,
                baseline.live_claimed_bytes
            );
            assert_eq!(
                ledger.snapshot().live_reserved_bytes,
                baseline.live_reserved_bytes
            );
        }
    }
    let cases = [
        (Value::Num(8.0), None),
        (
            Value::Tensor(runmat_value::Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap()),
            None,
        ),
        (
            Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0])),
            Some("[]\n"),
        ),
        (
            Value::Tensor(runmat_value::Tensor::zeros(vec![2, 0, 3])),
            Some("2×0×3 empty double array\n"),
        ),
        (
            Value::LogicalArray(runmat_value::LogicalArray::new(vec![1, 0], vec![1, 2]).unwrap()),
            None,
        ),
        (
            Value::StringArray(runmat_value::StringArray::new(Vec::new(), vec![0, 1, 2]).unwrap()),
            Some("0×1×2 empty string array\n"),
        ),
        (Value::string(""), Some("\n")),
        (Value::string("é🙂\r\nnext\r\n\r\n"), Some("é🙂\nnext\n")),
        (
            Value::String(runmat_value::StringElement::Missing),
            Some("<missing>\n"),
        ),
        (Value::Bool(true), None),
        (
            Value::SparseTensor(
                runmat_value::SparseTensor::new(2, 3, vec![0, 1, 1, 2], vec![1, 0], vec![2.0, 7.0])
                    .unwrap(),
            ),
            None,
        ),
        (Value::Struct(structure.clone()), Some("    data: \"é\"\n")),
        (
            Value::StructArray(
                runmat_value::StructArray::new(vec![structure.clone(), structure], vec![1, 2])
                    .unwrap(),
            ),
            Some("1x2 struct array with fields:\n    data\n"),
        ),
        (Value::MException(caught), None),
        (Value::MException(unthrown), None),
    ];
    let capture = |runtime: &RuntimeContext, value| {
        let _scope = runtime.enter();
        let capture = crate::console::begin_capture().unwrap();
        let report = super::report::prepare_report(runtime, value).unwrap();
        futures::executor::block_on(report).unwrap();
        capture.finish_entries()
    };
    let mut last_alias = None;
    for (value, expected) in cases {
        let legacy = capture(&ordinary, value.clone());
        let finite = capture(&managed, value);
        assert_eq!(legacy.len(), 1);
        assert_eq!(finite.len(), 1);
        assert_eq!(finite[0].text.as_str(), legacy[0].text.as_str());
        if let Some(expected) = expected {
            assert_eq!(finite[0].text.as_str(), expected);
        }
        assert!(finite[0].text.has_managed_backing());
        last_alias = Some(finite[0].text.clone());
        assert!(ledger.snapshot().live_claimed_bytes > 0);
    }

    {
        let _scope = managed.enter();
        let capture = crate::console::begin_capture().unwrap();
        let before = ledger.snapshot();
        let report = super::report::prepare_report(&managed, Value::string("a".repeat(32_768)))
            .expect("the report should use the finite writer");
        assert!(futures::executor::block_on(report).is_err());
        let exception = crate::runtime_error::exception_from_error(
            crate::build_runtime_error("the retained stack exceeds the grant")
                .with_identifier("RunMat:DetailsFixture")
                .with_call_frames(vec![crate::CallFrame {
                    function: "worker".into(),
                    source_id: None,
                    span: None,
                    source_owner: None,
                    diagnostic_source: Some(crate::CallFrameDiagnosticSource::detached(
                        "🙂".repeat(32_768).into(),
                        1,
                        1,
                    )),
                }])
                .build(),
        );
        let report = super::report::prepare_report(&managed, Value::MException(exception))
            .expect("report preparation should retain only the original exception");
        assert!(futures::executor::block_on(report).is_err());
        assert_eq!(
            ledger.snapshot().live_claimed_bytes,
            before.live_claimed_bytes
        );
        assert_eq!(
            ledger.snapshot().live_reserved_bytes,
            before.live_reserved_bytes
        );
        let queued = super::report::prepare_report(&managed, Value::string("revoked")).unwrap();
        ledger.revoke();
        assert!(futures::executor::block_on(queued).is_err());
        assert!(capture.finish_entries().is_empty());
    }
    drop(managed);
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    drop(last_alias);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn managed_object_report_renders_only_exact_stored_members_and_table_properties() {
    // The GC heap is process-wide; hold it so a parallel test's reset
    // cannot invalidate this test's handles.
    let _gc = runmat_gc::gc_test_guard();
    let (runtime, _) = crate::builtins::io::disp::tests::managed_display_context(16_384);
    let table = crate::builtins::table::table_from_columns(
        vec!["NotAProperty".into()],
        vec![Value::Num(91.0)],
    )
    .unwrap();
    let (object, _) = selected_receiver_with_ancestry(
        &runtime,
        true,
        false,
        true,
        false,
        Some(ConstantFixture::Text),
    );
    let class = object.class_name().clone();
    let first = Value::Object(object);
    let array = runmat_value::ObjectArray::row(class, vec![first.clone(), first.clone()]).unwrap();
    let _scope = runtime.enter();
    let capture = crate::console::begin_capture().unwrap();
    for value in [first, Value::ObjectArray(array), table] {
        let report = super::report::prepare_report(&runtime, value).unwrap();
        futures::executor::block_on(report).unwrap();
    }
    let entries = capture.finish_entries();
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[0].text.as_str(), concat!(
        "example.DetailedObject with properties:\n",
        "    alpha: \"stored\"\n    sharedConstant: \"kept \"é\"\"\n    zeta: \"not the getter result\"\n",
        "  Verified public method declarations: DetailedObject, assemble, display\n",
        "  Superclasses: example.DisplayBase\n",
    ));
    assert_eq!(
        entries[1].text.as_str(),
        concat!(
            "1×2 example.DetailedObject array with properties:\n",
            "    alpha\n    sharedConstant\n    zeta\n",
            "  Verified public method declarations: DetailedObject, assemble, display\n",
            "  Superclasses: example.DisplayBase\n",
        )
    );
    assert_eq!(
        entries[2].text.as_str(),
        "table with properties:\n    Properties: [1×1 struct]\n"
    );
    assert!(entries.iter().all(|entry| entry.text.has_managed_backing()));
}

#[test]
fn managed_handle_report_rejects_generation_change_and_retirement_before_console_commit() {
    // The GC heap is process-wide; hold it so a parallel test's reset
    // cannot invalidate this test's handles.
    let _gc = runmat_gc::gc_test_guard();
    use crate::builtins::introspection::dynamicprops::{
        operations::addprop_builtin, DYNAMICPROPS_CLASS,
    };
    use crate::context::{HostInteraction, RuntimeHostService, RuntimeServiceFuture};
    use crate::object::handle_mutation::SelectedHandleMutation;
    use runmat_value::HandleRef;

    enum TargetChange {
        Replace(HandleRef),
        Retire(HandleRef),
    }
    #[derive(Default)]
    struct ConsolePreflight(Cell<Option<TargetChange>>);
    impl RuntimeHostService for ConsolePreflight {
        fn console(&self, _: crate::console::ConsoleStream, _: crate::console::ConsoleText) {
            panic!("this fixture captures selected console output");
        }

        fn console_limits(&self) -> Option<runmat_execution::console::ConsoleLimits> {
            // An actual allowed host preflight reenters after report preparation,
            // before the prepared rows can be published to the selected capture.
            let change = self.0.take()?;
            let runtime = crate::context::legacy::active().expect("selected report context");
            match change {
                TargetChange::Replace(handle) => {
                    let mutation =
                        SelectedHandleMutation::capture(Some(&runtime), &handle).unwrap();
                    let mut successor = mutation.original().clone();
                    crate::execution::object::replacement::replace_property(
                        Some(&runtime),
                        &mut successor,
                        "dynamicPublic",
                        Value::Num(91.0),
                        |_, source| super::allocation_error(&runtime, source),
                        |message| crate::build_runtime_error(message).build(),
                    )
                    .unwrap();
                    mutation.publish_object(successor, |_| Ok(())).unwrap();
                }
                TargetChange::Retire(handle) => {
                    assert!(
                        crate::object::handle_validity::set(Some(&runtime), &handle, false)
                            .unwrap()
                    );
                }
            }
            None
        }

        fn interact(
            &self,
            _: HostInteraction,
        ) -> RuntimeServiceFuture<Result<crate::interaction::InteractionResponse, RuntimeError>>
        {
            panic!("details is not an interaction request");
        }

        fn warning(&self, _: crate::warning_store::RuntimeWarning) {}
    }

    let (runtime, _) = crate::builtins::io::disp::tests::managed_display_context(262_144);
    let preflight = Rc::new(ConsolePreflight::default());
    let ports = runtime.service_ports().clone().with_host(preflight.clone());
    let runtime = runtime.with_service_ports(ports);
    let (object, _) = selected_receiver_with_handle_base(
        &runtime,
        true,
        Some(DYNAMICPROPS_CLASS),
        false,
        false,
        None,
    );
    let class_name = object.class_name().clone().into();
    let peer_object = object.clone();
    let handle = HandleRef {
        class_name,
        target: runmat_gc::gc_allocate(Value::Object(object)).unwrap(),
        valid: true,
    };
    let _scope = runtime.enter();
    let receiver = RootedValue::in_context(Value::HandleObject(handle.clone()), &runtime).unwrap();
    let peer = HandleRef {
        class_name: handle.class_name.clone(),
        target: runmat_gc::gc_allocate(Value::Object(peer_object)).unwrap(),
        valid: true,
    };
    let peer_root = RootedValue::in_context(Value::HandleObject(peer.clone()), &runtime).unwrap();
    let add_property = |name: &str| {
        futures::executor::block_on(addprop_builtin(
            Some(runtime.clone()),
            receiver.value().clone(),
            name.into(),
        ))
        .unwrap()
    };
    let dynamic = add_property("dynamicPublic");
    let hidden = add_property("dynamicHidden");
    let set_metadata = |metadata: &RootedValue, field: &str, value| {
        futures::executor::block_on(crate::object::resolve::store_member_traced_in_context(
            &runtime,
            metadata.value().clone(),
            field.to_owned(),
            value,
            None,
        ))
        .unwrap()
    };
    set_metadata(&hidden, "Hidden", Value::Bool(true));
    set_metadata(&dynamic, "SetAccess", Value::string("private"));
    let capture = crate::console::begin_capture().unwrap();
    let report = || {
        let prepared = super::report::prepare_report(&runtime, receiver.value().clone()).unwrap();
        futures::executor::block_on(prepared)
    };
    report().unwrap();
    let old = capture.finish_entries();
    assert_eq!(old.len(), 1);
    assert_eq!(
        old[0].text.as_str(),
        concat!(
            "example.DetailedObject (handle) with properties:\n",
            "    zeta: \"not the getter result\"\n    alpha: \"stored\"\n    dynamicPublic: []\n",
            "  Verified public method declarations: display\n",
            "  Superclasses: dynamicprops, handle\n",
        )
    );

    let capture = crate::console::begin_capture().unwrap();
    preflight.0.set(Some(TargetChange::Replace(handle.clone())));
    assert!(report().is_err());
    assert!(
        crate::is_handle_valid(&handle),
        "the old generation is stale, not retired"
    );
    assert!(
        capture.finish_entries().is_empty(),
        "do not publish old properties"
    );

    let capture = crate::console::begin_capture().unwrap();
    report().unwrap();
    let updated = capture.finish_entries();
    assert_eq!(updated.len(), 1);
    assert!(updated[0].text.as_str().contains("    dynamicPublic: 91"));
    assert!(updated[0].text.has_managed_backing());

    set_metadata(&dynamic, "GetObservable", Value::Bool(true));
    let capture = crate::console::begin_capture().unwrap();
    let refusal = report().unwrap_err();
    assert!(
        refusal.to_string().contains("getters or read listeners"),
        "{refusal}"
    );
    assert!(capture.finish_entries().is_empty());

    let array = Value::ObjectArray(
        runmat_value::ObjectArray::row(
            handle.class_name.as_identity().clone(),
            vec![receiver.value().clone(), peer_root.value().clone()],
        )
        .unwrap(),
    );
    let array_report = || {
        let prepared = super::report::prepare_report(&runtime, array.clone()).unwrap();
        futures::executor::block_on(prepared)
    };
    // A report over a class list reads no element's dynamic definitions or
    // getters, even while the scalar observable property above is enabled.
    let capture = crate::console::begin_capture().unwrap();
    let false_alias = Value::HandleObject(HandleRef {
        valid: false,
        ..peer.clone()
    });
    let wrong_state = super::report::prepare_report(&runtime, false_alias).unwrap();
    assert!(futures::executor::block_on(wrong_state)
        .unwrap_err()
        .to_string()
        .contains("inconsistent validity"));
    let expected = concat!(
        "1×2 example.DetailedObject (handle) array with properties:\n",
        "    zeta\n    alpha\n",
        "  Verified public method declarations: display\n",
        "  Superclasses: dynamicprops, handle\n",
    );
    array_report().unwrap();
    let entries = capture.finish_entries();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].text.as_str(), expected);
    assert!(entries[0].text.has_managed_backing());

    let capture = crate::console::begin_capture().unwrap();
    preflight.0.set(Some(TargetChange::Retire(peer.clone())));
    assert!(array_report().is_err());
    assert!(!crate::is_handle_valid(&peer));
    assert!(crate::is_handle_valid(&handle));
    assert!(
        capture.finish_entries().is_empty(),
        "retiring the second receiver invalidates the entire names-only report",
    );
    let capture = crate::console::begin_capture().unwrap();
    array_report().unwrap();
    let entries = capture.finish_entries();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].text.as_str(), expected);
    assert!(entries[0].text.has_managed_backing());
    set_metadata(&dynamic, "GetObservable", Value::Bool(false));

    let capture = crate::console::begin_capture().unwrap();
    preflight.0.set(Some(TargetChange::Retire(handle.clone())));
    assert!(report().is_err());
    assert!(!crate::is_handle_valid(&handle));
    assert!(runmat_gc::gc_read_value(&handle.target)
        .unwrap()
        .is_retired());
    assert!(
        capture.finish_entries().is_empty(),
        "retirement publishes no stale report"
    );

    let capture = crate::console::begin_capture().unwrap();
    report().unwrap();
    array_report().unwrap();
    let entries = capture.finish_entries();
    assert_eq!(entries.len(), 2);
    assert_eq!(
        entries[0].text.as_str(),
        "handle to deleted example.DetailedObject\n"
    );
    assert_eq!(entries[1].text.as_str(), expected);
    assert!(entries.iter().all(|entry| entry.text.has_managed_backing()));
}

#[test]
fn selected_object_arrays_list_names_from_exact_retained_provenance() {
    // The GC heap is process-wide; hold it so a parallel test's reset
    // cannot invalidate this test's handles.
    let _gc = runmat_gc::gc_test_guard();
    let runtime = exact_fixture_runtime();
    let _scope = runtime.enter();
    let (object, _) = selected_receiver(&runtime, true, false);
    let class = object.class_name().clone();
    let first = Value::Object(object);
    let (other_product, _) = selected_receiver(&runtime, true, false);
    let array =
        runmat_value::ObjectArray::row(class.clone(), vec![first.clone(), first.clone()]).unwrap();
    let names = |value| {
        futures::executor::block_on(
            selected_object_property_section(&runtime, value)
                .unwrap()
                .unwrap(),
        )
    };
    // There is no getter invoker installed. Rendering values would fail.
    assert_eq!(
        names(Value::ObjectArray(array.clone())).unwrap(),
        ["    zeta", "    alpha"]
    );
    let empty =
        crate::execution::object_array::select(&array, std::iter::empty(), &[0, 2], Some(&runtime))
            .unwrap();
    assert_eq!(
        names(empty.value().clone()).unwrap(),
        ["    zeta", "    alpha"]
    );
    let unissued = runmat_value::ObjectArray::empty(class.clone(), vec![0, 2]).unwrap();
    assert!(names(Value::ObjectArray(unissued)).is_err());
    let mixed =
        runmat_value::ObjectArray::row(class, vec![first.clone(), Value::Object(other_product)])
            .unwrap();
    assert_eq!(
        names(Value::ObjectArray(mixed.clone()))
            .unwrap_err()
            .identifier(),
        Some("RunMat:details:DisplayUnavailable")
    );
    let empty_mixed =
        crate::execution::object_array::select(&mixed, std::iter::empty(), &[0, 2], Some(&runtime))
            .unwrap();
    assert_eq!(
        names(empty_mixed.value().clone()).unwrap_err().identifier(),
        Some("RunMat:details:DisplayUnavailable")
    );
    let cell = Value::Cell(runmat_value::CellArray::new(vec![first], 1, 1).unwrap());
    let structure = Value::Struct(runmat_value::StructValue::new());
    for ordinary in [cell, structure] {
        assert!(selected_object_property_section(&runtime, ordinary)
            .unwrap()
            .is_none());
    }

    let selected_capture = crate::console::begin_capture().unwrap();
    let report = super::report::prepare_report(&runtime, Value::ObjectArray(array)).unwrap();
    let rejected = super::report::prepare_report(&runtime, Value::ObjectArray(mixed)).unwrap();
    let ordinary = Value::Cell(runmat_value::CellArray::new(vec![Value::Num(7.0)], 1, 1).unwrap());
    let ordinary_text = super::super::format_for_display(&ordinary).join("\n") + "\n";
    let ordinary_report = super::report::prepare_report(&runtime, ordinary).unwrap();
    let expression = Value::Symbolic(runmat_value::SymbolicExpr::variable("x"));
    let expression_report = super::report::prepare_report(&runtime, expression).unwrap();
    let function = Value::FunctionHandle("sin".into());
    let function_report = super::report::prepare_report(&runtime, function).unwrap();
    let exception = Value::MException(crate::runtime_error::exception_from_error(
        crate::build_runtime_error("défaut")
            .with_identifier("RunMat:DetailsFixture")
            .with_call_frames(vec![crate::CallFrame {
                function: "worker".into(),
                source_id: None,
                span: None,
                source_owner: None,
                diagnostic_source: Some(crate::CallFrameDiagnosticSource::detached(
                    "worker.m".into(),
                    5,
                    1,
                )),
            }])
            .build(),
    ));
    let mut exception_lines = vec!["MException with properties:".to_string()];
    for property in ["identifier", "message", "cause", "stack"] {
        let member = futures::executor::block_on(crate::object::resolve::load_member_with_context(
            Some(&runtime),
            exception.clone(),
            property.into(),
            false,
            None,
        ))
        .unwrap();
        super::append_member_lines(&mut exception_lines, property, member.value());
    }
    let exception_report = super::report::prepare_report(&runtime, exception).unwrap();
    let request = runmat_execution::PoolRequest::automatic();
    let pool = runtime.execution().ensure_pool(request.clone()).unwrap();
    let pool_value = Value::Pool(pool.handle.clone());
    let mut pool_lines = vec!["parallel.Pool with supported properties:".to_string()];
    for (property, expected) in [
        ("Connected", Value::Bool(true)),
        ("NumWorkers", Value::Num(1.0)),
    ] {
        let member = futures::executor::block_on(crate::object::resolve::load_member_with_context(
            Some(&runtime),
            pool_value.clone(),
            property.into(),
            false,
            None,
        ))
        .unwrap();
        assert_eq!(member.value(), &expected);
        super::append_member_lines(&mut pool_lines, property, member.value());
    }
    let pool_report = super::report::prepare_report(&runtime, pool_value.clone()).unwrap();
    let stale_pool_report = super::report::prepare_report(&runtime, pool_value.clone()).unwrap();
    let future = runtime
        .execution()
        .create_future(crate::execution::DeferredCall {
            spawn_safety: runmat_types::SpawnSafetyFact::RequiresIsolation,
            invocation: crate::execution::DeferredInvocation::callable(
                crate::call::descriptor::CallableDescriptor::resolved(
                    runmat_types::CallableIdentity::Builtin(runmat_types::BuiltinId(
                        "zeros".into(),
                    )),
                    Vec::new(),
                    1,
                    runmat_types::CallableFallbackPolicy::None,
                    crate::call::descriptor::CallableCallKind::Direct,
                ),
            ),
            retry: runmat_execution::RetryPolicy::Never,
            program_revision: None,
            environment: Default::default(),
            console: None,
            capabilities: Default::default(),
            program: crate::execution::DeferredProgram::Local,
        })
        .unwrap();
    let task = runtime.execution().spawn(&future).unwrap();
    let before_report = runtime.execution().inspect_task(&task).unwrap();
    let future_value = crate::parallel::future::wrap_task(task.clone());
    let mut future_lines = vec!["parallel.FevalFuture with supported properties:".to_string()];
    for (property, expected) in [
        ("NumOutputArguments", Value::Num(1.0)),
        ("State", Value::string("queued")),
        ("Read", Value::Bool(false)),
    ] {
        let member = futures::executor::block_on(crate::object::resolve::load_member_with_context(
            Some(&runtime),
            future_value.clone(),
            property.into(),
            false,
            None,
        ))
        .unwrap();
        assert_eq!(member.value(), &expected);
        super::append_member_lines(&mut future_lines, property, member.value());
    }
    let future_report = super::report::prepare_report(&runtime, future_value.clone()).unwrap();
    let mut obsolete_task = task.clone();
    obsolete_task.generation += 1;
    let obsolete_report =
        super::report::prepare_report(&runtime, crate::parallel::future::wrap_task(obsolete_task))
            .unwrap();
    {
        let unrelated = exact_fixture_runtime();
        unrelated.execution().ensure_pool(request.clone()).unwrap();
        let _other = unrelated.enter();
        let other_capture = crate::console::begin_capture().unwrap();
        futures::executor::block_on(report).unwrap();
        assert!(futures::executor::block_on(rejected).is_err());
        futures::executor::block_on(ordinary_report).unwrap();
        futures::executor::block_on(expression_report).unwrap();
        futures::executor::block_on(function_report).unwrap();
        futures::executor::block_on(exception_report).unwrap();
        futures::executor::block_on(pool_report).unwrap();
        futures::executor::block_on(future_report).unwrap();
        for handle in [pool_value, future_value] {
            let foreign = super::report::prepare_report(&unrelated, handle).unwrap();
            assert_eq!(
                futures::executor::block_on(foreign)
                    .unwrap_err()
                    .identifier(),
                Some("RunMat:parallel:ExecutionService")
            );
        }
        assert!(other_capture.finish_entries().is_empty());
    }
    assert_eq!(
        runtime.execution().inspect_task(&task).unwrap(),
        before_report
    );
    assert_eq!(
        futures::executor::block_on(obsolete_report)
            .unwrap_err()
            .identifier(),
        Some("RunMat:parallel:ExecutionService")
    );
    runtime.execution().close_pool(&pool.handle).unwrap();
    let replacement = runtime.execution().ensure_pool(request).unwrap();
    assert_ne!(pool.handle, replacement.handle);
    let rejected = futures::executor::block_on(stale_pool_report).unwrap_err();
    assert_eq!(
        rejected.identifier(),
        Some("RunMat:parallel:ExecutionService")
    );
    let captured = selected_capture.finish_entries();
    assert_eq!(captured.len(), 7, "rejected reports have no partial output");
    assert_eq!(captured[0].stream, crate::console::ConsoleStream::Stdout);
    assert_eq!(
        captured[0].text,
        concat!(
            "1×2 example.DetailedObject array with properties:\n    zeta\n    alpha\n",
            "  Verified public method declarations: display\n"
        )
    );
    assert_eq!(captured[1].text.as_str(), ordinary_text);
    assert_eq!(captured[2].text.as_str(), "x\n");
    assert_eq!(captured[3].text.as_str(), "@sin\n");
    assert_eq!(captured[4].text.as_str(), exception_lines.join("\n") + "\n");
    assert!(!captured[4]
        .text
        .as_str()
        .contains("internal exception payload"));
    assert_eq!(captured[5].text.as_str(), pool_lines.join("\n") + "\n");
    assert_eq!(captured[6].text.as_str(), future_lines.join("\n") + "\n");
    assert!(!captured[6].text.as_str().contains(&task.id.to_string()));

    crate::builtins::common::test_support::with_test_provider(|provider| {
        use runmat_accelerate_api::{
            GpuHandleProvenance, GpuTensorStorage, HostNumericDataView, HostNumericTensorView,
        };

        let handle = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::F32(&[7.0, 8.0]),
                shape: &[1, 2],
                storage: GpuTensorStorage::Real,
            })
            .unwrap();
        let explicit = handle
            .with_provenance(GpuHandleProvenance::Explicit)
            .unwrap();
        let (managed, _) = crate::builtins::io::disp::tests::managed_display_context(16_384);
        for runtime in [&runtime, &managed] {
            let _scope = runtime.enter();
            let capture = crate::console::begin_capture().unwrap();
            for handle in [&handle, &explicit] {
                let report =
                    super::report::prepare_report(runtime, Value::GpuTensor(handle.clone()))
                        .unwrap();
                futures::executor::block_on(report).unwrap();
            }
            let entries = capture.finish_entries();
            assert_eq!(entries.len(), 2);
            assert_eq!(entries[0].text.as_str(), "1×2 single\n");
            assert_eq!(entries[1].text.as_str(), "1×2 gpuArray\n");
        }
    });
}

/// Listener, class reference, bare future and task, distributed array,
/// Composite and foreign values each report through their property owner
/// and never through `Value::Display` (raw addresses and service IDs).
#[test]
fn details_reports_service_and_reference_values_through_their_owners() {
    // The GC heap is process-wide; hold it so a parallel test's reset
    // cannot invalidate this test's handles.
    let _gc = runmat_gc::gc_test_guard();
    use runmat_execution::{
        CompositeHandle, CompositeId, DistributedObjectId, DistributedValueHandle, GangHandle,
        GangId,
    };
    use runmat_types::{
        DistributedOwner, DistributedValueId, DistributionScheme, LabCount, NumericClass,
        NumericDomain, NumericFact, ParallelRegionId, ProgramFunctionId, RegionId, ValueFact,
        ValueKindFact,
    };
    let runtime = exact_fixture_runtime();
    let pool = runtime
        .execution()
        .ensure_pool(runmat_execution::PoolRequest::automatic())
        .unwrap();
    let future = runtime
        .execution()
        .create_future(crate::execution::DeferredCall {
            spawn_safety: runmat_types::SpawnSafetyFact::RequiresIsolation,
            invocation: crate::execution::DeferredInvocation::callable(
                crate::call::descriptor::CallableDescriptor::resolved(
                    runmat_types::CallableIdentity::Builtin(runmat_types::BuiltinId(
                        "zeros".into(),
                    )),
                    Vec::new(),
                    1,
                    runmat_types::CallableFallbackPolicy::None,
                    crate::call::descriptor::CallableCallKind::Direct,
                ),
            ),
            retry: runmat_execution::RetryPolicy::Never,
            program_revision: None,
            environment: Default::default(),
            console: None,
            capabilities: Default::default(),
            program: crate::execution::DeferredProgram::Local,
        })
        .unwrap();
    let task = runtime.execution().spawn(&future).unwrap();
    let target = runmat_gc::gc_allocate(Value::Num(4.0)).unwrap();
    let callback = runmat_gc::gc_allocate(Value::FunctionHandle("disp".into())).unwrap();
    let listener = runmat_value::Listener {
        lifetime: None,
        id: 3,
        target,
        target_class_name: "pkg.Source".into(),
        event_name: "Changed".into(),
        callback,
        enabled: true,
        valid: true,
    };
    let deleted = runmat_value::Listener {
        valid: false,
        ..listener.clone()
    };
    let numeric = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    }));
    let owner = ParallelRegionId(RegionId {
        function: ProgramFunctionId(9),
        ordinal: 1,
    });
    let distributed = Value::Distributed(
        Box::new(DistributedValueHandle {
            id: DistributedObjectId::derive(&[b"details-distributed"]),
            contract: DistributedValueId {
                function: ProgramFunctionId(9),
                ordinal: 2,
            },
            owner: DistributedOwner::Region(owner),
            scope_id: pool.handle.scope_id,
            generation: 1,
            pool: pool.handle.clone(),
            partition_count: LabCount(2),
            value: numeric.clone(),
            global_shape: vec![6, 1],
            scheme: DistributionScheme::Replicated,
            materializable: true,
        })
        .into(),
    );
    let composite = Value::Composite(
        Box::new(CompositeHandle {
            id: CompositeId::derive(&[b"details-composite"]),
            owner_region: owner,
            scope_id: pool.handle.scope_id,
            generation: 1,
            gang: GangHandle {
                id: GangId::derive(&[b"details-gang"]),
                scope_id: pool.handle.scope_id,
                generation: 1,
                pool: pool.handle.clone(),
                labs: LabCount(3),
            },
            value: numeric,
        })
        .into(),
    );
    let foreign = Value::Foreign(runmat_value::ForeignRef::detached(
        runmat_value::ForeignResourceKey {
            host_identity: "details-host".into(),
            handle: 5,
            generation: 1,
        },
        runmat_value::ForeignTypeIdentity {
            family: "python".into(),
            name: "collections.OrderedDict".into(),
            version: 1,
        },
        runmat_value::ForeignOwnership::Shared,
        runmat_value::ForeignAffinity::OriginProcess,
        runmat_value::ForeignLifetime::Session,
    ));
    let class_ref = Value::ClassRef("pkg.Point".into());
    let cases: Vec<(Value, Vec<&str>)> = vec![
        (
            Value::Listener(listener),
            vec![
                "event.listener with properties:",
                "Source",
                "EventName",
                "Changed",
                "Callback",
                "Enabled",
                "Recursive",
            ],
        ),
        (
            Value::Listener(deleted),
            vec!["handle to deleted event.listener"],
        ),
        (
            class_ref,
            vec![
                "meta.class with supported properties:",
                "Name",
                "'pkg.Point'",
                "HandleCompatible",
            ],
        ),
        (
            Value::Future(future.into()),
            vec![
                "parallel.Future with supported properties:",
                "NumOutputArguments",
                "State",
                "Read",
            ],
        ),
        (
            Value::Task(task.into()),
            vec![
                "parallel.Task with supported properties:",
                "State",
                "queued",
            ],
        ),
        (
            distributed,
            vec![
                "distributed array with supported properties:",
                "NumPartitions",
                "2",
            ],
        ),
        (
            composite,
            vec!["Composite with supported properties:", "Length", "3"],
        ),
        (
            foreign,
            vec![
                "collections.OrderedDict with supported properties:",
                "Family",
                "python",
                "Type",
            ],
        ),
    ];
    let _scope = runtime.enter();
    for (value, expected) in cases {
        let capture = crate::console::begin_capture().unwrap();
        let report = super::report::prepare_report(&runtime, value).unwrap();
        futures::executor::block_on(report).unwrap();
        let text: String = capture
            .finish_entries()
            .iter()
            .map(|entry| entry.text.as_str().to_owned())
            .collect();
        for part in expected {
            assert!(text.contains(part), "{part:?} missing from {text:?}");
        }
        assert!(!text.contains("0x") && !text.contains('<'), "{text}");
    }
    // An output list reports its only value; any other length is a call
    // with the wrong number of inputs.
    let capture = crate::console::begin_capture().unwrap();
    let single = Value::output_list(vec![Value::Num(17.0)]);
    let report = super::report::prepare_report(&runtime, single).unwrap();
    futures::executor::block_on(report).unwrap();
    let text: String = capture
        .finish_entries()
        .iter()
        .map(|entry| entry.text.as_str().to_owned())
        .collect();
    assert!(text.contains("17"), "{text:?}");
    for (values, identifier, message) in [
        (
            Vec::new(),
            "RunMat:details:NotEnoughInputs",
            "Not enough input arguments.",
        ),
        (
            vec![Value::Num(1.0), Value::Num(2.0)],
            "RunMat:details:TooManyInputs",
            "Too many input arguments.",
        ),
    ] {
        let Err(error) = super::report::prepare_report(&runtime, Value::output_list(values)) else {
            panic!("{identifier} expected");
        };
        assert_eq!(error.identifier(), Some(identifier));
        assert!(error.to_string().contains(message), "{error}");
    }
    runtime.execution().close_pool(&pool.handle).unwrap();
}
