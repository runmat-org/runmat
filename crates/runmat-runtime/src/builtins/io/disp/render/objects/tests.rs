use super::*;
use crate::user_functions::test_support::{exact_fixture_runtime, rooted_single_value_sequence};
use runmat_types::{
    ClassIdentity, ClassMethodOwner, ClassMethodRole, DisplayAttributeFacts, EventAccess,
    EventAttributes, EventDeclaration, MemberName, PropertyDisplayFacts,
};
use runmat_value::{
    BoundFunctionBinding, FunctionDefinitionOwner, LocalExport, ObjectInstance,
    SelectedObjectClassFacts, SelectedReceiverClassDeclaration, SelectedReceiverConstructorDisplay,
    SelectedReceiverDeclarationSeal, SelectedReceiverDeclarations,
    SelectedReceiverMethodDeclaration, SelectedReceiverPropertyDeclaration,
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
    selected_receiver_with_ancestry(runtime, known_visibility, is_handle, false, false)
}

fn selected_receiver_with_ancestry(
    runtime: &RuntimeContext,
    known_visibility: bool,
    is_handle: bool,
    inherited: bool,
    static_constant: bool,
) -> (ObjectInstance, BoundFunctionBinding) {
    let class = ClassIdentity::new("example.DetailedObject").unwrap();
    let ancestor = ClassIdentity::new("example.DisplayBase").unwrap();
    let hidden_ancestor = ClassIdentity::new("example.HiddenDisplayBase").unwrap();
    let fields = [
        ("zeta", MemberAccess::Public, true, Some(false)),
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
                        display: Some(PropertyDisplayFacts {
                            declaration_index,
                            is_hidden,
                            is_abstract: Some(false),
                        }),
                        is_static: false,
                        is_constant: false,
                        is_dependent,
                        get_access,
                        set_access: MemberAccess::Private,
                    },
                )
            },
        )
        .collect::<HashMap<_, _>>();
    if static_constant {
        let declaration_index = properties.len();
        properties.insert(
            MemberName::from("sharedConstant"),
            SelectedReceiverPropertyDeclaration {
                display: Some(PropertyDisplayFacts {
                    declaration_index,
                    is_hidden: Some(false),
                    is_abstract: Some(false),
                }),
                is_static: true,
                is_constant: true,
                is_dependent: false,
                get_access: MemberAccess::Public,
                set_access: MemberAccess::Private,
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
    for (index, (name, display)) in [
        ("get.zeta", Some(ORDINARY)),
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
        .find(|(owner, _)| owner.method.display_name() == "get.zeta")
        .unwrap()
        .1
        .clone()
        .unwrap();
    let builtin_parent = is_handle.then(|| runmat_types::standard::HANDLE.owned());
    let mut classes = HashMap::from([(
        class.clone(),
        SelectedReceiverClassDeclaration {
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
                is_sealed: false,
                display: Some(DisplayAttributeFacts {
                    is_hidden: Some(true),
                    ..ORDINARY
                }),
                constructor: SelectedReceiverConstructorDisplay::Absent,
                direct_superclasses: builtin_parent.into_iter().collect(),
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
    let runtime = exact_fixture_runtime();
    let _scope = runtime.enter();
    let (object, getter) = selected_receiver_with_ancestry(&runtime, true, true, true, false);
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
            "1x2 example.DetailedObject (handle) array with properties:\n",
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
            "    alpha: \"stored\"\n",
            "    zeta: \"inherited\"\n",
            "    zDynamic: \"zDynamic\"\n",
            "    aDynamic: \"aDynamic\"\n",
            "  Verified public method declarations: DetailedObject, assemble, display\n",
            "  Verified public event declarations: DetailChanged, InheritedChanged\n",
            "  Superclasses: example.DisplayBase, handle\n"
        )
    );
}

#[test]
fn selected_object_report_uses_exact_superclass_visibility_and_names_only_constants() {
    let runtime = exact_fixture_runtime();
    let _scope = runtime.enter();
    let (object, _) = selected_receiver_with_ancestry(&runtime, true, false, true, true);
    let class = object.class_name().clone();
    let value = Value::Object(object);
    let (unknown_ancestor, _) =
        selected_receiver_with_ancestry(&runtime, false, false, true, false);
    let report = |value| {
        futures::executor::block_on(super::report::prepare_report(&runtime, value).unwrap())
    };
    let capture = crate::console::begin_capture().unwrap();
    report(Value::ObjectArray(
        runmat_value::ObjectArray::row(class, vec![value.clone(), value.clone()]).unwrap(),
    ))
    .unwrap();
    let error = report(value).unwrap_err();
    assert!(error.to_string().contains("issuing value owner"), "{error}");
    let error = report(Value::Object(unknown_ancestor)).unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:ClassDisplayMetadataUnavailable")
    );
    assert!(
        error.to_string().contains("superclass display visibility"),
        "{error}"
    );
    let entries = capture.finish_entries();
    assert_eq!(entries.len(), 1, "unknown or missing facts do not publish");
    assert_eq!(
        entries[0].text.as_str(),
        concat!(
            "1x2 example.DetailedObject array with properties:\n",
            "    alpha\n    sharedConstant\n    zeta\n",
            "  Verified public method declarations: DetailedObject, assemble, display\n",
            "  Superclasses: example.DisplayBase\n"
        )
    );
}

#[test]
fn selected_object_property_section_uses_exact_getter_without_overloads() {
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
    assert_eq!(lines, ["    zeta: \"computed\"", "    alpha: \"stored\""]);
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
        assert_eq!(entries.len(), 2);
        for entry in entries {
            assert_eq!(
                entry.text.as_str(),
                "handle to deleted example.DetailedObject\n"
            );
        }
        assert_eq!(calls.get(), 3);
    }
}

#[test]
fn selected_object_property_section_refuses_unknown_or_managed_layout_before_getters() {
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
    let error = selected_object_property_section(&managed, Value::Object(object))
        .err()
        .expect("finite workspace must refuse at preparation");
    assert_eq!(
        error.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence")
    );
    let report_error = super::report::prepare_report(&managed, Value::Num(8.0))
        .err()
        .expect("the report must refuse before planning a console entry");
    assert_eq!(report_error.identifier(), error.identifier());
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn selected_object_arrays_list_names_from_exact_retained_provenance() {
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
    {
        let unrelated = exact_fixture_runtime();
        let _other = unrelated.enter();
        let other_capture = crate::console::begin_capture().unwrap();
        futures::executor::block_on(report).unwrap();
        assert!(futures::executor::block_on(rejected).is_err());
        futures::executor::block_on(ordinary_report).unwrap();
        futures::executor::block_on(expression_report).unwrap();
        futures::executor::block_on(function_report).unwrap();
        assert!(other_capture.finish_entries().is_empty());
    }
    let captured = selected_capture.finish_entries();
    assert_eq!(
        captured.len(),
        4,
        "the rejected report has no partial output"
    );
    assert_eq!(captured[0].stream, crate::console::ConsoleStream::Stdout);
    assert_eq!(
        captured[0].text,
        concat!(
            "1x2 example.DetailedObject array with properties:\n    zeta\n    alpha\n",
            "  Verified public method declarations: display\n"
        )
    );
    assert_eq!(captured[1].text.as_str(), ordinary_text);
    assert_eq!(captured[2].text.as_str(), "x\n");
    assert_eq!(captured[3].text.as_str(), "@sin\n");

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
        let capture = crate::console::begin_capture().unwrap();
        for handle in [handle, explicit] {
            let report = super::report::prepare_report(&runtime, Value::GpuTensor(handle)).unwrap();
            futures::executor::block_on(report).unwrap();
        }
        let entries = capture.finish_entries();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].text.as_str(), "1x2 single\n");
        assert_eq!(entries[1].text.as_str(), "1x2 gpuArray\n");
    });
}
