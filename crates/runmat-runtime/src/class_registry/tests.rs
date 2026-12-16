use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_CLASS_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_class_name(prefix: &str) -> ClassIdentity {
    ClassIdentity::from(format!(
        "{prefix}_{}",
        TEST_CLASS_COUNTER.fetch_add(1, Ordering::Relaxed)
    ))
}

fn empty_class(name: ClassIdentity, parent: Option<ClassIdentity>) -> RuntimeClass {
    RuntimeClass {
        display: None,
        events: Default::default(),
        name,
        parent,
        properties: HashMap::new(),
        methods: HashMap::new(),
    }
}

fn class_with_method(name: ClassIdentity, method: &str, function: &str) -> RuntimeClass {
    let mut class = empty_class(name, None);
    let declaration = RuntimeMethod {
        display: None,
        name: method.into(),
        is_static: false,
        is_abstract: false,
        is_sealed: false,
        access: MemberAccess::Public,
        function_name: function.into(),
        implicit_class_argument: None,
        role: runmat_types::ClassMethodRole::Ordinary,
    };
    class.methods.insert(declaration.name.clone(), declaration);
    class
}

#[test]
fn builtin_class_issuance_is_session_owned_and_replacement_revokes_it() {
    use crate::context::{RuntimeContext, RuntimeContextGuard};
    use crate::execution::RuntimeExecutionService;
    use std::rc::Rc;

    const CLASS: StaticClassIdentity = StaticClassIdentity::new("ClassProductBuiltinFixture");
    let class = CLASS.owned();
    let first = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let second = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    {
        let _scope = RuntimeContextGuard::enter(first.clone());
        register_builtin_class(CLASS, empty_class(class.clone(), None));
        let issued = issue_builtin_class_in_context(&first, &class).expect("issued builtin");
        assert!(issued.is_current_in_context(&first));
        assert!(!issued.is_current_in_context(&second));

        register_class(empty_class(class.clone(), None));
        assert!(!issued.is_current_in_context(&first));
        register_builtin_class(CLASS, empty_class(class.clone(), None));
        let replacement = issue_builtin_class_in_context(&first, &class).expect("reissued");
        assert!(replacement.is_current_in_context(&first));
        assert!(!issued.is_current_in_context(&first));
        let shadow = prepare_selected_class_projection(vec![CheckedClassRegistration {
            class: empty_class(class.clone(), None),
            method_bindings: HashMap::new(),
            is_sealed: false,
            is_abstract: false,
            enumerations: Vec::new(),
        }])
        .expect("selected shadow");
        let selected = first.clone().with_selected_class_projection(shadow);
        assert!(!replacement.is_current_in_context(&selected));
        assert!(issue_builtin_class_in_context(&selected, &class).is_none());
        register_checked_class(empty_class(class.clone(), None), false, false, Vec::new())
            .expect("checked replacement");
        assert!(!replacement.is_current_in_context(&first));
    }
    assert!(issue_builtin_class_in_context(&second, &class).is_none());
}

#[test]
fn runtime_owned_methods_bind_builtin_without_capturing_same_named_user_function() {
    use crate::call::descriptor::{CallableCallKind, CallableDescriptor};
    use crate::context::{RuntimeContext, RuntimeContextGuard};
    use crate::execution::RuntimeExecutionService;
    use futures::executor::block_on;
    use std::{rc::Rc, sync::Arc};

    const CLASS: StaticClassIdentity = StaticClassIdentity::new("BuiltinMethodBindingFixture");
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let _scope = RuntimeContextGuard::enter(runtime.clone());
    let _resolver =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            matches!(name, "isnumeric" | "userOnlyBindingFixture").then_some(973)
        })))
        .unwrap();
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, _, requested| {
            assert_eq!(function, 973);
            assert_eq!(requested, 1);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(71.))
            })
        },
    )))
    .unwrap();
    let mut definition = class_with_method(CLASS.owned(), "probe", "isnumeric");
    let callback = class_with_method(CLASS.owned(), "callback", "userOnlyBindingFixture");
    definition.methods.extend(callback.methods);
    register_builtin_class(CLASS, definition.clone());
    let bound = lookup_bound_method(&CLASS.owned(), &"probe".into()).unwrap();
    assert_eq!(
        bound.callable,
        runmat_builtins::builtin_callable_identity_by_name("isnumeric").unwrap()
    );
    assert_eq!(bound.fallback, CallableFallbackPolicy::None);
    let callback = lookup_bound_method(&CLASS.owned(), &"callback".into()).unwrap();
    assert_eq!(
        callback.callable,
        CallableIdentity::BoundFunction(runmat_types::FunctionId(973)),
        "non-builtin fallback is unchanged"
    );
    let receiver = Value::Object(runmat_value::ObjectInstance::new(CLASS));
    let actual = block_on(
        crate::object::dispatch::call_object_named_method_with_outputs(
            receiver.clone(),
            "probe".into(),
            vec![],
            1,
        ),
    )
    .unwrap()
    .try_into_single()
    .unwrap();
    assert_eq!(actual.value(), &Value::Bool(false));
    // Ordinary user-name selection retains its existing precedence.
    let ordinary = CallableDescriptor::resolved(
        CallableIdentity::DynamicName(SymbolName("isnumeric".into())),
        vec![Value::Num(2.)],
        1,
        CallableFallbackPolicy::RuntimeNameResolution,
        CallableCallKind::Direct,
    );
    let actual = block_on(
        crate::call::descriptor::execute_callable_descriptor_in_context(&runtime, ordinary),
    )
    .unwrap()
    .try_into_single()
    .unwrap();
    assert_eq!(actual.value(), &Value::Num(71.));
    // A source registration deliberately restores source method resolution.
    register_class(definition);
    let actual = block_on(
        crate::object::dispatch::call_object_named_method_with_outputs(
            receiver,
            "probe".into(),
            vec![],
            1,
        ),
    )
    .unwrap()
    .try_into_single()
    .unwrap();
    assert_eq!(actual.value(), &Value::Num(71.));
}

#[test]
fn events_inherit_and_follow_republication_without_stale_membership() {
    let parent = unique_class_name("event_parent");
    let child = unique_class_name("event_child");
    let mut definition = empty_class(parent.clone(), Some(standard::HANDLE.owned()));
    let event = EventDeclaration {
        name: MemberName::from("Changed"),
        attributes: runmat_types::EventAttributes {
            is_hidden: true,
            listen_access: EventAccess::Protected,
            notify_access: EventAccess::Private,
        },
        declared_attributes: Vec::new(),
        span: Default::default(),
    };
    definition.events.insert(event.name.clone(), event.clone());
    register_class(definition);
    register_class(empty_class(child.clone(), Some(parent.clone())));
    let (found, owner) = lookup_event(&child, &MemberName::from("Changed")).unwrap();
    assert_eq!(owner, parent);
    assert_eq!(found, event);
    assert!(lookup_event(&child, &MemberName::from("Missing")).is_none());
    assert!(event_accessible_from(
        &found,
        &owner,
        Some(&child),
        EventAccessKind::Listen
    ));
    assert!(!event_accessible_from(
        &found,
        &owner,
        Some(&child),
        EventAccessKind::Notify
    ));
    assert!(event_accessible_from(
        &found,
        &owner,
        Some(&owner),
        EventAccessKind::Notify
    ));
    assert!(!event_accessible_from(
        &found,
        &owner,
        None,
        EventAccessKind::Listen
    ));
    let mut listed = found.clone();
    let admitted = unique_class_name("event_friend");
    listed.attributes.listen_access = EventAccess::Classes(vec![admitted.clone()]);
    assert!(event_accessible_from(
        &listed,
        &owner,
        Some(&admitted),
        EventAccessKind::Listen
    ));
    assert!(!event_accessible_from(
        &listed,
        &owner,
        Some(&child),
        EventAccessKind::Listen
    ));

    let before = class_registry_generation();
    register_class(empty_class(owner.clone(), Some(standard::HANDLE.owned())));
    let after = class_registry_generation();
    let (ClassRegistryRevision::Current(before), ClassRegistryRevision::Current(after)) =
        (before, after)
    else {
        panic!("ordinary class registration must advance the current registry")
    };
    assert!(after > before);
    assert!(lookup_event(&child, &MemberName::from("Changed")).is_none());
}

#[test]
fn standard_event_data_exposes_private_set_source_fields() {
    let class = get_class(&standard::EVENT_DATA.owned()).expect("standard EventData");
    assert_eq!(class.parent.names, vec![standard::HANDLE.owned()]);
    for name in ["Source", "EventName"] {
        let (property, owner) =
            lookup_property(&standard::EVENT_DATA.owned(), &MemberName::from(name)).unwrap();
        assert_eq!(owner, standard::EVENT_DATA.owned());
        assert_eq!(property.get_access, MemberAccess::Public);
        assert_eq!(property.set_access, MemberAccess::Private);
    }
}

#[test]
fn legacy_function_spelling_only_grants_an_unambiguous_typed_caller() {
    let function = format!(
        "shared_protocol_impl_{}",
        TEST_CLASS_COUNTER.fetch_add(1, Ordering::Relaxed)
    );
    let first = unique_class_name("caller_first");
    register_class(class_with_method(first.clone(), "subsref", &function));
    assert_eq!(
        caller_method_for_function(&function),
        Some((first, MethodName::from("subsref")))
    );

    let second = unique_class_name("caller_second");
    register_class(class_with_method(second, "subsref", &function));
    assert_eq!(caller_method_for_function(&function), None);
    assert_eq!(class_context_for_function(&function), None);
}

#[test]
fn primitives_and_inheritance_are_session_local_and_resolvable() {
    let uint64 = runmat_types::standard::UINT64.owned();
    let dynamicprops = ClassIdentity::from("dynamicprops");
    let handle = runmat_types::standard::HANDLE.owned();
    assert_eq!(
        lookup_method(&uint64, &runmat_types::MethodName::from("zeros"))
            .unwrap()
            .0
            .function_name,
        "zeros"
    );
    assert!(is_class_or_subclass(&dynamicprops, &handle));
    assert_eq!(superclass_chain(&dynamicprops), Some(vec![handle]));
}

#[test]
fn every_primitive_exposes_class_preserving_static_zeros_binding() {
    for name in [
        standard::DOUBLE,
        standard::SINGLE,
        standard::LOGICAL,
        standard::INT8,
        standard::INT16,
        standard::INT32,
        standard::INT64,
        standard::UINT8,
        standard::UINT16,
        standard::UINT32,
        standard::UINT64,
    ] {
        let identity = name.owned();
        let (method, owner) =
            lookup_method(&identity, &runmat_types::MethodName::from("zeros")).unwrap();
        assert_eq!(owner.display_name(), name.display_name());
        assert!(method.is_static);
        assert_eq!(method.function_name, "zeros");
        assert_eq!(
            method
                .implicit_class_argument
                .as_ref()
                .map(ClassIdentity::display_name),
            Some(name.display_name())
        );
    }
    let (gpu_zeros, owner) = lookup_method(
        &standard::GPU_ARRAY.owned(),
        &runmat_types::MethodName::from("zeros"),
    )
    .unwrap();
    assert_eq!(owner, standard::GPU_ARRAY.owned());
    assert!(gpu_zeros.is_static);
    assert_eq!(gpu_zeros.function_name, "zeros");
    assert_eq!(gpu_zeros.implicit_class_argument, Some(owner));
}

#[test]
fn superclass_chain_is_nearest_first_and_handles_missing_parents_and_cycles() {
    let grand = unique_class_name("grand");
    let parent = unique_class_name("parent");
    let child = unique_class_name("child");
    register_class(empty_class(grand.clone(), None));
    register_class(empty_class(parent.clone(), Some(grand.clone())));
    register_class(empty_class(child.clone(), Some(parent.clone())));
    assert_eq!(
        superclass_chain(&child),
        Some(vec![parent.clone(), grand.clone()])
    );
    assert_eq!(superclass_chain(&grand), Some(Vec::new()));
    assert_eq!(
        superclass_chain(&ClassIdentity::from("missing-class")),
        None
    );

    let orphan = unique_class_name("orphan");
    let missing_parent = unique_class_name("missing_parent");
    register_class(empty_class(orphan.clone(), Some(missing_parent.clone())));
    assert_eq!(superclass_chain(&orphan), Some(vec![missing_parent]));

    let first = unique_class_name("cycle_first");
    let second = unique_class_name("cycle_second");
    register_class(empty_class(first.clone(), Some(second.clone())));
    register_class(empty_class(second.clone(), Some(first.clone())));
    assert_eq!(superclass_chain(&first), Some(vec![second]));
    assert!(!is_class_or_subclass(
        &first,
        &ClassIdentity::from("missing-ancestor")
    ));
}

#[test]
fn inherited_method_and_property_lookup_terminate_on_cycles() {
    let parent = unique_class_name("lookup_parent");
    let child = unique_class_name("lookup_child");
    let mut parent_class = empty_class(parent.clone(), None);
    parent_class.methods.insert(
        "parentOnly".into(),
        RuntimeMethod {
            display: None,
            name: "parentOnly".into(),
            is_static: false,
            is_abstract: false,
            is_sealed: false,
            access: MemberAccess::Public,
            function_name: "parentOnly_impl".into(),
            implicit_class_argument: None,
            role: runmat_types::ClassMethodRole::Ordinary,
        },
    );
    parent_class.properties.insert(
        "parentFlag".into(),
        RuntimeProperty {
            display: None,
            name: "parentFlag".into(),
            is_static: false,
            is_constant: false,
            is_dependent: false,
            get_access: MemberAccess::Public,
            set_access: MemberAccess::Public,
            default_value: None,
        },
    );
    register_class(parent_class);
    register_class(empty_class(child.clone(), Some(parent.clone())));
    assert_eq!(
        lookup_method(&child, &runmat_types::MethodName::from("parentOnly"))
            .unwrap()
            .1,
        parent
    );
    assert_eq!(
        lookup_property(&child, &MemberName::from("parentFlag"))
            .unwrap()
            .0
            .name,
        MemberName::from("parentFlag")
    );

    let first = unique_class_name("lookup_cycle_first");
    let second = unique_class_name("lookup_cycle_second");
    register_class(empty_class(first.clone(), Some(second.clone())));
    register_class(empty_class(second, Some(first.clone())));
    assert!(lookup_method(&first, &runmat_types::MethodName::from("missing")).is_none());
    assert!(lookup_property(&first, &MemberName::from("missing")).is_none());
}

#[test]
fn modifiers_enumerations_and_inherited_static_values_share_one_registry_owner() {
    let parent = unique_class_name("state_parent");
    let child = unique_class_name("state_child");
    let mut parent_class = empty_class(parent.clone(), None);
    parent_class.properties.insert(
        "Count".into(),
        RuntimeProperty {
            display: None,
            name: "Count".into(),
            is_static: true,
            is_constant: false,
            is_dependent: false,
            get_access: MemberAccess::Public,
            set_access: MemberAccess::Private,
            default_value: Some(Value::Num(0.0)),
        },
    );
    register_class_with_modifiers(parent_class, true, true);
    register_class(empty_class(child.clone(), Some(parent.clone())));
    register_class_enumerations(&parent, ["Ready".to_owned(), "Done".to_owned()]);

    assert!(is_class_sealed(&parent));
    assert!(is_class_abstract(&parent));
    assert!(class_has_enumeration_member(&parent, "Ready"));
    assert!(!class_has_enumeration_member(&parent, "Missing"));
    set_static_property_value_in_owner(&child, "Count", Value::Num(7.0)).unwrap();
    assert_eq!(
        get_static_property_value(&parent, "Count"),
        Some(Value::Num(7.0))
    );
    assert_eq!(get_static_property_value(&child, "Count"), None);
    assert!(set_static_property_value_in_owner(&child, "Missing", Value::Num(1.0)).is_err());
}
