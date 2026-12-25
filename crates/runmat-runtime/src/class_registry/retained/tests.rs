use super::*;

#[test]
fn retained_values_include_class_defaults_and_published_statics() {
    let mut state = RuntimeClassState::default();
    state.classes.clear();
    let property = RuntimeProperty {
        display: None,
        name: "payload".into(),
        is_static: false,
        is_constant: false,
        is_dependent: false,
        get_access: MemberAccess::Public,
        set_access: MemberAccess::Public,
        default_value: Some(Value::String("default".into())),
    };
    let class = RuntimeClass {
        display: None,
        events: Default::default(),
        name: "RetainedRoots".into(),
        parent: super::super::DirectSuperclasses::default(),
        properties: [(property.name.clone(), property)].into(),
        methods: HashMap::new(),
    };
    state.classes.insert(class.name.clone(), class);
    state.static_values.insert(
        ("RetainedRoots".into(), "static".into()),
        Value::String("static".into()),
    );
    let mut values = Vec::new();
    visit_state(&state, &mut |value| values.push(value.clone()));
    assert_eq!(
        values,
        vec![
            Value::String("static".into()),
            Value::String("default".into())
        ]
    );
}

#[test]
fn registry_borrow_conflict_is_unavailable_not_empty() {
    FALLBACK_STATE.with(|state| {
        let _borrow = state.borrow_mut();
        assert!(visit_values(&mut |_| panic!("borrowed registry is unavailable")).is_none());
    });
}
