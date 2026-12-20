use super::*;
use runmat_types::{standard, EventAccess, EventAttributes};
use runmat_value::Value;

fn event(name: &str, listen_access: EventAccess) -> EventDeclaration {
    EventDeclaration {
        name: MemberName::from(name),
        attributes: EventAttributes {
            listen_access,
            ..EventAttributes::default()
        },
        declared_attributes: Vec::new(),
        span: Default::default(),
    }
}

#[test]
fn admission_resolves_inherited_events_and_rechecks_republication() {
    let parent = ClassIdentity::from("RuntimeEventAdmissionParentTest");
    let child = ClassIdentity::from("RuntimeEventAdmissionChildTest");
    let mut parent_events = std::collections::HashMap::new();
    parent_events.insert(
        MemberName::from("Changed"),
        event("Changed", EventAccess::Public),
    );
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        name: parent.clone(),
        parent: Some(standard::HANDLE.owned()),
        properties: Default::default(),
        methods: Default::default(),
        events: parent_events,
    });
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        name: child.clone(),
        parent: Some(parent.clone()),
        properties: Default::default(),
        methods: Default::default(),
        events: Default::default(),
    });
    assert!(EventAdmission::new(&child, "Missing", EventOperation::Notify).is_err());
    let admission =
        EventAdmission::new(&child, "Changed", EventOperation::Notify).expect("inherited event");
    let target = runmat_value::HandleRef {
        class_name: child.clone().into(),
        target: runmat_gc::gc_allocate(Value::Object(runmat_value::ObjectInstance::new(child)))
            .expect("event target"),
        valid: true,
    };
    admission.recheck(&target).expect("unchanged event");
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        name: parent,
        parent: Some(standard::HANDLE.owned()),
        properties: Default::default(),
        methods: Default::default(),
        events: Default::default(),
    });
    assert!(admission.recheck(&target).is_err());
}

#[test]
fn private_listen_access_is_checked_before_registration() {
    let owner = ClassIdentity::from("RuntimeEventPrivateOwnerTest");
    let mut events = std::collections::HashMap::new();
    events.insert(
        MemberName::from("Secret"),
        event("Secret", EventAccess::Private),
    );
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        name: owner.clone(),
        parent: Some(standard::HANDLE.owned()),
        properties: Default::default(),
        methods: Default::default(),
        events,
    });
    assert!(EventAdmission::new(&owner, "Secret", EventOperation::Listen).is_err());
    let _scope = crate::dispatcher::push_class_access_context(Some(owner.clone())).unwrap();
    EventAdmission::new(&owner, "Secret", EventOperation::Listen)
        .expect("declaring class has listen access");
}
