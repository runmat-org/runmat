use super::*;

#[test]
fn builtin_enumerations_are_registered_in_each_runtime_session() {
    for _ in 0..2 {
        let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let _activation = runtime.enter();
        for (class, member_name) in [
            (INDEXING_CONTEXT_CLASS, INDEXING_CONTEXT_STATEMENT),
            (LEGACY_INDEXING_CONTEXT_CLASS, INDEXING_CONTEXT_STATEMENT),
            (runmat_types::standard::ON_OFF_SWITCH, "on"),
            (runmat_types::standard::ON_OFF_SWITCH, "off"),
        ] {
            let reference = block_on(crate::builtins::introspection::classref::classref_builtin(
                class.to_string(),
            ))
            .expect("class reference");
            let Value::ClassRef(identity) = reference else {
                panic!("classref must return a class identity");
            };
            assert_eq!(identity.as_identity(), &class);
            let member = crate::object::resolve::load_static_member(
                identity.as_identity(),
                member_name,
                None,
            )
            .expect("session-local enum member");
            if class == runmat_types::standard::ON_OFF_SWITCH {
                assert_eq!(
                    block_on(crate::condition::logical_truth_from_value(&member, "test")).unwrap(),
                    member_name == "on"
                );
            }
            let Value::Object(value) = member else {
                panic!("enum member must retain its class identity");
            };
            assert_eq!(value.class_name(), &identity);
            assert_eq!(
                value.property(ENUM_MEMBER_PROPERTY),
                Some(&Value::String(member_name.to_owned().into()))
            );
        }
    }
}
