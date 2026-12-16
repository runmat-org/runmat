use super::*;

#[test]
fn filters_helpers_and_attaches_conventional_fixtures() {
    let runtime = crate::context::RuntimeContext::with_frozen_environment(
        std::rc::Rc::new(crate::execution::RuntimeExecutionService::new()),
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        vec![("PWD".into(), "/not-the-selected-source".into())],
    )
    .expect("isolated environment");
    let _runtime = runtime.enter();
    let source = crate::source_context::lease_source_context_in_context(
        &runtime,
        "metadataSuite.m",
        Some(std::sync::Arc::from("/frozen/metadataSuite.m")),
        "function tests = metadataSuite()\ntests = functiontests(localfunctions);\nend\n",
    )
    .expect("source record, without opening a file");
    let _source = crate::source_context::replace_current_source_id_in_context(
        &runtime,
        Some(source.source_id()),
    );
    let handles = [
        ("setup", 1),
        ("testFirst", 2),
        ("helper", 3),
        ("testSecond", 4),
        ("teardown", 5),
    ]
    .into_iter()
    .map(|(name, function)| {
        Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(
            runmat_value::BoundFunctionHandleData {
                name: name.into(),
                function,
                authority: runmat_value::BoundFunctionAuthority::unavailable(function),
                source_role: runmat_types::FunctionSourceRole::Unknown,
                source_file: None,
            },
        ))
    })
    .collect();
    let input = Value::Cell(CellArray::new(handles, 1, 5).unwrap());
    let value = functiontests_builtin(Some(runtime.clone()), input).unwrap();
    let Value::ObjectArray(array) = value.value() else {
        panic!("expected suite object array");
    };
    assert!(array.class_name().is(crate::testing::TEST_SUITE_CLASS));
    assert_eq!(array.shape(), &[1, 2]);
    for value in array.data() {
        let Value::Object(object) = value else {
            panic!("expected suite object");
        };
        assert!(object.property("__runmat_fixture_setup").is_some());
        assert!(object.property("__runmat_fixture_teardown").is_some());
        let Value::String(runmat_value::StringElement::Text(procedure)) =
            object.property("ProcedureName").unwrap()
        else {
            panic!("procedure name");
        };
        assert_eq!(
            object.property("Name"),
            Some(&Value::string(format!("metadataSuite/{procedure}")))
        );
        assert_eq!(
            object.property("TestFile"),
            Some(&Value::string("/frozen/metadataSuite.m"))
        );
    }
}
