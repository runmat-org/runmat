use super::*;

#[test]
fn registers_testing_inheritance_and_qualification_methods() {
    ensure_testing_classes();
    let runner = runmat_types::standard::UNIT_TEST_RUNNER.owned();
    assert!(crate::class_registry::is_class_sealed(&runner));
    let definition = crate::class_registry::get_class(&runner).unwrap();
    assert!(definition.methods[&runmat_types::MethodName::from("withNoPlugins")].is_static);
    assert!(!definition.methods[&runmat_types::MethodName::from("run")].is_static);
    assert_eq!(
        definition.properties[&runmat_types::MemberName::from("ArtifactsRootFolder")].set_access,
        MemberAccess::Public
    );
    assert!(crate::class_registry::is_class_or_subclass(
        &FUNCTION_TEST_CASE_CLASS.owned(),
        &TEST_CASE_CLASS.owned()
    ));
    assert!(crate::class_registry::is_class_or_subclass(
        &TEST_CASE_CLASS.owned(),
        &runmat_types::standard::HANDLE.owned()
    ));
    assert!(crate::class_registry::lookup_method(
        &TEST_CASE_CLASS.owned(),
        &runmat_types::MethodName::from("verifyEqual"),
    )
    .is_some());
}
