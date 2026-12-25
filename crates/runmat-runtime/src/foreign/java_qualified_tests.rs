use super::is_java_qualified_candidate;

#[test]
fn accepts_custom_java_packages_without_claiming_native_namespaces() {
    assert!(is_java_qualified_candidate("fixture.dynamic.Value.create"));
    assert!(is_java_qualified_candidate("fixture.dynamic.value.create"));
    assert!(is_java_qualified_candidate("java.util.ArrayList"));
    assert!(is_java_qualified_candidate("unresolvedObject.verifyEqual"));
    assert!(!is_java_qualified_candidate("plain_name"));
    assert!(!is_java_qualified_candidate("clib.fixture.call"));
    assert!(!is_java_qualified_candidate("clibgen.buildInterface"));
}
