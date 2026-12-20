use super::*;

#[test]
fn capability_failure_has_stable_identifier_and_payload() {
    let error = RuntimeCapabilityError::new(RuntimeCapability::Foreign, "invoke JNI callback");
    let json = serde_json::to_string(&error).expect("serialize capability error");
    assert_eq!(
        json,
        r#"{"capability":"foreign","operation":"invoke JNI callback"}"#
    );
    let runtime = error.into_runtime_error();
    assert_eq!(
        runtime.identifier(),
        Some(RuntimeCapabilityError::IDENTIFIER)
    );
    assert!(runtime.to_string().contains("foreign"));
}
