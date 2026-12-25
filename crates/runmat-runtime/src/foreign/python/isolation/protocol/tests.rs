use super::*;

#[test]
fn frozen_v1_nested_output_list_is_not_a_v2_wire_value() {
    assert_eq!(PYTHON_HOST_SCHEMA_V1, 1);
    assert_eq!(PYTHON_HOST_SCHEMA_VERSION, 2);
    let frozen = r#"{"kind":"output_list","value":[]}"#;
    let current = runmat_process_host::ipc::HostHandshake::new(
        PYTHON_HOST_PROTOCOL,
        PYTHON_HOST_SCHEMA_VERSION,
        PYTHON_HOST_MAX_MESSAGE_BYTES,
    );
    let stale = runmat_process_host::ipc::HostHandshake::new(
        PYTHON_HOST_PROTOCOL,
        PYTHON_HOST_SCHEMA_V1,
        PYTHON_HOST_MAX_MESSAGE_BYTES,
    );
    assert!(runmat_process_host::ipc::negotiate_handshake(&current, &stale).is_err());
    assert!(serde_json::from_str::<PythonWireValue>(frozen).is_err());
}

#[test]
fn top_level_output_vectors_are_bounded() {
    let result = PythonInvocationResult {
        request_id: 1,
        outcome: Ok(vec![
            PythonWireValue::Callback { id: 1 };
            PYTHON_HOST_MAX_OUTPUTS + 1
        ]),
    };
    assert!(result.validate().is_err());
}

#[test]
fn current_top_level_output_vectors_preserve_zero_one_and_many_values() {
    for count in [0, 1, 3] {
        let result = PythonInvocationResult {
            request_id: 1,
            outcome: Ok((1..=count)
                .map(|id| PythonWireValue::Callback { id })
                .collect()),
        };
        result.validate().expect("valid output vector");
        let encoded = serde_json::to_vec(&result).expect("encode output vector");
        let decoded: PythonInvocationResult =
            serde_json::from_slice(&encoded).expect("decode output vector");
        assert_eq!(decoded, result);
    }
}

#[test]
fn shutdown_error_keeps_request_identity_and_typed_wire_cause() {
    let result = PythonHostMessage::Shutdown(PythonShutdownResult {
        request_id: 17,
        outcome: Err(PythonWireError {
            identifier: "RunMat:onCleanup:CallbackFailed".into(),
            message: "cleanup failed".into(),
            python: None,
        }),
    });
    result.validate().expect("valid failed shutdown envelope");
    let encoded = serde_json::to_vec(&result).expect("encode failed shutdown");
    let decoded: PythonHostMessage = serde_json::from_slice(&encoded).expect("decode shutdown");
    assert_eq!(decoded, result);
}
