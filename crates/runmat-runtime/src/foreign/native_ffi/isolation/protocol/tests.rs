use super::*;

#[test]
fn callback_error_keeps_origin_identifier_through_wire_roundtrip() {
    let original = crate::build_runtime_error("callback control")
        .with_identifier("RunMat:NativeFFI:OriginControl")
        .build();
    let result = NativeCallbackResult {
        request_id: 1,
        callback_id: 2,
        outcome: Err(NativeWireError::from_runtime(original)),
    };
    result.validate().unwrap();
    let encoded = serde_json::to_vec(&result).unwrap();
    let decoded: NativeCallbackResult = serde_json::from_slice(&encoded).unwrap();
    let error = decoded.outcome.unwrap_err().into_runtime();
    assert_eq!(error.identifier(), Some("RunMat:NativeFFI:OriginControl"));
    assert!(error.to_string().contains("callback control"));
}

#[test]
fn protocol_rejects_zero_identities_and_oversized_batches() {
    let zero = NativeDriverMessage::Shutdown {
        request_id: 0,
        releases: Vec::new(),
    };
    assert!(zero.validate().is_err());
    let oversized = NativeDriverMessage::Shutdown {
        request_id: 1,
        releases: vec![1; NATIVE_FFI_HOST_MAX_RELEASES + 1],
    };
    assert!(oversized.validate().is_err());
}

#[test]
fn protocol_rejects_unknown_fields() {
    let encoded =
        r#"{"operation":"shutdown","payload":{"request_id":1,"releases":[],"extra":true}}"#;
    assert!(serde_json::from_str::<NativeDriverMessage>(encoded).is_err());
}

#[test]
fn frozen_v1_nested_output_list_is_not_a_v3_wire_value() {
    assert_eq!(NATIVE_FFI_HOST_SCHEMA_V1, 1);
    assert_eq!(NATIVE_FFI_HOST_SCHEMA_VERSION, 3);
    let frozen = r#"{"kind":"output_list","value":[]}"#;
    let current = runmat_process_host::ipc::HostHandshake::new(
        NATIVE_FFI_HOST_PROTOCOL,
        NATIVE_FFI_HOST_SCHEMA_VERSION,
        NATIVE_FFI_HOST_MAX_MESSAGE_BYTES,
    );
    let stale = runmat_process_host::ipc::HostHandshake::new(
        NATIVE_FFI_HOST_PROTOCOL,
        NATIVE_FFI_HOST_SCHEMA_V1,
        NATIVE_FFI_HOST_MAX_MESSAGE_BYTES,
    );
    assert!(runmat_process_host::ipc::negotiate_handshake(&current, &stale).is_err());
    let prior = runmat_process_host::ipc::HostHandshake::new(
        NATIVE_FFI_HOST_PROTOCOL,
        NATIVE_FFI_HOST_SCHEMA_V2,
        NATIVE_FFI_HOST_MAX_MESSAGE_BYTES,
    );
    assert!(runmat_process_host::ipc::negotiate_handshake(&current, &prior).is_err());
    assert!(serde_json::from_str::<NativeWireValue>(frozen).is_err());
}

#[test]
fn top_level_output_vectors_are_bounded() {
    let result = NativeInvocationResult {
        request_id: 1,
        user_state_present: false,
        outcome: Ok(vec![
            NativeWireValue::Callback { id: 1 };
            NATIVE_FFI_HOST_MAX_OUTPUTS + 1
        ]),
    };
    assert!(result.validate().is_err());
}

#[test]
fn current_top_level_output_vectors_preserve_zero_one_and_many_values() {
    for count in [0, 1, 3] {
        let result = NativeInvocationResult {
            request_id: 1,
            user_state_present: false,
            outcome: Ok((1..=count)
                .map(|id| NativeWireValue::Callback { id })
                .collect()),
        };
        result.validate().expect("valid output vector");
        let encoded = serde_json::to_vec(&result).expect("encode output vector");
        let decoded: NativeInvocationResult =
            serde_json::from_slice(&encoded).expect("decode output vector");
        assert_eq!(decoded, result);
    }
}

#[test]
fn shutdown_error_keeps_request_identity_and_typed_wire_cause() {
    let result = NativeHostMessage::Shutdown(NativeShutdownResult {
        request_id: 17,
        outcome: Err(NativeWireError {
            identifier: "RunMat:onCleanup:CallbackFailed".into(),
            message: "cleanup failed".into(),
            cause: None,
        }),
    });
    result.validate().expect("valid failed shutdown envelope");
    let encoded = serde_json::to_vec(&result).expect("encode failed shutdown");
    let decoded: NativeHostMessage = serde_json::from_slice(&encoded).expect("decode shutdown");
    assert_eq!(decoded, result);
}
