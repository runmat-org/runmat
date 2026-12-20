use super::*;
use runmat_execution::value::InlineValue;
use runmat_process_host::shared_memory::SharedMemoryKind;

#[test]
fn retired_shutdown_diagnostic_is_validated_and_old_schema_is_refused() {
    let diagnostic = MexWireError {
        identifier: "RunMat:MEX:AtExit".into(),
        message: "at-exit callback reported failure after unload".into(),
        dependency: None,
    };
    let record = HostMessage::Lifecycle(MexLifecycleResult {
        request_id: 3,
        outcome: Ok(MexLifecycleOutcome::Retired {
            diagnostic: Some(diagnostic),
        }),
    });
    let encoded = serde_json::to_vec(&record).unwrap();
    let decoded: HostMessage = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(decoded, record);
    decoded.validate().unwrap();

    let current = runmat_process_host::ipc::HostHandshake::new(
        MEX_HOST_PROTOCOL,
        MEX_HOST_SCHEMA_VERSION,
        MEX_HOST_MAX_MESSAGE_BYTES,
    );
    let old = runmat_process_host::ipc::HostHandshake::new(
        MEX_HOST_PROTOCOL,
        MEX_HOST_SCHEMA_VERSION - 1,
        MEX_HOST_MAX_MESSAGE_BYTES,
    );
    assert!(runmat_process_host::ipc::negotiate_handshake(&current, &old).is_err());
    assert!(serde_json::from_slice::<MexLifecycleOutcome>(br#""shutdown""#).is_err());
}

#[test]
fn invocation_contract_round_trips_canonically() {
    let message = DriverMessage::Invoke(MexInvocationRequest {
        request_id: 7,
        callback_ancestry_depth: 0,
        module_path: "/tmp/add.mex".into(),
        tier: MexBinaryTier::RunMatExact,
        api: Some(MexApi::R2018a),
        arguments: vec![MexValueTransfer::Inline(ValuePayload::Inline(Box::new(
            InlineValue::U64(u64::MAX),
        )))],
        requested_outputs: 1,
    });
    let bytes = serde_json::to_vec(&message).unwrap();
    let decoded: DriverMessage = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(decoded, message);
    let DriverMessage::Invoke(request) = decoded else {
        panic!("expected invocation");
    };
    request.validate().unwrap();

    let nested = MexInvocationRequest {
        callback_ancestry_depth: 63,
        ..request.clone()
    };
    let nested_wire = serde_json::to_vec(&DriverMessage::Invoke(nested.clone())).unwrap();
    let nested_decoded: DriverMessage = serde_json::from_slice(&nested_wire).unwrap();
    assert_eq!(nested_decoded, DriverMessage::Invoke(nested));
    nested_decoded.validate().unwrap();
    DriverMessage::Clear {
        request_id: 8,
        module_path: "/tmp/add.mex".into(),
        callback_ancestry_depth: 63,
    }
    .validate()
    .unwrap();

    let value =
        MexValueTransfer::Inline(ValuePayload::Inline(Box::new(InlineValue::U64(u64::MAX))));
    for operation in [
        MexCallbackOperation::GetObjectProperty {
            object: value.clone(),
            index: u64::MAX,
            name: "Value".into(),
        },
        MexCallbackOperation::SetObjectProperty {
            object: value.clone(),
            index: 3,
            name: "Value".into(),
            value,
        },
    ] {
        let callback = MexCallbackRequest {
            request_id: 7,
            callback_id: 2,
            depth: 1,
            operation,
        };
        let bytes = serde_json::to_vec(&HostMessage::Callback(callback.clone())).unwrap();
        let decoded: HostMessage = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(decoded, HostMessage::Callback(callback));
        decoded.validate().unwrap();
    }

    let cancelled = MexCallbackCancellation {
        request_id: 7,
        callback_id: 2,
    };
    let message = HostMessage::CallbackCancelled(cancelled.clone());
    let bytes = serde_json::to_vec(&message).unwrap();
    let decoded: HostMessage = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(decoded, message);
    decoded.validate().unwrap();
    assert!(MexCallbackCancellation {
        request_id: 7,
        callback_id: 0,
    }
    .validate()
    .is_err());
}

#[test]
fn protocol_rejects_unbounded_or_ambiguous_records() {
    let request = MexInvocationRequest {
        request_id: 0,
        callback_ancestry_depth: 0,
        module_path: String::new(),
        tier: MexBinaryTier::RunMatCompatibleIsolated,
        api: None,
        arguments: Vec::new(),
        requested_outputs: 0,
    };
    assert!(request.validate().is_err());

    let over_limit = MexInvocationRequest {
        request_id: 1,
        callback_ancestry_depth: MEX_HOST_MAX_CALLBACK_DEPTH + 1,
        module_path: "/tmp/a.mex".into(),
        ..request.clone()
    };
    assert!(over_limit.validate().is_err());

    let callback = MexCallbackRequest {
        request_id: 1,
        callback_id: 1,
        depth: MEX_HOST_MAX_CALLBACK_DEPTH + 1,
        operation: MexCallbackOperation::Eval {
            command: String::new(),
        },
    };
    assert!(callback.validate().is_err());

    let clear = DriverMessage::Clear {
        request_id: 0,
        module_path: "/tmp/a.mex".into(),
        callback_ancestry_depth: 0,
    };
    assert!(clear.validate().is_err());
    assert!(DriverMessage::Clear {
        request_id: 1,
        module_path: "/tmp/a.mex".into(),
        callback_ancestry_depth: MEX_HOST_MAX_CALLBACK_DEPTH + 1,
    }
    .validate()
    .is_err());

    let invalid_snapshot = MexValueTransfer::Snapshot(SharedMemoryDescriptor {
        kind: SharedMemoryKind::FileBacked,
        name: "not-a-session-nonce".into(),
        byte_length: 1,
        nonce: [0; 16],
        sha256: [0; 32],
    });
    let host = HostMessage::Invocation(MexInvocationResult {
        request_id: 1,
        outcome: Ok(MexInvocationOutput {
            outputs: vec![invalid_snapshot],
            warnings: Vec::new(),
            console: String::new(),
        }),
    });
    assert!(host.validate().is_err());
}

#[test]
fn unknown_fields_are_rejected_at_struct_boundaries() {
    let encoded = br#"{"request_id":1,"module_path":"/tmp/a.mex","tier":"run_mat_exact","api":"r2017b","arguments":[],"requested_outputs":0,"extra":true}"#;
    assert!(serde_json::from_slice::<MexInvocationRequest>(encoded).is_err());
}
