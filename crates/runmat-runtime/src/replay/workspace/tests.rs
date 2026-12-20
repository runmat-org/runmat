use futures::executor::block_on;
use runmat_value::{IntegerStorage, Tensor};

use super::*;

#[test]
fn workspace_schema_mismatch_rejects() {
    let payload = serde_json::json!({
        "schemaVersion": 99,
        "kind": WORKSPACE_KIND,
        "createdAt": "2026-01-01T00:00:00Z",
        "mode": "auto",
        "matBase64": ""
    });
    let bytes = serde_json::to_vec(&payload).expect("serialize payload");
    let err = decode_workspace_payload_with_limits(&bytes, ReplayLimits::default())
        .expect_err("expected schema rejection");
    assert_eq!(
        err.identifier(),
        Some(ReplayErrorKind::UnsupportedSchema.identifier())
    );
}

#[test]
fn frozen_workspace_v1_rejects_before_mat_payload_decode() {
    let payload = serde_json::json!({
        "schemaVersion": WORKSPACE_SCHEMA_V1,
        "kind": WORKSPACE_KIND,
        "createdAt": "2026-01-01T00:00:00Z",
        "mode": "auto",
        "matBase64": "not-valid-base64"
    });
    let bytes = serde_json::to_vec(&payload).unwrap();
    let error = decode_workspace_payload_with_limits(&bytes, ReplayLimits::default()).unwrap_err();
    assert_eq!(
        error.identifier(),
        Some(ReplayErrorKind::UnsupportedSchema.identifier())
    );
}

#[test]
fn workspace_export_rejects_nested_transient_sequences_before_encoding() {
    let value = Value::Cell(
        runmat_value::CellArray::new(vec![Value::output_list(Vec::new())], 1, 1).unwrap(),
    );
    let error = block_on(encode_workspace_payload(&[("entry".into(), value)], "auto")).unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:TransientSequenceNotStorable")
    );
}

#[test]
fn workspace_payload_too_large_rejects() {
    let bytes = vec![0u8; ReplayLimits::default().max_workspace_payload_bytes + 1];
    let err = decode_workspace_payload_with_limits(&bytes, ReplayLimits::default())
        .expect_err("expected payload rejection");
    assert_eq!(
        err.identifier(),
        Some(ReplayErrorKind::PayloadTooLarge.identifier())
    );
}

#[test]
fn workspace_variable_count_limit_rejects() {
    let entries = vec![
        ("a".to_string(), Value::Num(1.0)),
        ("b".to_string(), Value::Num(2.0)),
    ];
    let bytes = block_on(encode_workspace_payload_with_limits(
        &entries,
        "auto",
        ReplayLimits {
            max_workspace_variables: 4,
            ..ReplayLimits::default()
        },
    ))
    .expect("encode workspace payload");

    let err = decode_workspace_payload_with_limits(
        &bytes,
        ReplayLimits {
            max_workspace_variables: 1,
            ..ReplayLimits::default()
        },
    )
    .expect_err("expected variable limit rejection");
    assert_eq!(
        err.identifier(),
        Some(ReplayErrorKind::ImportRejected.identifier())
    );
}

#[test]
fn workspace_replay_preserves_exact_integer_storage() {
    let input = Tensor::new_integer(IntegerStorage::U64(vec![1_u64 << 63, u64::MAX]), vec![1, 2])
        .expect("integer tensor");
    let entries = vec![("samples".to_string(), Value::Tensor(input))];

    let payload =
        block_on(encode_workspace_payload(&entries, "auto")).expect("encode workspace payload");
    let decoded = decode_workspace_payload(&payload).expect("decode workspace payload");

    assert!(matches!(decoded.as_slice(), [(name, Value::Tensor(tensor))]
            if name == "samples"
                && tensor.integer_storage()
                    == Some(&IntegerStorage::U64(vec![1_u64 << 63, u64::MAX]))));
}
