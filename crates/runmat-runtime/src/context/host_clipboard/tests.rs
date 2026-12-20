use super::*;
#[test]
fn clipboard_wire_rejects_extra_action_and_acknowledgement_fields() {
    assert!(serde_json::from_value::<ClipboardRequest>(
        serde_json::json!({"kind":"read_text","text":"foreign"})
    )
    .is_err());
    assert!(serde_json::from_value::<ClipboardResponse>(
        serde_json::json!({"kind":"written","text":"foreign"})
    )
    .is_err());
    assert!(
        serde_json::from_value::<ClipboardResponse>(serde_json::json!({"kind":"text"})).is_err()
    );
    for value in [
        serde_json::json!({"kind":"text","text":null}),
        serde_json::json!({"kind":"text","text":""}),
    ] {
        assert!(serde_json::from_value::<ClipboardResponse>(value).is_ok());
    }
}
