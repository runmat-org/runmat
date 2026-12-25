use super::*;
use crate::execution::value_codec::encode_durable_value;
use runmat_value::{IntValue, ObjectInstance, Value};

#[test]
fn settings_schema_is_optional_versioned_and_never_silently_reset() {
    let mut document =
        PreferenceDocument::decode(br#"{"version":2,"groups":{},"other_app":{"keep":true}}"#)
            .unwrap();
    assert!(document.custom_settings.is_none());
    document.custom_settings = Some(super::super::settings::StoredSettings::new().unwrap());
    let bytes = document.encode().unwrap();
    let reopened = PreferenceDocument::decode(&bytes).unwrap();
    assert_eq!(
        reopened.application_fields["other_app"],
        serde_json::json!({"keep": true})
    );
    // Previous V2 readers knew only the flat/user-path fields and kept
    // every other application field as opaque JSON. Rewriting through
    // that shape must retain the new independently versioned subsection.
    #[derive(Serialize, Deserialize)]
    struct PriorV2Shape {
        version: u32,
        groups: EncodedGroups,
        user_path: UserPathSetting,
        user_path_revision: u64,
        #[serde(flatten)]
        other: BTreeMap<String, serde_json::Value>,
    }
    let older: PriorV2Shape = serde_json::from_slice(&bytes).unwrap();
    let preserved = PreferenceDocument::decode(&serde_json::to_vec(&older).unwrap()).unwrap();
    assert!(preserved.custom_settings.is_some());
    let mut raw: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let mut no_incarnation = raw.clone();
    no_incarnation["custom_settings"]
        .as_object_mut()
        .unwrap()
        .remove("incarnation");
    assert!(PreferenceDocument::decode(&serde_json::to_vec(&no_incarnation).unwrap()).is_err());
    raw["custom_settings"]["version"] = serde_json::json!(9);
    assert!(matches!(
        PreferenceDocument::decode(&serde_json::to_vec(&raw).unwrap()),
        Err(PreferenceDocumentError::Settings(_))
    ));
    raw["custom_settings"] = serde_json::Value::Null;
    assert!(PreferenceDocument::decode(&serde_json::to_vec(&raw).unwrap()).is_err());
}

#[test]
fn missing_default_selection_ignores_existing_and_repeated_names() {
    let mut document = PreferenceDocument::empty();
    document.groups.entry("app".into()).or_default().insert(
        "existing".into(),
        encode_durable_value(&Value::Num(3.0)).unwrap(),
    );
    let names = vec![
        "existing".into(),
        "new".into(),
        "new".into(),
        "other".into(),
    ];
    assert_eq!(
        missing_default_indices(&document, "app", &names),
        vec![1, 3]
    );
    assert_eq!(
        missing_default_indices(&document, "absent", &names),
        vec![0, 1, 3]
    );
    assert!(missing_default_indices(&document, "app", &[]).is_empty());
}

#[test]
fn document_version_is_explicit_and_plain_objects_round_trip() {
    let mut object = ObjectInstance::new("PreferencePayload");
    object.replace_property_unbounded("revision".into(), Value::Int(IntValue::U64(u64::MAX)));
    let mut document = PreferenceDocument::empty();
    document.groups.entry("app".into()).or_default().insert(
        "object".into(),
        encode_durable_value(&Value::Object(object)).unwrap(),
    );
    let decoded = PreferenceDocument::decode(&document.encode().unwrap()).unwrap();
    assert_eq!(
        decoded.groups["app"]["object"],
        document.groups["app"]["object"]
    );
    let mut old = document;
    old.version = 0;
    let bytes = serde_json::to_vec(&old).unwrap();
    assert!(matches!(
        PreferenceDocument::decode(&bytes),
        Err(PreferenceDocumentError::Version(0))
    ));
}

#[test]
fn version_two_defaults_only_the_distinct_user_setting_and_rejects_prior_schema() {
    let old = br#"{"version":1,"groups":{"app":{}}}"#;
    assert!(matches!(
        PreferenceDocument::decode(old),
        Err(PreferenceDocumentError::Version(1))
    ));
    let current = br#"{"version":2,"groups":{"app":{}}}"#;
    let decoded = PreferenceDocument::decode(current).unwrap();
    assert_eq!(decoded.user_path, UserPathSetting::Default);
    assert_eq!(decoded.user_path_revision, 0);
    assert!(decoded.groups.contains_key("app"));
    let mut updated = decoded;
    updated.user_path = UserPathSetting::Custom("relative/MiXeD".into());
    updated.user_path_revision = 7;
    let reopened = PreferenceDocument::decode(&updated.encode().unwrap()).unwrap();
    assert_eq!(reopened.user_path, updated.user_path);
    assert_eq!(reopened.user_path_revision, 7);
}

#[test]
fn shared_application_settings_survive_preference_mutation_and_roundtrip() {
    let source =
        br#"{"runtime":{"jit":{"enabled":false,"future_knob":42}},"future_app":{"theme":"dark"}}"#;
    let document = PreferenceDocument::decode(source).unwrap();
    assert!(document.groups.is_empty());
    assert_eq!(document.user_path_revision, 0);
    let (updated, _) = apply_mutation(
        document,
        DocumentMutation::Set {
            group: "app".into(),
            entries: vec![(
                "count".into(),
                encode_durable_value(&Value::Num(7.0)).unwrap(),
            )],
        },
    )
    .unwrap();
    let (updated, _) = apply_mutation(
        updated,
        DocumentMutation::UserPath(UserPathSetting::Custom("project-independent/path".into())),
    )
    .unwrap();
    let bytes = updated.encode().unwrap();
    let saved: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let original: serde_json::Value = serde_json::from_slice(source).unwrap();
    assert_eq!(saved["runtime"], original["runtime"]);
    assert_eq!(saved["future_app"], original["future_app"]);
    let reopened = PreferenceDocument::decode(&bytes).unwrap();
    assert_eq!(reopened.groups["app"], updated.groups["app"]);
    assert_eq!(reopened.user_path, updated.user_path);
    assert_eq!(reopened.user_path_revision, 1);
}

#[test]
fn settings_interop_does_not_weaken_durable_document_admission() {
    for invalid in [
        r#"{"groups":{}}"#,
        r#"{"user_path":"default"}"#,
        r#"{"user_path_revision":0}"#,
        r#"{"version":null,"groups":{}}"#,
        r#"{"version":2}"#,
        r#"{"version":2,"groups":null}"#,
        r#"{"version":2,"groups":{},"user_path":null}"#,
        r#"{"version":2,"groups":{},"user_path_revision":null}"#,
        r#"{"runtime":{},"groups":{},"version":1}"#,
        r#"{"runtime":{},"groups":{},"version":3}"#,
    ] {
        assert!(
            PreferenceDocument::decode(invalid.as_bytes()).is_err(),
            "accepted {invalid}"
        );
    }
    assert!(PreferenceDocument::decode(br#"{"runtime":{},"future_app":null}"#).is_ok());
    assert!(PreferenceDocument::decode(br#"{}"#).is_ok());
}
