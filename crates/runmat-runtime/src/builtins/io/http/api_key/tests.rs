use super::*;
use runmat_value::IntValue;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn exact_integer_header_and_empty_defaults() {
    let mut source = runmat_value::UnboundedStructValueBuilder::new();
    source
        .fields
        .insert("KeyName".into(), Value::from("X-Sequence"));
    source
        .fields
        .insert("KeyValue".into(), Value::Int(IntValue::U64(u64::MAX)));
    let mut source = source.finish();
    assert_eq!(
        PreparedApiKey::parse(&source).finish(&source).unwrap(),
        Some(("X-Sequence".into(), u64::MAX.to_string()))
    );
    source
        .try_replace_unique("KeyName", Value::from(""))
        .expect("unique field");
    source
        .try_replace_unique("KeyValue", Value::from(""))
        .expect("unique field");
    assert_eq!(
        PreparedApiKey::parse(&source).finish(&source).unwrap(),
        None
    );
    source
        .try_replace_unique("KeyValue", Value::from("secret"))
        .expect("unique field");
    assert!(matches!(
        PreparedApiKey::parse(&source).finish(&source),
        Err(ApiKeyError::MissingName)
    ));
}

#[test]
fn independently_known_name_is_validated_before_resident_value_and_case_alias_is_last_wins() {
    let mut source = runmat_value::UnboundedStructValueBuilder::new();
    source
        .fields
        .insert("KeyName".into(), Value::from("bad\nname"));
    source
        .fields
        .insert("KeyValue".into(), Value::from("value"));
    let source = source.finish();
    let prepared = PreparedApiKey::parse(&source);
    assert!(matches!(
        prepared.preflight_known(&source),
        Err(ApiKeyError::InvalidHeaderName(_))
    ));

    let mut source = runmat_value::UnboundedStructValueBuilder::from_structure(source);
    source
        .fields
        .insert("KEYNAME".into(), Value::from("X-First"));
    source
        .fields
        .insert("keyname".into(), Value::from("X-Last"));
    let source = source.finish();
    let prepared = PreparedApiKey::parse(&source);
    assert_eq!(
        prepared.finish(&source).unwrap(),
        Some(("X-Last".into(), "value".into()))
    );
    assert!(prepared.contains_field("KEYNAME"));
    assert!(prepared.contains_field("KeyName"));
}
