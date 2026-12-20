use futures::executor::block_on;

use super::*;

#[test]
fn authored_output_field_selectors_are_typed_named_data() {
    super::super::ensure_value_classes_registered();
    let selector = block_on(output_named(Value::String("peak_stress".into())))
        .expect("typed authored output field");
    let Value::Object(object) = &selector else {
        panic!("expected authored output field selector object");
    };
    assert_eq!(object.class_name().display_name(), OUTPUT_FIELD_CLASS);
    assert_eq!(
        from_value("test", &selector).unwrap().field_id(),
        "peak_stress"
    );
    let encoded = crate::execution::value_codec::encode_inline_value(&selector)
        .expect("authored output selector should be portable");
    assert_eq!(
        crate::execution::value_codec::decode_inline_value(&encoded)
            .expect("portable authored output selector should decode"),
        selector
    );
    assert!(block_on(output_named(Value::String("not valid".into()))).is_err());
}
