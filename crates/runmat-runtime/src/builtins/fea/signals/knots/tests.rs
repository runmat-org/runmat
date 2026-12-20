use super::*;
use futures::executor::block_on;

#[test]
fn portable_knots_normalize_authored_zero_and_reject_noncanonical_payloads() {
    ensure_signal_knot_class_registered();
    let value = block_on(continuous(Value::Num(-0.0), Value::Num(1.0))).unwrap();
    let payload: SignalKnotObject = object_payload("test", &value, SIGNAL_KNOT_CLASS).unwrap();
    assert_eq!(payload.knot.abscissa.to_bits(), 0.0f64.to_bits());
    assert!(crate::execution::value_codec::encode_inline_value(&value).is_ok());

    let malformed = knot_object(
        "test",
        RuntimeSignalKnot {
            abscissa: -0.0,
            value: RuntimeSignalKnotValue::Continuous(vec![1.0]),
        },
    )
    .unwrap();
    assert!(crate::execution::value_codec::encode_inline_value(&malformed).is_err());
}
