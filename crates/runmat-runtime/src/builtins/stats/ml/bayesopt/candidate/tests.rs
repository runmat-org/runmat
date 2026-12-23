use super::*;

#[test]
fn candidate_identity_keeps_text_categories_distinct_from_numeric_values() {
    let numeric = VariableValue::Numeric(1.0);
    let text = VariableValue::Categorical("1.00000000000000000".into());
    assert_ne!(numeric.key(), text.key());
    assert_eq!(
        VariableValue::Numeric(-0.0).key(),
        VariableValue::Numeric(0.0).key()
    );
}

#[test]
fn wide_finite_real_range_does_not_make_nan_candidates() {
    let lower = -f64::MAX;
    let upper = f64::MAX;
    assert_eq!(decode_real(lower, upper, Transform::None, 0.0), lower);
    assert_eq!(decode_real(lower, upper, Transform::None, 1.0), upper);
    let middle = decode_real(lower, upper, Transform::None, 0.5);
    assert!(middle.is_finite());
    assert_eq!(encode_real(lower, upper, Transform::None, middle), 0.5);
}

#[test]
fn full_signed_integer_span_never_overflows() {
    assert_eq!(
        decode_integer(i64::MIN, i64::MAX, Transform::None, 0.0),
        i64::MIN
    );
    assert_eq!(
        decode_integer(i64::MIN, i64::MAX, Transform::None, 1.0),
        i64::MAX
    );
    let middle = decode_integer(i64::MIN, i64::MAX, Transform::None, 0.5);
    assert_eq!(middle, 0);
}
