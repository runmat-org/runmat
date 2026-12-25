use super::*;

fn verify_float_semantics<T: SetFloat>(zero: T, negative_zero: T, one: T, nan: T) {
    assert_eq!(zero.canonical_key(), negative_zero.canonical_key());
    assert_eq!(nan.compare(nan), Ordering::Equal);
    assert_eq!(one.compare(nan), Ordering::Less);
    assert_eq!(nan.compare(one), Ordering::Greater);
}

#[test]
fn set_float_semantics_match_for_single_and_double() {
    verify_float_semantics(0.0_f32, -0.0_f32, 1.0_f32, f32::NAN);
    verify_float_semantics(0.0_f64, -0.0_f64, 1.0_f64, f64::NAN);

    assert!(matches!(
        f32::numeric_storage(vec![1.0]),
        NumericStorage::F32(_)
    ));
    assert!(matches!(
        f64::complex_storage(vec![(1.0, -1.0)]),
        ComplexStorage::F64(_)
    ));
}
