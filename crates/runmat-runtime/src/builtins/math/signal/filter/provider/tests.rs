use super::*;
use futures::executor::block_on;

#[test]
fn prepared_coefficients_preserve_source_precision_rounding_and_padding() {
    let numerator = [Complex::new(16_777_217.0, 0.0), Complex::new(1.0, 0.0)];
    let denominator = [Complex::new(3.0, 0.0)];
    let mut cooperation = SignalCooperation::new(None, BUILTIN_NAME);
    let (single_b, single_a) = block_on(prepared_real_coefficients(
        &numerator,
        &denominator,
        2,
        ProviderPrecision::F32,
        &mut cooperation,
    ))
    .unwrap()
    .unwrap();
    assert_eq!(single_b, vec![16_777_216.0 / 3.0, 1.0 / 3.0]);
    assert_eq!(single_a, vec![1.0, 0.0]);
    let (double_b, double_a) = block_on(prepared_real_coefficients(
        &numerator,
        &denominator,
        2,
        ProviderPrecision::F64,
        &mut cooperation,
    ))
    .unwrap()
    .unwrap();
    assert_eq!(double_b, vec![16_777_217.0 / 3.0, 1.0 / 3.0]);
    assert_eq!(double_a, vec![1.0, 0.0]);
}

#[test]
fn tiny_nonzero_imaginary_coefficient_never_enters_real_provider_route() {
    let mut cooperation = SignalCooperation::new(None, BUILTIN_NAME);
    let result = block_on(prepared_real_coefficients(
        &[Complex::new(1.0, 1.0e-300)],
        &[Complex::new(1.0, 0.0)],
        1,
        ProviderPrecision::F64,
        &mut cooperation,
    ))
    .unwrap();
    assert!(result.is_none());
}
