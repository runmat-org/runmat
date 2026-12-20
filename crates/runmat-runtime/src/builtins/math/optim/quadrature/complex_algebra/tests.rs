use super::*;

#[test]
fn scaled_complex_magnitude_and_products_avoid_intermediate_overflow() {
    let huge = ScaledComplex::new(f64::MAX, f64::MAX);
    assert!(huge.magnitude().to_f64().is_none());
    let zero = huge.multiply_complex(ScaledComplex::new(0.0, 0.0));
    assert_eq!(zero.to_pair(), Some((0.0, 0.0)));
    let orthogonal =
        ScaledComplex::new(1.0e200, 0.0).multiply_complex(ScaledComplex::new(0.0, 1.0e-200));
    assert_eq!(orthogonal.to_pair(), Some((0.0, 1.0)));
}
