use super::*;

#[test]
fn wide_integer_and_complex_distance_keep_the_correct_boundary() {
    let exact = Tolerance {
        absolute: 0.0,
        relative: 0.0,
    };
    let one = Tolerance {
        absolute: 1.0,
        relative: 0.0,
    };
    let a = Element(NumericScalar::U64(u64::MAX), 0.0);
    let b = Element(NumericScalar::U64(u64::MAX - 1), 0.0);
    let c = Element(NumericScalar::F64(u64::MAX as f64), 0.0);
    assert!(!exact.matches(a, b) && !exact.matches(a, c));
    assert!(one.matches(a, b) && one.matches(a, c));
    assert_eq!(
        relative_integer_limit(0.5, u128::from(u64::MAX)),
        u128::from(u64::MAX / 2)
    );
    let tolerance = Tolerance {
        absolute: 0.0,
        relative: 0.5,
    };
    let huge = Element(NumericScalar::F64(1.5e308), 1.5e308);
    let near = Element(NumericScalar::F64(0.8e308), 0.8e308);
    let far = Element(NumericScalar::F64(-1.5e308), -1.5e308);
    assert!(tolerance.matches(huge, near));
    assert!(!tolerance.matches(huge, far));
    assert!(!one.matches(Element(NumericScalar::F64(f64::NAN), 0.0), near));
}
