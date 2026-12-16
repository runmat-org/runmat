use super::*;

#[test]
fn large_whole_operands_use_an_independent_integer_oracle() {
    for (a, b) in [(100_000_000_000_000_000_i128, 11_i128), (1_i128 << 60, 13)] {
        assert_eq!(reduce_f64(a as f64, b as f64), (a % b) as f64);
        assert_eq!(reduce_f64(-(a as f64), b as f64), -(a % b) as f64);
    }
    assert_eq!(
        reduce_f32(1_000_000_000.0, 7.0),
        (1_000_000_000_i128 % 7) as f32
    );
}

#[test]
fn compensation_does_not_replace_large_fractional_quotient_reduction() {
    assert_eq!(reduce_f64(2.0, 0.1), 0.0);
    assert_eq!(reduce_f32(2.0, 0.1), 0.0);
    // A rounded product can land just below its mathematical multiple;
    // normalized near-multiple compensation includes that side too.
    assert_eq!(reduce_f64(3.0 * 0.7, 0.7), 0.0);
    // Scale exact whole operands by a power of two: the integer oracle
    // remains exact, while the divisor is no longer a whole number.
    let a = 100_000_000_000_000_000_i128;
    assert_eq!(
        reduce_f64(a as f64 / 16.0, 11.0 / 16.0),
        (a % 11) as f64 / 16.0
    );
    assert_eq!(
        reduce_f32(1_000_000_000.0 / 16.0, 7.0 / 16.0),
        (1_000_000_000_i128 % 7) as f32 / 16.0
    );
}

#[test]
fn encoded_extremes_and_exceptional_values_keep_the_declared_policy() {
    use runmat_types::FloatingRemainderKind::{Modulus, Remainder};
    let tiny = f64::from_bits(1);
    assert_eq!(apply_f64(f64::MAX, 3.0 * tiny, Remainder).to_bits(), 2);
    assert_eq!(apply_f64(11.0 * tiny, 3.0 * tiny, Remainder).to_bits(), 2);
    assert_eq!(apply_f64(-11.0 * tiny, 3.0 * tiny, Modulus).to_bits(), 1);
    let tiny32 = f32::from_bits(1);
    assert_eq!(apply_f32(f32::MAX, 11.0 * tiny32, Remainder).to_bits(), 10);
    assert_eq!(
        apply_f64(-0.0, 0.0, Modulus).to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(apply_f64(-0.0, 1.0, Remainder).to_bits(), 0);
    assert_eq!(apply_f64(-1.0, f64::INFINITY, Modulus), f64::INFINITY);
    assert_eq!(apply_f64(-1.0, f64::INFINITY, Remainder), -1.0);
    for kind in [Modulus, Remainder] {
        assert!(apply_f64(f64::NAN, 0.0, kind).is_nan());
        assert!(apply_f64(f64::INFINITY, 1.0, kind).is_nan());
    }
}
