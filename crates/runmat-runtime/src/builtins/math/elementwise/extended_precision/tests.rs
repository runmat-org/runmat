use super::*;

#[test]
fn preserves_all_uint64_bits_and_rounds_to_64_significand_bits() {
    let maximum = Extended::from_u64(u64::MAX);
    assert_eq!(maximum.trunc_to_bigint(), BigInt::from(u64::MAX));

    let sum = maximum.add(&Extended::from_u64(1));
    assert_eq!(sum.trunc_to_bigint(), BigInt::from(u64::MAX) + 1);
}

#[test]
fn accepts_intermediate_values_larger_than_uint64() {
    let value = BigInt::one() << 200_usize;
    let extended = Extended::from_bigint(value.clone());
    assert_eq!(extended.trunc_to_bigint(), value);
}

#[test]
fn division_uses_nearest_even_extended_precision() {
    let quotient = Extended::from_u64((1_u64 << 63) + 1)
        .divide(&Extended::from_f64(2.0).expect("finite double"))
        .expect("nonzero divisor");
    assert_eq!(quotient.trunc_to_bigint(), BigInt::from(1_u64 << 62));
}

#[test]
fn matlab_integer_rounding_uses_ties_away_from_zero() {
    let positive = Extended::from_f64(2.5).expect("finite double");
    let negative = Extended::from_f64(-2.5).expect("finite double");
    assert_eq!(positive.round_away_to_bigint(), BigInt::from(3));
    assert_eq!(negative.round_away_to_bigint(), BigInt::from(-3));
}
