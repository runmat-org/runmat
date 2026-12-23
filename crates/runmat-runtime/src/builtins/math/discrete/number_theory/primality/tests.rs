use super::*;

#[test]
fn classifies_full_width_values() {
    assert!(is_prime(18_446_744_073_709_551_557));
    assert!(!is_prime(u64::MAX));
    assert!(!is_prime(3_215_031_751));
}

#[test]
fn factors_large_semiprime() {
    assert_eq!(
        prime_factors(4_294_967_291 * 4_294_967_279),
        vec![4_294_967_279, 4_294_967_291]
    );
    assert_eq!(prime_factors(0), vec![0]);
    assert_eq!(prime_factors(1), vec![1]);
}
