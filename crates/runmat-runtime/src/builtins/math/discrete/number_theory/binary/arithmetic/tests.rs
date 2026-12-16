use super::*;

#[test]
fn exact_binary_algorithms_cover_zero_and_bezout() {
    assert_eq!(gcd(0, 0), 0);
    assert_eq!(lcm(12, 18), 36);
    let (divisor, left, right) = extended_gcd(30, 56);
    assert_eq!(divisor, 2);
    assert_eq!(30i128 * left + 56i128 * right, 2);
}
