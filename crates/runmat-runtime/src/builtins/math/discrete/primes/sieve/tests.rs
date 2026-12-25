use super::primes_through;

#[test]
fn sieve_handles_empty_and_populated_ranges() {
    assert!(primes_through(1).is_empty());
    assert_eq!(primes_through(12), vec![2, 3, 5, 7, 11]);
}
