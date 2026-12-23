use super::*;

#[test]
fn counts_read_in_words_rounded_toward_the_safe_side() {
    let ops = OperationCount::from_operations;
    assert_eq!(readable_estimate(ops(0)), "0");
    assert_eq!(readable_estimate(ops(12_345)), "12,345");
    assert_eq!(readable_estimate(ops(999_999)), "999,999");
    assert_eq!(readable_estimate(ops(50_000_657_332)), "50.1 billion");
    assert_eq!(readable_available(ops(50_000_657_332)), "50.0 billion");
    assert_eq!(readable_available(ops(50_000_000_000)), "50.0 billion");
    assert_eq!(readable_estimate(ops(1_234_000_000)), "1.24 billion");
    assert_eq!(readable_available(ops(1_234_000_000)), "1.23 billion");
    assert_eq!(readable_estimate(ops(340_000_000)), "340 million");
    assert_eq!(readable_available(ops(2_500_000_000_000)), "2.50 trillion");
}
