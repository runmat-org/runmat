use super::same_padding;

#[test]
fn same_padding_splits_odd_totals_after_and_matches_ceil_output() {
    // 3-wide filter, stride 1: one before, one after.
    assert_eq!(same_padding(5, 3, 1), Some((1, 1)));
    // Even filter: the single extra cell goes after.
    assert_eq!(same_padding(5, 2, 1), Some((0, 1)));
    // Stride 2 on 5 and 4 inputs: outputs 3 and 2.
    assert_eq!(same_padding(5, 3, 2), Some((1, 1)));
    assert_eq!(same_padding(4, 3, 2), Some((0, 1)));
    // Stride larger than the window needs no padding.
    assert_eq!(same_padding(4, 1, 3), Some((0, 0)));
    assert_eq!(same_padding(0, 3, 1), None);
}
