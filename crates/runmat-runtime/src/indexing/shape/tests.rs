use super::selector_extent;

#[test]
fn final_selector_collapses_remaining_dimensions() {
    let shape = [2, 3, 4];
    assert_eq!(selector_extent(&shape, 1, 0).unwrap(), 24);
    assert_eq!(selector_extent(&shape, 2, 0).unwrap(), 2);
    assert_eq!(selector_extent(&shape, 2, 1).unwrap(), 12);
    assert_eq!(selector_extent(&shape, 3, 2).unwrap(), 4);
    assert_eq!(selector_extent(&shape, 4, 3).unwrap(), 1);
}
