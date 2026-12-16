use super::*;

#[test]
fn shape_arithmetic_rejects_overflow() {
    assert!(checked_element_count(&[usize::MAX, 2]).is_none());
    assert!(column_major_strides(&[usize::MAX, 2, 2]).is_none());
    assert!(prefix_offsets(&[usize::MAX, 1]).is_none());
}
