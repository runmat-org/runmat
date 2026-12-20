use super::*;

#[test]
fn layout_rejects_cycles_and_out_of_range_parents() {
    assert!(tree_coordinates(&[2, 1]).is_err());
    assert!(tree_coordinates(&[1]).is_err());
    assert!(tree_coordinates(&[0, 3]).is_err());
}

#[test]
fn layout_preserves_depth_and_sibling_order() {
    let (x, y) = tree_coordinates(&[0, 1, 1, 2]).expect("forest");
    assert_eq!(x, vec![1.5, 1.0, 2.0, 1.0]);
    assert_eq!(y, vec![0.0, -1.0, -1.0, -2.0]);
}
