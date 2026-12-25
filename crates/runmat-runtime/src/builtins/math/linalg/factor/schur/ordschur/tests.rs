use super::*;

#[test]
fn pair_selection_and_larger_cluster_label_are_indivisible() {
    let blocks = [
        SchurBlock { start: 0, size: 1 },
        SchurBlock { start: 1, size: 2 },
    ];
    assert_eq!(
        block_order(&blocks, Selection::Selected(vec![false, false, true])),
        vec![1, 0]
    );
    assert_eq!(
        block_order(&blocks, Selection::Clusters(vec![2, 1, 3])),
        vec![1, 0]
    );
}
