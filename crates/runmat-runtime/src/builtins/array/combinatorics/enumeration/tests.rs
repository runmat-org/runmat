use super::*;

#[test]
fn permutation_order_is_reverse_lexicographic() {
    let rows = permutation_rows(
        3,
        MaterializationLimit {
            max_input_elements: None,
            max_output_elements: 100,
        },
    )
    .expect("rows");
    assert_eq!(
        permuted_rows(&[1, 2, 3], rows).expect("permutations"),
        vec![3, 2, 1, 3, 1, 2, 2, 3, 1, 2, 1, 3, 1, 3, 2, 1, 2, 3]
    );
}

#[test]
fn limits_are_checked_before_allocation() {
    assert_eq!(
        permutation_rows(
            4,
            MaterializationLimit {
                max_input_elements: Some(3),
                max_output_elements: usize::MAX,
            },
        ),
        Err(EnumerationError::ElementLimitExceeded)
    );
}
