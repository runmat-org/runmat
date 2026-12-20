use super::*;

#[test]
fn checked_single_add_min_accounts_all_producers_and_terminal() {
    let inputs = [vec![3, 4], vec![1, 4]];
    let one = checked_single_add_min_host_scratch(
        &[3, 4],
        &[1, 4],
        &[vec![3, 4]],
        std::slice::from_ref(&inputs),
    )
    .unwrap();
    let two = checked_single_add_min_host_scratch(
        &[3, 4],
        &[1, 4],
        &[vec![3, 4], vec![3, 4]],
        &[inputs.clone(), inputs],
    )
    .unwrap();
    assert_eq!(
        two - one,
        3 * 4 * 4 + 2 * std::mem::size_of::<usize>() as u64
    );
    assert!(one > 3 * 4 * 8 + 4 * 8);
    assert!(checked_single_add_min_host_scratch(
        &[usize::MAX, usize::MAX, 2],
        &[1],
        &[vec![1]],
        &[[vec![1], vec![1]]]
    )
    .is_none());
    assert!(checked_single_add_min_host_scratch(&[3, 4], &[1, 4], &[vec![3, 4]], &[]).is_none());
    assert!(checked_single_add_min_host_scratch(
        &[3, 4],
        &[1, 4],
        &[vec![3, 4]],
        &[[vec![2, 4], vec![1, 4]]]
    )
    .is_none());
}
