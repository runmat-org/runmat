use super::broadcast_repetitions;

#[test]
fn aligns_ranks_and_singletons() {
    let (shape, left, right) = broadcast_repetitions(&[3, 1], &[1, 4]).expect("compatible shapes");
    assert_eq!(shape, vec![3, 4]);
    assert_eq!(left, vec![1, 4]);
    assert_eq!(right, vec![3, 1]);
    assert!(broadcast_repetitions(&[2, 3], &[4, 3]).is_none());
}
