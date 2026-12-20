use super::*;

#[test]
fn associated_values_keep_stable_ties_across_runs_and_merge_passes() {
    for count in [0, 1, RUN_LEN, RUN_LEN + 1, 3 * RUN_LEN + 9] {
        let mut actual = (0..count)
            .rev()
            .map(|index| (index, index % 7))
            .collect::<Vec<_>>();
        let mut expected = actual.clone();
        expected.sort_by_key(|item| item.1);
        stable_sort_by_sync(&mut actual, |left, right| left.1.cmp(&right.1)).unwrap();
        assert_eq!(actual, expected, "count {count}");
    }
}

#[test]
fn caller_owned_float_order_keeps_index_association_and_nan_policy() {
    let mut eigenpairs = (0..RUN_LEN + 5)
        .map(|index| {
            let eigenvalue = match index % 4 {
                0 => f64::NAN,
                1 => -0.0,
                2 => 0.0,
                _ => 2.0,
            };
            (index, eigenvalue)
        })
        .collect::<Vec<_>>();
    let mut expected = eigenpairs.clone();
    let comparator =
        |left: &(usize, f64), right: &(usize, f64)| match (left.1.is_nan(), right.1.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => right.1.partial_cmp(&left.1).unwrap_or(Ordering::Equal),
        };
    expected.sort_by(comparator);
    stable_sort_by_sync(&mut eigenpairs, comparator).unwrap();
    assert_eq!(
        eigenpairs.iter().map(|item| item.0).collect::<Vec<_>>(),
        expected.iter().map(|item| item.0).collect::<Vec<_>>()
    );
    assert!(eigenpairs.iter().all(|item| item.1.to_bits()
        == expected
            .iter()
            .find(|expected| expected.0 == item.0)
            .unwrap()
            .1
            .to_bits()));
}
