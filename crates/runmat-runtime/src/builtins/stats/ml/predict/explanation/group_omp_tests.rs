use super::*;

#[test]
fn grouped_selection_preserves_original_ids_and_refits_the_joint_span() {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let allocation = super::super::capture(&runtime).unwrap();
    let run =
        |groups: &[usize], columns: &[[f64; 4]], response: &[f64; 4], weights: &[f64], limit| {
            futures::executor::block_on(select(
                &runtime,
                &allocation,
                groups,
                weights,
                limit,
                |row, col| Ok(columns[col][row]),
                |row| Ok(response[row]),
            ))
        };
    let a = [1.0, 1.0, -1.0, -1.0];
    let b = [1.0, -1.0, 1.0, -1.0];
    let c = [1.0, -1.0, -1.0, 1.0];
    let response = std::array::from_fn(|i| 3.0 * a[i] + 3.0 * b[i] + 4.0 * c[i]);
    let columns = [c, a, b, b, c, [1.0; 4]];
    // The two-column group explains more than any single column.
    // The duplicate of c ties but cannot displace its original ID.
    assert_eq!(
        run(&[1, 2, 1, 1, 1], &columns, &response, &[1.0; 4], 1).unwrap(),
        [1]
    );
    assert_eq!(
        run(&[1, 2, 1, 1, 1], &columns, &response, &[1.0; 4], 5).unwrap(),
        [1, 0]
    );

    let correlated = std::array::from_fn(|i| a[i] + b[i]);
    let response = std::array::from_fn(|i| 4.0 * a[i] + b[i]);
    // Refit in the joint span after the second group. Removing only its
    // projection of the original response would leave a spurious score
    // on the duplicate of the first column.
    assert_eq!(
        run(&[1, 1, 1], &[a, correlated, a], &response, &[1.0; 4], 3).unwrap(),
        [0, 1]
    );

    // The response is constant on the supported rows even though it
    // differs on zero-weight rows.
    assert!(
        run(&[1], &[b], &[4.0, 4.0, 9.0, -9.0], &[1.0, 1.0, 0.0, 0.0], 1)
            .unwrap()
            .is_empty()
    );
    assert!(run(&[1], &[b], &response, &[0.0; 4], 1).is_err());
}
