use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn rank_one_values_remain_single_observations_with_multiple_variables() {
    let x = Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).expect("valid rank-one tensor");
    let y = Tensor::new(vec![4.0, 6.0, 8.0], vec![3]).expect("valid rank-one tensor");

    assert_eq!(observation_matrix_dimensions(&x), (1, 3));
    let distances = distance_matrix(MetricCaller::Pdist2, &x, &y, &DistanceMetric::Euclidean)
        .expect("rank-one inputs are one observation each");
    assert_eq!(distances.shape(), &[1, 1]);
    assert!((distances.materialize_f64()[0] - 50.0_f64.sqrt()).abs() < 1.0e-12);

    let scalar = Tensor::new(vec![1.0], vec![]).expect("valid rank-zero tensor");
    assert_eq!(observation_matrix_dimensions(&scalar), (0, 0));
    let condensed = condensed_distances(MetricCaller::Pdist, &scalar, &DistanceMetric::Euclidean)
        .expect("rank-zero input retains empty observation geometry");
    assert_eq!(condensed.shape(), &[1, 0]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn scaled_distance_reads_weight_rows_and_neuron_columns_without_transpose() {
    let weights = Tensor::new(vec![0.0, 3.0e200, 0.0, 4.0e200], vec![2, 2]).unwrap();
    let inputs = Tensor::new(vec![0.0, 0.0, 3.0e200, 4.0e200], vec![2, 2]).unwrap();
    let distance = |row: usize, column: usize| {
        scaled_lp_from_differences(2, 2.0, |feature| {
            row_value(&weights, row, feature)
                - tensor::tensor_value_f64(&inputs, 2 * column + feature)
        })
    };
    assert_eq!(distance(0, 0), 0.0);
    assert_eq!(distance(1, 1), 0.0);
    assert!((distance(0, 1) / 5.0e200 - 1.0).abs() < 1.0e-14);
    assert_eq!(distance(0, 1), distance(1, 0));
    assert!(scaled_lp_from_differences(2, 2.0, |index| [f64::INFINITY, f64::NAN][index]).is_nan());
}
