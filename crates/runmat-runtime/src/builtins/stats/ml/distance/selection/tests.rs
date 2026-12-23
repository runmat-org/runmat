use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn selection_preserves_rank_zero_and_rank_one_observation_geometry() {
    let scalar = Tensor::new(vec![7.0], vec![]).expect("valid scalar tensor");
    let (distances, indices) =
        select_distances(&scalar, Selection::Smallest(1)).expect("rank-zero distance selection");
    assert_eq!(distances.shape(), &[0, 0]);
    assert_eq!(indices.shape(), &[0, 0]);
    assert!(distances.materialize_f64().is_empty());
    assert!(indices.materialize_f64().is_empty());

    let row = Tensor::new(vec![3.0, 1.0, 2.0], vec![3]).expect("valid rank-one tensor");
    let (distances, indices) =
        select_distances(&row, Selection::Smallest(1)).expect("rank-one distance selection");
    assert_eq!(distances.shape(), &[1, 3]);
    assert_eq!(indices.shape(), &[1, 3]);
    assert_eq!(distances.materialize_f64(), vec![3.0, 1.0, 2.0]);
    assert_eq!(indices.materialize_f64(), vec![1.0, 1.0, 1.0]);
}
