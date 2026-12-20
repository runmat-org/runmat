use super::*;

fn arguments() -> FitclinearArguments {
    FitclinearArguments {
        option_start: 1,
        options: Vec::new(),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn matrix_admission_keeps_rank_one_and_rank_zero_observation_geometry() {
    let rank_one = Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).expect("rank-one predictors");
    assert_eq!(classification_matrix_dimensions(&rank_one), (1, 3));
    let labels = Tensor::new(vec![0.0, 1.0, 0.0], vec![3, 1]).expect("three labels");
    let error = build_matrix_fit_spec(
        Value::Tensor(rank_one),
        Value::Tensor(labels),
        crate::call::FunctionArgumentView::from_slice(&[]),
        arguments(),
    )
    .expect_err("rank-one X is one observation, not three");
    assert!(error.message().contains("length(Y)"));

    let rank_zero = Tensor::new(vec![1.0], vec![]).expect("rank-zero predictors");
    assert_eq!(classification_matrix_dimensions(&rank_zero), (0, 0));
    let labels = Tensor::new(vec![0.0], vec![1, 1]).expect("one label");
    let error = build_matrix_fit_spec(
        Value::Tensor(rank_zero),
        Value::Tensor(labels),
        crate::call::FunctionArgumentView::from_slice(&[]),
        arguments(),
    )
    .expect_err("rank-zero X has no phantom observation");
    assert!(error.message().contains("length(Y)"));
}
