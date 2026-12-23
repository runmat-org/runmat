use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn dense_property_admission_preserves_rank_one_weights_and_rank_zero_bias() {
    let mut layer = ObjectInstance::new(
        runmat_builtins::DeepLearningLayerKind::FullyConnected
            .class()
            .owned(),
    );
    layer
        .replace_dl_property("OutputSize", Value::Num(1.))
        .expect("fixture property");
    layer
        .replace_dl_property(
            "Weights",
            Value::Tensor(Tensor::from_f32(vec![1., 2.], vec![2]).unwrap()),
        )
        .expect("fixture property");
    layer
        .replace_dl_property(
            "Bias",
            Value::Tensor(Tensor::from_f32(vec![0.], Vec::new()).unwrap()),
        )
        .expect("fixture property");
    assert_eq!(
        tensor_property_shape(&layer, "Weights", "forward").unwrap(),
        &[2]
    );
    assert!(tensor_property_shape(&layer, "Bias", "forward")
        .unwrap()
        .is_empty());
    assert_eq!(
        fully_connected_output_width(&layer, 2, "forward").unwrap(),
        1
    );
    layer
        .replace_dl_property(
            "Weights",
            Value::Tensor(Tensor::from_f32(vec![1.], Vec::new()).unwrap()),
        )
        .expect("fixture property");
    assert!(fully_connected_output_width(&layer, 1, "forward").is_err());
}
