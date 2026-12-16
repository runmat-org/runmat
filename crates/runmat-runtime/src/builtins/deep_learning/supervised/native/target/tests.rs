use super::*;

fn axes(format: &str, shape: &[usize]) -> AxisPlan {
    AxisPlan::new(
        DeepLearningAxisLayout::parse(format, shape.len()).unwrap(),
        shape,
    )
    .unwrap()
}

#[test]
fn raw_observation_major_and_formatted_targets_share_one_output_geometry() {
    let output = axes("CB", &[2, 3]);
    let raw = Value::Tensor(Tensor::from_f32(vec![1., 2., 3., 4., 5., 6.], vec![3, 2]).unwrap());
    let planned = NumericTargetPlan::admit(&raw, &output, "test").unwrap();
    let prepared = futures::executor::block_on(planned.prepare(NumericDType::F32)).unwrap();
    assert_eq!(prepared.as_f32_slice(), Some(&[1., 4., 2., 5., 3., 6.][..]));

    let mut object = runmat_value::ObjectInstance::new(DLARRAY_CLASS.owned());
    object
        .replace_dl_property(
            "Data",
            Value::Tensor(Tensor::new(vec![1., 4., 2., 5., 3., 6.], vec![2, 3]).unwrap()),
        )
        .expect("fixture property");
    object
        .replace_dl_property("Format", Value::String("CB".into()))
        .expect("fixture property");
    object
        .replace_dl_property("Labels", Value::String("CB".into()))
        .expect("fixture property");
    let formatted = Value::Object(object);
    let planned = NumericTargetPlan::admit(&formatted, &output, "test").unwrap();
    let prepared = futures::executor::block_on(planned.prepare(NumericDType::F64)).unwrap();
    assert_eq!(prepared.as_f64_slice(), Some(&[1., 4., 2., 5., 3., 6.][..]));
}

#[test]
fn conflicting_labels_and_wrong_observation_extent_reject_before_preparation() {
    let output = axes("CBT", &[2, 3, 4]);
    let wrong = Value::Tensor(Tensor::new(vec![0.; 2 * 4 * 3], vec![2, 4, 3]).unwrap());
    assert!(NumericTargetPlan::admit(&wrong, &output, "test").is_err());
    let mut object = runmat_value::ObjectInstance::new(DLARRAY_CLASS.owned());
    object
        .replace_dl_property(
            "Data",
            Value::Tensor(Tensor::new(vec![0.; 24], vec![2, 3, 4]).unwrap()),
        )
        .expect("fixture property");
    object
        .replace_dl_property("Format", Value::String("CBT".into()))
        .expect("fixture property");
    object
        .replace_dl_property("Labels", Value::String("BCT".into()))
        .expect("fixture property");
    assert!(NumericTargetPlan::admit(&Value::Object(object), &output, "test").is_err());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn singleton_observation_target_preserves_axes_and_rejects_equal_count_wrong_rows() {
    let output = axes("CB", &[2, 1]);
    let raw = Value::Tensor(Tensor::from_f32(vec![1., 2.], vec![1, 2]).unwrap());
    let plan = NumericTargetPlan::admit(&raw, &output, "test").unwrap();
    let prepared = futures::executor::block_on(plan.prepare(NumericDType::F32)).unwrap();
    assert_eq!(prepared.shape(), &[2, 1]);
    assert_eq!(prepared.as_f32_slice(), Some(&[1., 2.][..]));

    let wrong_rows = Value::Tensor(Tensor::from_f32(vec![1., 2.], vec![2, 1]).unwrap());
    let error = NumericTargetPlan::admit(&wrong_rows, &output, "test")
        .err()
        .unwrap();
    assert!(error
        .message()
        .contains("Y must have one row per observation"));
}
