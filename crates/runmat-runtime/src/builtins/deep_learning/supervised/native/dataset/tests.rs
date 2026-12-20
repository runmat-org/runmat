use super::*;
use runmat_builtins::DeepLearningAxisLayout;

fn axes(format: &str, shape: &[usize]) -> AxisPlan {
    AxisPlan::new(
        DeepLearningAxisLayout::parse(format, shape.len()).unwrap(),
        shape,
    )
    .unwrap()
}

#[test]
fn selects_semantic_batch_without_relabelling_or_widening() {
    let cb = axes("CB", &[2, 3]);
    let data = Tensor::from_f32(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]).unwrap();
    let selected = BatchSelection::admit(&cb, &[2, 0], "test").unwrap();
    assert_eq!(selected.axes("test").unwrap().shape(), &[2, 2]);
    assert_eq!(
        selected.select(&data, "test").unwrap().as_f32_slice(),
        Some(&[5., 6., 1., 2.][..])
    );

    let bc = axes("BC", &[3, 2]);
    let data = Tensor::new(vec![1., 2., 3., 4., 5., 6.], vec![3, 2]).unwrap();
    let selected = BatchSelection::admit(&bc, &[2, 0], "test").unwrap();
    assert_eq!(
        selected.select(&data, "test").unwrap().as_f64_slice(),
        Some(&[3., 1., 6., 4.][..])
    );

    let cbt = axes("CBT", &[2, 2, 2]);
    let data =
        Tensor::from_f32((1..=8).map(|value| value as f32).collect(), vec![2, 2, 2]).unwrap();
    let selected = BatchSelection::admit(&cbt, &[1], "test").unwrap();
    assert_eq!(
        selected.select(&data, "test").unwrap().as_f32_slice(),
        Some(&[3., 4., 7., 8.][..])
    );
}

#[test]
fn rejects_missing_or_invalid_batch_before_allocation() {
    let ct = axes("CT", &[2, 3]);
    assert!(BatchSelection::admit(&ct, &[0], "test").is_err());
    let cb = axes("CB", &[2, 3]);
    assert!(BatchSelection::admit(&cb, &[3], "test").is_err());
    assert!(BatchSelection::admit(&cb, &[], "test").is_err());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn singleton_batch_selection_preserves_admitted_axes_and_rejects_equal_count_reshape() {
    let cb = axes("CB", &[2, 1]);
    let selected = BatchSelection::admit(&cb, &[0], "test").unwrap();
    let data = Tensor::from_f32(vec![1., 2.], vec![2, 1]).unwrap();
    let output = selected.select(&data, "test").unwrap();
    assert_eq!(output.shape(), &[2, 1]);
    assert_eq!(output.as_f32_slice(), Some(&[1., 2.][..]));

    let reshaped = Tensor::from_f32(vec![1., 2.], vec![1, 2]).unwrap();
    let error = selected.select(&reshaped, "test").err().unwrap();
    assert!(error
        .message()
        .contains("training tensor differs from admitted geometry"));
}
