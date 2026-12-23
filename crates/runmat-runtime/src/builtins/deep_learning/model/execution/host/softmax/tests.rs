use super::*;
use runmat_builtins::DeepLearningAxisLayout;

#[test]
fn non_square_bc_and_cb_use_semantic_channel_axis() {
    let bc = Tensor::new(vec![1., 4., 2., 5., 3., 6.], vec![2, 3]).unwrap();
    let axes_bc =
        AxisPlan::new(DeepLearningAxisLayout::parse("BC", 2).unwrap(), bc.shape()).unwrap();
    let cb = Tensor::new(vec![1., 2., 3., 4., 5., 6.], vec![3, 2]).unwrap();
    let axes_cb =
        AxisPlan::new(DeepLearningAxisLayout::parse("CB", 2).unwrap(), cb.shape()).unwrap();
    let y_bc = forward(&bc, &axes_bc).unwrap();
    let y_cb = forward(&cb, &axes_cb).unwrap();
    let bc_values = y_bc.as_f64_slice().unwrap();
    let cb_values = y_cb.as_f64_slice().unwrap();
    for (lhs, rhs) in [(0, 0), (2, 1), (4, 2), (1, 3), (3, 4), (5, 5)] {
        assert!((bc_values[lhs] - cb_values[rhs]).abs() < 1e-14);
    }
    let dy = Tensor::new(vec![2.; 6], vec![3, 2]).unwrap();
    assert!(backward(&y_cb, &dy, &axes_cb)
        .unwrap()
        .as_f64_slice()
        .unwrap()
        .iter()
        .all(|v| v.abs() < 1e-14));
}

#[test]
fn nonfinite_channel_rows_propagate_nan_at_both_precisions() {
    let shape = [2, 1];
    let axes = AxisPlan::new(DeepLearningAxisLayout::parse("CB", 2).unwrap(), &shape).unwrap();
    for values in [[f64::NAN, 1.0], [f64::INFINITY, 0.0]] {
        let double = Tensor::new(values.to_vec(), shape.to_vec()).unwrap();
        let single =
            Tensor::from_f32(values.map(|value| value as f32).to_vec(), shape.to_vec()).unwrap();
        assert!(forward(&double, &axes)
            .unwrap()
            .as_f64_slice()
            .unwrap()
            .iter()
            .all(|value| value.is_nan()));
        assert!(forward(&single, &axes)
            .unwrap()
            .as_f32_slice()
            .unwrap()
            .iter()
            .all(|value| value.is_nan()));
    }
}
