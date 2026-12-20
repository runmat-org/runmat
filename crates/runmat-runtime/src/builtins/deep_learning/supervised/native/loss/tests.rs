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
fn native_mse_non_square_forward_and_adjoint() {
    let axes = axes("CB", &[2, 3]);
    let prediction = Tensor::from_f32(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]).unwrap();
    let target = Tensor::from_f32(vec![0., 2., 2., 4., 6., 4.], vec![2, 3]).unwrap();
    let result = mse(&prediction, &target, &axes, "test").unwrap();
    assert!((result.value - 7.0 / 6.0).abs() < 1.0e-6);
    assert_eq!(
        result.output_gradient.as_f32_slice().unwrap(),
        &[1. / 3., 0., 1. / 3., 0., -1. / 3., 2. / 3.]
    );
}

#[test]
fn channel_crossentropy_respects_semantic_axes_and_native_class() {
    let axes = axes("BC", &[2, 3]);
    let logits = Tensor::new(vec![2., 1., 0., 0., 1., 2.], vec![2, 3]).unwrap();
    let target = Tensor::new(vec![1., 0., 0., 0., 0., 1.], vec![2, 3]).unwrap();
    let result = crossentropy(&logits, &target, &axes, PredictionDomain::Logits, "test").unwrap();
    let gradient = result.output_gradient.as_f64_slice().unwrap();
    assert!(result.value > 0.0 && result.value < 1.0);
    assert!(gradient[0] < 0.0 && gradient[1] > 0.0);
    assert!(gradient[4] > 0.0 && gradient[5] < 0.0);
    for index in 0..logits.len() {
        let mut plus = logits.as_f64_slice().unwrap().to_vec();
        let mut minus = plus.clone();
        plus[index] += 1.0e-6;
        minus[index] -= 1.0e-6;
        let objective = |values| {
            crossentropy(
                &Tensor::new(values, logits.shape().to_vec()).unwrap(),
                &target,
                &axes,
                PredictionDomain::Logits,
                "test",
            )
            .unwrap()
            .value
        };
        let numerical = (objective(plus) - objective(minus)) / 2.0e-6;
        assert!((gradient[index] - numerical).abs() < 1.0e-8);
    }
}

#[test]
fn malformed_and_nonfinite_targets_reject_without_partial_gradient() {
    let axes = axes("CB", &[2, 1]);
    let estimate = Tensor::new(vec![0.7, 0.3], vec![2, 1]).unwrap();
    for target in [vec![1.0, 1.0], vec![f64::NAN, 1.0], vec![-0.1, 1.1]] {
        let target = Tensor::new(target, vec![2, 1]).unwrap();
        assert!(crossentropy(
            &estimate,
            &target,
            &axes,
            PredictionDomain::Probabilities,
            "test"
        )
        .is_err());
    }
    let wrong = Tensor::from_f32(vec![1., 0.], vec![2, 1]).unwrap();
    assert!(crossentropy(
        &estimate,
        &wrong,
        &axes,
        PredictionDomain::Probabilities,
        "test"
    )
    .is_err());
}

#[test]
fn target_owned_failures_preflight_without_a_prediction_or_initializer() {
    let axes = axes("CB", &[2, 2]);
    let valid = Tensor::from_f32(vec![0.25, 0.75, 0.6, 0.4], vec![2, 2]).unwrap();
    assert!(admit_target(&valid, &axes, true, "trainnet").is_ok());
    for values in [
        vec![0.25, 0.25, 0.6, 0.4],
        vec![f32::NAN, 1.0, 0.6, 0.4],
        vec![-0.1, 1.1, 0.6, 0.4],
    ] {
        let target = Tensor::from_f32(values, vec![2, 2]).unwrap();
        assert!(admit_target(&target, &axes, true, "trainnet").is_err());
    }
    let nonfinite = Tensor::new(vec![1., 2., f64::INFINITY, 4.], vec![2, 2]).unwrap();
    assert!(admit_target(&nonfinite, &axes, false, "trainnet").is_err());
}
