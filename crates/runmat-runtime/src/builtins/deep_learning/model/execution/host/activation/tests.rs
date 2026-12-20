use super::*;

#[test]
fn gelu_modes_have_distinct_forward_values_and_analytic_reverse_at_native_precision() {
    use DeepLearningGeluApproximation::{Exact, Tanh};
    let expected_exact = [
        -0.04550026389635843,
        -0.15865525393145707,
        0.,
        0.8413447460685429,
        1.9544997361036416,
    ];
    let expected_slopes = [
        -0.0852318010781969,
        -0.0833154705876863,
        0.5,
        1.0833154705876864,
        1.085231801078197,
    ];
    let input = [-2., -1., 0., 1., 2.];
    let x = Tensor::new(input.to_vec(), vec![1, 5]).unwrap();
    let dy = Tensor::new(vec![1.; 5], vec![1, 5]).unwrap();
    let exact = Activation::Gelu {
        approximation: Exact,
    };
    for (actual, expected) in forward(&x, exact)
        .unwrap()
        .as_f64_slice()
        .unwrap()
        .iter()
        .zip(expected_exact)
    {
        assert!((actual - expected).abs() < 5e-15);
    }
    for (actual, expected) in backward(&x, &dy, exact)
        .unwrap()
        .as_f64_slice()
        .unwrap()
        .iter()
        .zip(expected_slopes)
    {
        assert!((actual - expected).abs() < 5e-15);
    }
    // The exact negative tail remains negative where 1 + erf rounds to zero.
    let tail = Tensor::new(vec![-10.], vec![]).unwrap();
    let tail = forward(&tail, exact).unwrap();
    assert!((tail.as_f64_slice().unwrap()[0] / -7.61985302416047e-23 - 1.).abs() < 3e-14);

    let x = Tensor::from_f32(input.map(|v| v as f32).to_vec(), vec![1, 5, 1]).unwrap();
    let dy = Tensor::from_f32(vec![1.; 5], vec![1, 5, 1]).unwrap();
    let approx = Activation::Gelu {
        approximation: Tanh,
    };
    let y = forward(&x, approx).unwrap();
    let slope = backward(&x, &dy, approx).unwrap();
    assert_eq!(y.shape(), x.shape());
    assert_eq!(slope.shape(), x.shape());
    assert!((y.as_f32_slice().unwrap()[0] + 0.045402306).abs() < 1e-7);
    assert!((y.as_f32_slice().unwrap()[0] - expected_exact[0] as f32).abs() > 9e-5);
    assert_eq!(slope.as_f32_slice().unwrap()[2], 0.5);
    let finite = Tensor::from_f32(vec![-f32::MAX, f32::MAX], vec![1, 2]).unwrap();
    let upstream = Tensor::from_f32(vec![1.; 2], vec![1, 2]).unwrap();
    assert_eq!(
        backward(&finite, &upstream, approx)
            .unwrap()
            .as_f32_slice()
            .unwrap(),
        &[0., 1.]
    );
}

#[test]
fn elu_forward_and_adjoint_keep_single() {
    let x = Tensor::from_f32(vec![-1.0, 0.0, 2.0], vec![3, 1]).unwrap();
    let dy = Tensor::from_f32(vec![1.0, 2.0, 3.0], vec![3, 1]).unwrap();
    let op = Activation::Elu { alpha: 2.0 };
    let y = forward(&x, op).unwrap();
    let dx = backward(&x, &dy, op).unwrap();
    assert_eq!(y.numeric_dtype(), NumericDType::F32);
    assert!((y.as_f32_slice().unwrap()[0] - 2.0 * ((-1.0f32).exp() - 1.0)).abs() < 1e-6);
    assert_eq!(y.as_f32_slice().unwrap()[1..], [0.0, 2.0]);
    assert!((dx.as_f32_slice().unwrap()[0] - 2.0 * (-1.0f32).exp()).abs() < 1e-6);
    assert_eq!(dx.as_f32_slice().unwrap()[1..], [2.0, 3.0]);
}

#[test]
fn relu_nan_stays_nan_in_forward_and_adjoint_at_both_precisions() {
    let x32 = Tensor::from_f32(vec![f32::NAN, -2.0, 3.0], vec![3, 1]).unwrap();
    let dy32 = Tensor::from_f32(vec![1.0; 3], vec![3, 1]).unwrap();
    let y32 = forward(&x32, Activation::Relu).unwrap();
    let dx32 = backward(&x32, &dy32, Activation::Relu).unwrap();
    assert!(y32.as_f32_slice().unwrap()[0].is_nan());
    assert!(dx32.as_f32_slice().unwrap()[0].is_nan());
    assert_eq!(&y32.as_f32_slice().unwrap()[1..], &[0.0, 3.0]);
    assert_eq!(&dx32.as_f32_slice().unwrap()[1..], &[0.0, 1.0]);

    let x64 = Tensor::new(vec![f64::NAN, -2.0, 3.0], vec![3, 1]).unwrap();
    let dy64 = Tensor::new(vec![1.0; 3], vec![3, 1]).unwrap();
    assert!(forward(&x64, Activation::Relu)
        .unwrap()
        .as_f64_slice()
        .unwrap()[0]
        .is_nan());
    assert!(backward(&x64, &dy64, Activation::Relu)
        .unwrap()
        .as_f64_slice()
        .unwrap()[0]
        .is_nan());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn forward_and_adjoint_preserve_exact_rank_and_reject_equal_length_shape_mismatch() {
    let scalar = Tensor::new(vec![2.0], vec![]).unwrap();
    let scalar_gradient = Tensor::new(vec![3.0], vec![]).unwrap();
    let scalar_output = forward(&scalar, Activation::Relu).unwrap();
    let scalar_adjoint = backward(&scalar, &scalar_gradient, Activation::Relu).unwrap();
    assert!(scalar_output.shape().is_empty());
    assert!(scalar_adjoint.shape().is_empty());
    assert_eq!(scalar_adjoint.as_f64_slice().unwrap(), &[3.0]);

    let vector = Tensor::from_f32(vec![-2.0, 4.0], vec![2]).unwrap();
    let vector_gradient = Tensor::from_f32(vec![5.0, 6.0], vec![2]).unwrap();
    let vector_output = forward(&vector, Activation::Relu).unwrap();
    let vector_adjoint = backward(&vector, &vector_gradient, Activation::Relu).unwrap();
    assert_eq!(vector_output.shape(), &[2]);
    assert_eq!(vector_output.as_f32_slice().unwrap(), &[0.0, 4.0]);
    assert_eq!(vector_adjoint.shape(), &[2]);
    assert_eq!(vector_adjoint.as_f32_slice().unwrap(), &[0.0, 6.0]);

    let wrong_shape = Tensor::from_f32(vec![5.0, 6.0], vec![1, 2]).unwrap();
    assert!(matches!(
        backward(&vector, &wrong_shape, Activation::Relu),
        Err(ActivationError::GradientMismatch)
    ));
}
