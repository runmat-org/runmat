use super::*;
use runmat_builtins::DeepLearningInputKind;

#[test]
fn scalar_and_per_channel_alpha_scale_only_nonpositive_inputs() {
    let axes = AxisPlan::for_input("SSCB", DeepLearningInputKind::Image2d, &[1, 2, 2, 1]).unwrap();
    let input = Tensor::new(vec![-1.0, 3.0, -10.0, 0.0], vec![1, 2, 2, 1]).unwrap();
    let scalar = Tensor::new(vec![0.5], vec![1, 1]).unwrap();
    let y = forward(&input, &scalar, &axes).unwrap();
    assert_eq!(y.as_f64_slice().unwrap(), &[-0.5, 3.0, -5.0, 0.0]);
    let per_channel = Tensor::new(vec![0.5, 0.25], vec![1, 1, 2]).unwrap();
    let y = forward(&input, &per_channel, &axes).unwrap();
    assert_eq!(y.as_f64_slice().unwrap(), &[-0.5, 3.0, -2.5, 0.0]);
    assert!(admit(&axes, &[1, 1, 3], NumericDType::F64).is_err());
}
