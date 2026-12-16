use super::*;
use runmat_builtins::DeepLearningInputKind;

#[test]
fn offset_broadcasts_as_scalar_channel_or_observation() {
    let axes = AxisPlan::for_input("SSCB", DeepLearningInputKind::Image2d, &[1, 2, 2, 2]).unwrap();
    let input = Tensor::new((1..=8).map(f64::from).collect(), vec![1, 2, 2, 2]).unwrap();
    let scalar = Tensor::new(vec![-1.0], vec![1, 1]).unwrap();
    let y = forward(&input, 2.0, &scalar, &axes).unwrap();
    assert_eq!(y.as_f64_slice().unwrap()[..3], [1.0, 3.0, 5.0]);
    let channel = Tensor::new(vec![10.0, 20.0], vec![1, 1, 2]).unwrap();
    let y = forward(&input, 1.0, &channel, &axes).unwrap();
    assert_eq!(
        y.as_f64_slice().unwrap(),
        &[11.0, 12.0, 23.0, 24.0, 15.0, 16.0, 27.0, 28.0]
    );
    let full = Tensor::new(vec![-1.0, -2.0, -3.0, -4.0], vec![1, 2, 2]).unwrap();
    let y = forward(&input, 1.0, &full, &axes).unwrap();
    assert_eq!(
        y.as_f64_slice().unwrap(),
        &[0.0, 0.0, 0.0, 0.0, 4.0, 4.0, 4.0, 4.0]
    );
    assert!(admit(&axes, &[1, 3], NumericDType::F64).is_err());
    let dx = backward(&input, 0.5).unwrap();
    assert_eq!(dx.as_f64_slice().unwrap()[1], 1.0);
}
