use super::*;
use runmat_builtins::DeepLearningInputKind;

#[test]
fn complex_centering_preserves_batch_first_physical_order() {
    let shape = vec![2, 2, 1, 2];
    let axes = AxisPlan::for_input("BSSC", DeepLearningInputKind::Image2d, &shape).unwrap();
    let data = HostValue::Complex(
        ComplexTensor::from_f32(
            (0..8)
                .map(|index| (index as f32, index as f32 + 10.0))
                .collect(),
            shape.clone(),
        )
        .unwrap(),
    );
    let mean = Value::ComplexTensor(
        ComplexTensor::new(vec![(1.0, -2.0), (3.0, 4.0)], vec![1, 1, 2]).unwrap(),
    );
    let dimension = Value::string("auto");
    let plan = FixedImageNormalization::centered(
        ImageStatistic::admit(&mean, &dimension, &axes, true, "Mean", "test").unwrap(),
        None,
    );
    let HostValue::Complex(output) =
        futures::executor::block_on(plan.apply(data, None, "test")).unwrap()
    else {
        panic!("complex image domain must be kept")
    };
    assert_eq!(output.shape(), shape);
    assert_eq!(
        output.as_f32_slice().unwrap(),
        &[
            ComplexElement(-1.0, 12.0),
            ComplexElement(0.0, 13.0),
            ComplexElement(1.0, 14.0),
            ComplexElement(2.0, 15.0),
            ComplexElement(1.0, 10.0),
            ComplexElement(2.0, 11.0),
            ComplexElement(3.0, 12.0),
            ComplexElement(4.0, 13.0),
        ]
    );
}
