use super::*;
#[test]
fn boundaries_nan_and_single_values_are_classified_without_rounding() {
    for (values, predicate, expected) in [
        (
            vec![-0.0, f64::INFINITY],
            RealUnaryPredicate::Nonnegative,
            RealUnaryClassification::Inside,
        ),
        (
            vec![-1.0, 0.0],
            RealUnaryPredicate::AtLeastMinusOne,
            RealUnaryClassification::Inside,
        ),
        (
            vec![0.0, f64::NAN],
            RealUnaryPredicate::Nonnegative,
            RealUnaryClassification::Indeterminate,
        ),
        (
            vec![f64::NAN, -1e-300],
            RealUnaryPredicate::Nonnegative,
            RealUnaryClassification::Outside,
        ),
    ] {
        let tensor = Tensor::new(values, vec![1, 2]).unwrap();
        assert_eq!(
            classify_tensor(&tensor, predicate, None, "classification test").unwrap(),
            expected
        );
    }
    let tensor = Tensor::from_f32(vec![-f32::MIN_POSITIVE], vec![1, 1]).unwrap();
    assert_eq!(
        classify_tensor(
            &tensor,
            RealUnaryPredicate::Nonnegative,
            None,
            "classification test"
        )
        .unwrap(),
        RealUnaryClassification::Outside
    );
}
