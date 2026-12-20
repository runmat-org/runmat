use super::*;
use runmat_value::NumericDType;

#[test]
fn canonical_scalars_and_complex_promotion() {
    for (spec, input, expected) in [
        (&asind::SPEC, 1.0, 90.0),
        (&acosd::SPEC, 0.0, 90.0),
        (&atand::SPEC, 1.0, 45.0),
        (&asecd::SPEC, 1.0, 0.0),
        (&acscd::SPEC, 1.0, 90.0),
        (&acotd::SPEC, 0.0, 90.0),
    ] {
        let result = futures::executor::block_on(execute(spec, Value::Num(input))).unwrap();
        let Value::Num(actual) = result else {
            panic!("{} returned a non-real scalar", spec.name)
        };
        assert!((actual - expected).abs() < 1e-12, "{}", spec.name);
    }
    for (spec, input) in [
        (&asind::SPEC, 2.0),
        (&acosd::SPEC, 2.0),
        (&asecd::SPEC, 0.5),
        (&acscd::SPEC, 0.5),
    ] {
        let result = futures::executor::block_on(execute(spec, Value::Num(input))).unwrap();
        assert!(
            matches!(result, Value::Complex(_, _)),
            "{} must promote",
            spec.name
        );
    }
}

#[test]
fn single_and_complex_array_shapes_are_preserved() {
    let input = Value::Tensor(Tensor::from_f32(vec![-1.0, 0.0, 1.0], vec![1, 3]).unwrap());
    let result = futures::executor::block_on(execute(&atand::SPEC, input)).unwrap();
    let Value::Tensor(result) = result else {
        panic!("single real array")
    };
    assert_eq!(result.shape(), &[1, 3]);
    assert_eq!(result.numeric_dtype(), NumericDType::F32);

    let input = Value::ComplexTensor(
        ComplexTensor::from_f32(vec![(1.0, 1.0), (0.0, -1.0)], vec![1, 2]).unwrap(),
    );
    let result = futures::executor::block_on(execute(&acotd::SPEC, input)).unwrap();
    let Value::ComplexTensor(result) = result else {
        panic!("single complex array")
    };
    assert_eq!(result.shape(), &[1, 2]);
    assert_eq!(result.numeric_dtype(), NumericDType::F32);
}
