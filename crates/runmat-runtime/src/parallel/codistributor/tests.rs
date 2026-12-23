use runmat_value::{IntValue, IntegerStorage};

use super::*;

#[test]
fn one_dimensional_resolution_preserves_exact_partition_lengths() {
    let distributor = one_dimensional(crate::call::FunctionArgumentView::from_slice(&[
        Value::Int(IntValue::U32(2)),
        vector_value(vec![1, 2, u64::MAX - 3]),
        vector_value(vec![4, u64::MAX]),
    ]))
    .expect("typed constructor");
    assert_eq!(
        resolve(&distributor, &[4, u64::MAX], LabCount(3)).unwrap(),
        DistributionScheme::OneDimensional {
            dimension: 2,
            partition: vec![1, 2, u64::MAX - 3],
        }
    );
}

#[test]
fn structural_double_inputs_must_be_exact_integers() {
    let beyond_flintmax = Value::Num(9_007_199_254_740_994.0);
    let error = one_dimensional(crate::call::FunctionArgumentView::from_slice(&[
        beyond_flintmax,
    ]))
    .unwrap_err();
    assert!(error
        .to_string()
        .contains("exactly representable nonnegative integers"));

    let tensor = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).unwrap(),
    );
    assert!(
        one_dimensional(crate::call::FunctionArgumentView::from_slice(&[
            Value::Int(IntValue::U32(1)),
            tensor
        ]))
        .is_ok()
    );
}

#[test]
fn generic_factory_preserves_scheme_identity_and_completeness() {
    let default =
        factory(crate::call::FunctionArgumentView::from_slice(&[])).expect("default codistributor");
    assert!(matches!(
        default,
        Value::Object(ref object) if object.class_name().is(ONE_DIMENSIONAL_CLASS)
    ));
    assert!(!is_complete(&default).unwrap());

    let two_dimensional = factory(crate::call::FunctionArgumentView::from_slice(&[
        Value::String("2dbc".into()),
        vector_value(vec![1, 2]),
        Value::Int(IntValue::U32(8)),
    ]))
    .expect("generic 2dbc codistributor");
    assert!(matches!(
        two_dimensional,
        Value::Object(ref object) if object.class_name().is(TWO_DIMENSIONAL_CLASS)
    ));
    assert!(!is_complete(&two_dimensional).unwrap());

    let complete = one_dimensional(crate::call::FunctionArgumentView::from_slice(&[
        Value::Int(IntValue::U32(1)),
        vector_value(vec![2, 2]),
        vector_value(vec![4, 3]),
    ]))
    .unwrap();
    assert!(is_complete(&complete).unwrap());
    assert!(factory(crate::call::FunctionArgumentView::from_slice(&[
        Value::String("cyclic".into())
    ]))
    .is_err());
}

#[test]
fn declared_shape_partition_and_grid_are_validated_together() {
    let wrong_partition = one_dimensional(crate::call::FunctionArgumentView::from_slice(&[
        Value::Int(IntValue::U32(2)),
        vector_value(vec![2, 2]),
        vector_value(vec![4, 5]),
    ]))
    .unwrap();
    assert!(resolve(&wrong_partition, &[4, 5], LabCount(2)).is_err());

    let wrong_shape = one_dimensional(crate::call::FunctionArgumentView::from_slice(&[
        Value::Int(IntValue::U32(2)),
        vector_value(vec![2, 3]),
        vector_value(vec![4, 6]),
    ]))
    .unwrap();
    assert!(resolve(&wrong_shape, &[4, 5], LabCount(2)).is_err());

    let wrong_grid = two_dimensional(crate::call::FunctionArgumentView::from_slice(&[
        vector_value(vec![2, 2]),
        Value::Int(IntValue::U32(1)),
    ]))
    .unwrap();
    assert!(resolve(&wrong_grid, &[4, 4], LabCount(3)).is_err());
}

#[test]
fn schemes_without_public_codistributor_forms_are_not_stringified() {
    assert!(from_scheme(&DistributionScheme::Replicated, &[2, 2]).is_err());
    assert!(from_scheme(&DistributionScheme::Cyclic { dimension: 1 }, &[2, 2]).is_err());
}
