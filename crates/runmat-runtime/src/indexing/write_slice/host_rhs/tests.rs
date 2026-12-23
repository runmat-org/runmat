use super::*;
use runmat_value::{IntValue, IntegerComplexStorage, IntegerStorage};

#[test]
fn borrowed_views_keep_native_identity_and_scalar_or_linear_order() {
    let source = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![u64::MAX, 9_007_199_254_740_993]),
            vec![1, 2],
        )
        .unwrap(),
    );
    let Value::Tensor(tensor) = &source else {
        unreachable!()
    };
    let view = HostRhs::multidimensional(&source, &[2, 1]).unwrap();
    let Source::Tensor(borrowed) = &view.source else {
        panic!("native source")
    };
    assert!(std::ptr::eq(*borrowed, tensor));
    for (ordinal, expected) in [u64::MAX, 9_007_199_254_740_993].into_iter().enumerate() {
        assert!(
            matches!(view.integer_at(ordinal), IntegerAssignmentValue::Exact(IntValue::U64(value)) if value == expected)
        );
    }
    let scalar = Value::Int(IntValue::U64(u64::MAX));
    let repeated = HostRhs::multidimensional(&scalar, &[2, 3]).unwrap();
    assert_eq!(repeated.len(), 6);
    for ordinal in 0..repeated.len() {
        assert!(matches!(
            repeated.integer_at(ordinal),
            IntegerAssignmentValue::Exact(IntValue::U64(u64::MAX))
        ));
    }
    assert_eq!(
        HostRhs::multidimensional(&scalar, &[1, 0]).unwrap().len(),
        0
    );
    assert!(HostRhs::multidimensional(&source, &[2, 2]).is_err());
}

#[test]
fn complex_integer_components_stay_native_without_component_batches() {
    let source = Value::ComplexTensor(
        ComplexTensor::new_integer(
            IntegerComplexStorage::new(
                IntegerStorage::U64(vec![u64::MAX]),
                IntegerStorage::U64(vec![9_007_199_254_740_993]),
            )
            .unwrap(),
            vec![1, 1],
        )
        .unwrap(),
    );
    let view = HostRhs::complex(&source, &[2, 2], false).unwrap();
    for ordinal in 0..view.len() {
        let value = view.complex_integer_at(ordinal);
        assert!(matches!(
            value.real,
            IntegerAssignmentValue::Exact(IntValue::U64(u64::MAX))
        ));
        assert!(matches!(
            value.imag,
            IntegerAssignmentValue::Exact(IntValue::U64(9_007_199_254_740_993))
        ));
    }
}
