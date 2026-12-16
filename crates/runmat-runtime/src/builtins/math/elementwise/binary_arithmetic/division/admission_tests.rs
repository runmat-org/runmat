use super::*;

#[test]
fn left_division_keeps_public_catalog_order_while_numerics_are_reversed() {
    let numerator = Value::Num(12.0);
    let denominator = Value::Num(3.0);
    let (left, right) =
        super::super::ldivide::DIVISION_CONTEXT.public_operands(&numerator, &denominator);
    assert!(std::ptr::eq(left, &denominator));
    assert!(std::ptr::eq(right, &numerator));
    let result = execute_host(
        super::super::ldivide::DIVISION_CONTEXT,
        numerator,
        denominator,
    )
    .expect("asymmetric left division witness");
    let Value::Num(quotient) = result else {
        panic!("scalar quotient");
    };
    assert_eq!(quotient, 4.0);
}

#[test]
fn division_scalar_admission_requires_one_element_for_host_and_resident() {
    let owner = runmat_accelerate_api::test_support::TestAllocationOwner::new();
    for (shape, scalar) in [(vec![1, 1], true), (vec![0, 1], false), (vec![2, 1], false)] {
        let host =
            runmat_value::Tensor::new(vec![0.0; shape.iter().product()], shape.clone()).unwrap();
        let resident = owner
            .allocate_zeroed(
                shape,
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .unwrap();
        assert_eq!(operand_is_scalar(&Value::Tensor(host)), scalar);
        assert_eq!(
            operand_is_scalar(&Value::GpuTensor(resident.handle)),
            scalar
        );
    }
}
