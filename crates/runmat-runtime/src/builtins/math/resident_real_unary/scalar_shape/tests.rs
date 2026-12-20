use super::*;
use runmat_value::{IntValue, IntegerStorage};

#[test]
fn elementwise_scalar_shape_preserves_class_and_rejects_wrong_counts() {
    let Value::Tensor(integer) =
        preserve_elementwise_scalar_shape(Value::Int(IntValue::I16(7)), &[1, 1, 1], "fixture")
            .unwrap()
    else {
        panic!("typed tensor expected");
    };
    assert_eq!(integer.shape(), &[1, 1, 1]);
    assert_eq!(
        integer.integer_storage(),
        Some(&IntegerStorage::I16(vec![7]))
    );
    let Value::ComplexTensor(complex) =
        preserve_elementwise_scalar_shape(Value::Complex(0.0, 2.0), &[1, 1, 1], "fixture").unwrap()
    else {
        panic!("complex tensor expected");
    };
    assert_eq!(complex.shape(), &[1, 1, 1]);
    assert_eq!(complex.materialize_f64(), vec![(0.0, 2.0)]);
    let Value::Tensor(single) = preserve_elementwise_scalar_shape(
        Value::Tensor(Tensor::from_f32(vec![0.5], vec![1, 1]).unwrap()),
        &[1, 1, 1],
        "fixture",
    )
    .unwrap() else {
        panic!("Single tensor expected");
    };
    assert_eq!(single.shape(), &[1, 1, 1]);
    assert_eq!(single.numeric_dtype(), runmat_value::NumericDType::F32);
    let Value::ComplexTensor(single) = preserve_elementwise_scalar_shape(
        Value::ComplexTensor(ComplexTensor::from_f32(vec![(0.5, 1.0)], vec![1, 1]).unwrap()),
        &[1, 1, 1],
        "fixture",
    )
    .unwrap() else {
        panic!("complex Single tensor expected");
    };
    assert_eq!(single.shape(), &[1, 1, 1]);
    assert_eq!(single.numeric_dtype(), runmat_value::NumericDType::F32);
    let Value::LogicalArray(logical) = preserve_elementwise_scalar_shape(
        Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
        &[1, 1, 1],
        "fixture",
    )
    .unwrap() else {
        panic!("logical array expected");
    };
    assert_eq!(logical.shape, vec![1, 1, 1]);
    assert_eq!(logical.data, vec![1]);
    for shape in [vec![0, 1], vec![2, 1], vec![usize::MAX, 2]] {
        let error =
            preserve_elementwise_scalar_shape(Value::Num(1.0), &shape, "fixture").unwrap_err();
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    }
    let output = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
    let Value::Tensor(unmodified) =
        preserve_elementwise_scalar_shape(output, &[2, 1], "fixture").unwrap()
    else {
        panic!("existing carrier retained");
    };
    assert_eq!(unmodified.shape(), &[1, 2]);
}
