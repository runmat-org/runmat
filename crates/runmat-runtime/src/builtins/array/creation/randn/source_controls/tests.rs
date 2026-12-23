use super::*;
use crate::execution::RuntimeExecutionService;
use runmat_value::{ComplexTensor, Tensor};
use std::rc::Rc;

fn context() -> RuntimeContext {
    RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
}

#[cfg(target_pointer_width = "64")]
#[test]
fn selected_source_preserves_exact_integer_size_and_native_class() {
    let wide = IntValue::U64(9_007_199_254_740_993);
    let args = [
        ValueControlRef::Integer(&wide),
        ValueControlRef::Scalar(ScalarLiteral::F64Bits(1.0_f64.to_bits())),
        ValueControlRef::Text("single"),
    ];
    let description = describe_borrowed_source(
        &context(),
        args.len(),
        &|index| args.get(index).copied(),
        &[9_007_199_254_740_993, 1],
    )
    .expect("exact uint64 dimension and single class");
    assert_eq!(description.dtype, NumericDType::F32);
    assert!(!description.complex);
    assert!(describe_borrowed_source(
        &context(),
        args.len(),
        &|index| args.get(index).copied(),
        &[9_007_199_254_740_992, 1]
    )
    .is_none());
}

#[test]
fn selected_source_declines_extension_and_invalid_controls() {
    let column = Tensor::new(vec![2.0, 1.0], vec![2, 1]).expect("column sizes");
    let column_value = Value::Tensor(column);
    let args = [ValueControlRef::Borrowed(&column_value)];
    assert!(
        describe_borrowed_source(&context(), 1, &|index| args.get(index).copied(), &[2, 1])
            .is_none()
    );
    let invalid = [ValueControlRef::Scalar(ScalarLiteral::F64Bits(
        1.5_f64.to_bits(),
    ))];
    assert!(
        describe_borrowed_source(&context(), 1, &|index| invalid.get(index).copied(), &[1, 1])
            .is_none()
    );
}

#[test]
fn borrowed_description_keeps_randn_shape_class_and_option_precedence() {
    let context = context();
    let default = [Value::Num(2.0)];
    let source = describe_borrowed_source(
        &context,
        default.len(),
        &|index| default.get(index).map(ValueControlRef::Borrowed),
        &[2, 2],
    )
    .expect("default double source");
    assert_eq!(source.dtype, NumericDType::F64);
    assert!(!source.complex);

    let single = [Value::Num(2.0), Value::Num(1.0), Value::from("single")];
    let source = describe_borrowed_source(
        &context,
        single.len(),
        &|index| single.get(index).map(ValueControlRef::Borrowed),
        &[2, 1],
    )
    .expect("explicit single source");
    assert_eq!(source.dtype, NumericDType::F32);
    assert!(!source.complex);

    let prototype =
        ComplexTensor::from_f32(vec![(0.0, 0.0); 2], vec![2, 1]).expect("complex single prototype");
    let complex = [
        Value::Num(2.0),
        Value::Num(1.0),
        Value::from("like"),
        Value::ComplexTensor(prototype),
    ];
    let source = describe_borrowed_source(
        &context,
        complex.len(),
        &|index| complex.get(index).map(ValueControlRef::Borrowed),
        &[2, 1],
    )
    .expect("complex class is described before execution declines it");
    assert_eq!(source.dtype, NumericDType::F32);
    assert!(source.complex);

    let explicit_gpu = [Value::from("gpuArray")];
    assert!(describe_borrowed_source(
        &context,
        explicit_gpu.len(),
        &|index| explicit_gpu.get(index).map(ValueControlRef::Borrowed),
        &[1, 1]
    )
    .is_none());
}
