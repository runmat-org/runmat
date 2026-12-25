use super::*;
use runmat_value::IntegerStorage;

#[test]
fn numeric_input_wraps_scalar_num() {
    let NumericInput::Host(tensor) = NumericInput::from_value(Value::Num(2.5), "plot").unwrap()
    else {
        panic!("expected host tensor")
    };
    assert_eq!(tensor.materialize_f64(), vec![2.5]);
    assert_eq!(tensor.shape(), [1]);
}

#[test]
fn numeric_input_len_reads_typed_integer_storage_without_mirror() {
    let tensor =
        Tensor::new_integer(IntegerStorage::I16(vec![1, 2, 3]), vec![1, 3]).expect("tensor");

    let input = NumericInput::from_value(Value::Tensor(tensor), "plot").unwrap();

    assert_eq!(input.len(), 3);
}

#[test]
fn numeric_input_preserves_wide_typed_integer_scalar() {
    use runmat_value::IntValue;
    for scalar in [
        IntValue::I8(7),
        IntValue::I16(7),
        IntValue::I32(7),
        IntValue::I64(-9_007_199_254_740_993),
        IntValue::U8(7),
        IntValue::U16(7),
        IntValue::U32(7),
        IntValue::U64(9_007_199_254_740_993),
    ] {
        let value = Value::Int(scalar.clone());
        let Value::Tensor(x) = NumericInput::implicit_x(&value, "plot", 1).unwrap() else {
            panic!("implicit axis")
        };
        assert_eq!(x.materialize_f64(), vec![1.0]);
        let NumericInput::Host(y) = NumericInput::from_value(value, "plot").unwrap() else {
            panic!("host scalar")
        };
        assert_eq!(
            y.integer_storage(),
            Some(&IntegerStorage::from_scalar(scalar))
        );
    }
    let wide = 9_007_199_254_740_993_u64;
    let NumericInput::Host(tensor) =
        NumericInput::from_value(Value::Int(runmat_value::IntValue::U64(wide)), "plot").unwrap()
    else {
        panic!("expected host tensor")
    };

    assert_eq!(
        tensor.integer_storage(),
        Some(&IntegerStorage::U64(vec![wide]))
    );
}
