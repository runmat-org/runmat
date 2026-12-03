use super::*;
use futures::executor::block_on;
use runmat_value::{IntValue, Tensor};

#[test]
fn callable_unary_preserves_shape_class_and_saturates_signed_minimum() {
    let input = Value::Tensor(Tensor::from_f32(vec![1.0, -2.0], vec![2, 1]).unwrap());
    assert_eq!(block_on(uplus_builtin(None, input.clone())).unwrap(), input);
    let output = block_on(uminus_builtin(None, input)).unwrap();
    let Value::Tensor(output) = &*output else {
        panic!("single tensor")
    };
    assert_eq!(output.shape(), vec![2, 1]);
    assert_eq!(output.numeric_dtype(), runmat_value::NumericDType::F32);
    assert_eq!(output.materialize_f64(), vec![-1.0, 2.0]);
    assert_eq!(
        block_on(uminus_builtin(None, Value::Int(IntValue::I8(i8::MIN)))).unwrap(),
        Value::Int(IntValue::I8(i8::MAX))
    );
    assert_eq!(
        block_on(uminus_builtin(None, Value::Int(IntValue::U64(u64::MAX)))).unwrap(),
        Value::Int(IntValue::U64(0))
    );
}

#[test]
fn callable_forms_reject_excess_outputs_and_unsupported_text() {
    assert!(block_on(uplus_builtin(None, Value::from("text"))).is_err());
    assert!(block_on(uminus_builtin(None, Value::from("text"))).is_err());
    let _outputs = crate::output_count::push_output_count(Some(2)).unwrap();
    assert_eq!(
        block_on(uplus_builtin(None, Value::Num(1.0)))
            .unwrap_err()
            .identifier(),
        Some("RunMat:uplus:TooManyOutputs")
    );
    assert_eq!(
        block_on(uminus_builtin(None, Value::Num(1.0)))
            .unwrap_err()
            .identifier(),
        Some("RunMat:uminus:TooManyOutputs")
    );

    let context = || {
        crate::context::RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ))
    };
    let selected = context();
    let foreign = context();
    let _foreign = foreign.enter();
    let _foreign_outputs = crate::output_count::push_output_count(Some(2)).unwrap();
    assert_eq!(
        block_on(uplus_builtin(Some(selected.clone()), Value::Num(3.0))).unwrap(),
        Value::Num(3.0)
    );
    let _selected_outputs = {
        let _selected = selected.enter();
        crate::output_count::push_output_count(Some(2)).unwrap()
    };
    let error = block_on(temporal_method(
        Some(&selected),
        UnaryArithmeticOperation::Plus,
        Value::Num(3.0),
        false,
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:uplus:TooManyOutputs"));
    let error = block_on(tabular_method(
        Some(&selected),
        UnaryArithmeticOperation::Minus,
        Value::Num(3.0),
        runmat_types::standard::TABLE,
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:uminus:TooManyOutputs"));
}

#[test]
fn callable_forms_promote_logical_and_utf16_character_code_units() {
    assert_eq!(
        block_on(uplus_builtin(None, Value::Bool(true))).unwrap(),
        Value::Num(1.0)
    );
    assert_eq!(
        block_on(uminus_builtin(None, Value::Bool(true))).unwrap(),
        Value::Num(-1.0)
    );
    for (minus, expected) in [
        (false, vec![65.0, 55357.0, 56832.0]),
        (true, vec![-65.0, -55357.0, -56832.0]),
    ] {
        let input = Value::CharArray(runmat_value::CharArray::new_row("A😀"));
        let result = if minus {
            block_on(uminus_builtin(None, input))
        } else {
            block_on(uplus_builtin(None, input))
        }
        .unwrap();
        let Value::Tensor(tensor) = &*result else {
            panic!("double character codes")
        };
        assert_eq!(tensor.shape(), vec![1, 3]);
        assert_eq!(tensor.numeric_dtype(), runmat_value::NumericDType::F64);
        assert_eq!(tensor.materialize_f64(), expected);
    }
}
