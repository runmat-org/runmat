//! Callable spellings of the shared bytecode/native unary operator engine.
use crate::execution::RootedValue;
use crate::unary_arithmetic::{evaluate_in_context, UnaryArithmeticOperation};
use crate::BuiltinResult;
use runmat_value::Value;

#[runmat_macros::runtime_builtin(
    name = "uplus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn uplus_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    unary(runtime.as_ref(), UnaryArithmeticOperation::Plus, value).await
}

#[runmat_macros::runtime_builtin(
    name = "uminus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn uminus_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    unary(runtime.as_ref(), UnaryArithmeticOperation::Minus, value).await
}

async fn unary(
    runtime: Option<&crate::context::RuntimeContext>,
    operation: UnaryArithmeticOperation,
    value: Value,
) -> BuiltinResult<RootedValue> {
    validate_call_outputs(runtime, operation)?;
    evaluate_in_context(runtime, operation, value).await
}

fn validate_call_outputs(
    runtime: Option<&crate::context::RuntimeContext>,
    operation: UnaryArithmeticOperation,
) -> BuiltinResult<()> {
    if crate::output_count::current_output_count_in(runtime).is_some_and(|count| count > 1) {
        let name = match operation {
            UnaryArithmeticOperation::Plus => "uplus",
            UnaryArithmeticOperation::Minus => "uminus",
        };
        return Err(
            crate::build_runtime_error(format!("{name}: expected at most one output"))
                .with_builtin(name)
                .with_identifier(format!("RunMat:{name}:TooManyOutputs"))
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .build(),
        );
    }
    Ok(())
}

async fn temporal_method(
    runtime: Option<&crate::context::RuntimeContext>,
    operation: UnaryArithmeticOperation,
    value: Value,
    calendar: bool,
) -> BuiltinResult<RootedValue> {
    validate_call_outputs(runtime, operation)?;
    crate::unary_arithmetic::temporal::evaluate(runtime, operation, value, calendar).await
}

#[runmat_macros::runtime_builtin(
    name = "duration.uplus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn duration_uplus(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    temporal_method(
        runtime.as_ref(),
        UnaryArithmeticOperation::Plus,
        value,
        false,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "duration.uminus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn duration_uminus(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    temporal_method(
        runtime.as_ref(),
        UnaryArithmeticOperation::Minus,
        value,
        false,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "calendarDuration.uplus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn calendar_duration_uplus(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    temporal_method(
        runtime.as_ref(),
        UnaryArithmeticOperation::Plus,
        value,
        true,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "calendarDuration.uminus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn calendar_duration_uminus(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    temporal_method(
        runtime.as_ref(),
        UnaryArithmeticOperation::Minus,
        value,
        true,
    )
    .await
}

async fn tabular_method(
    runtime: Option<&crate::context::RuntimeContext>,
    operation: UnaryArithmeticOperation,
    value: Value,
    expected: runmat_types::StaticClassIdentity,
) -> BuiltinResult<RootedValue> {
    validate_call_outputs(runtime, operation)?;
    if !matches!(&value, Value::Object(object) if object.is_class(expected)) {
        return Err(crate::build_runtime_error(
            "tabular unary operation: incorrect receiver class",
        )
        .with_identifier("RunMat:UnaryTable:InvalidInput")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build());
    }
    crate::unary_arithmetic::tabular::evaluate(runtime, operation, value).await
}

#[runmat_macros::runtime_builtin(
    name = "table.uplus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn table_uplus(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    tabular_method(
        runtime.as_ref(),
        UnaryArithmeticOperation::Plus,
        value,
        runmat_types::standard::TABLE,
    )
    .await
}
#[runmat_macros::runtime_builtin(
    name = "table.uminus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn table_uminus(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    tabular_method(
        runtime.as_ref(),
        UnaryArithmeticOperation::Minus,
        value,
        runmat_types::standard::TABLE,
    )
    .await
}
#[runmat_macros::runtime_builtin(
    name = "timetable.uplus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn timetable_uplus(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    tabular_method(
        runtime.as_ref(),
        UnaryArithmeticOperation::Plus,
        value,
        runmat_types::standard::TIMETABLE,
    )
    .await
}
#[runmat_macros::runtime_builtin(
    name = "timetable.uminus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn timetable_uminus(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    tabular_method(
        runtime.as_ref(),
        UnaryArithmeticOperation::Minus,
        value,
        runmat_types::standard::TIMETABLE,
    )
    .await
}

#[cfg(test)]
mod tests {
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
}
