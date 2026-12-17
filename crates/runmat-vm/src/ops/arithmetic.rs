use crate::interpreter::errors::mex;
use crate::interpreter::stack::pop2;
use runmat_runtime::builtins::common::shape::is_scalar_shape;
use runmat_runtime::execution::RootedValue;
use runmat_runtime::object::dispatch::OperatorMethodDispatch;
use runmat_runtime::RuntimeError;
use runmat_value::Value;
use std::future::Future;

fn reject_typed_complex_integer_arithmetic(values: &[&Value]) -> Result<(), RuntimeError> {
    if values.iter().any(
        |value| matches!(value, Value::ComplexTensor(tensor) if tensor.integer_storage().is_some()),
    ) {
        return Err(mex(
            "ComplexIntegerArithmetic",
            "complex integer arithmetic is not supported",
        ));
    }
    Ok(())
}

/// Project the stored scalar only after declared operator overloads decline.
pub(super) fn primitive_operand(value: &Value) -> Result<Value, RuntimeError> {
    use runmat_value::NumericScalar;
    if let Value::ObjectArray(array) = value {
        return Ok(
            runmat_runtime::object::resolve::numeric_array_operand(array)?
                .unwrap_or_else(|| value.clone()),
        );
    }
    let Value::Object(object) = value else {
        return Ok(value.clone());
    };
    match object.numeric_base() {
        None => Ok(value.clone()),
        Some(NumericScalar::F64(x)) => Ok(Value::Num(x)),
        Some(NumericScalar::F32(x)) => runmat_value::Tensor::from_f32(vec![x], vec![1, 1])
            .map(Value::Tensor)
            .map_err(|message| mex("NumericBase", &message)),
        Some(x) => x
            .into_int_value()
            .map(Value::Int)
            .ok_or_else(|| mex("NumericBase", "invalid numeric base")),
    }
}

pub async fn add<CM, CMFut, RM, RMFut, F, FFut>(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    call_method: CM,
    right_method: RM,
    fallback: F,
) -> Result<(), RuntimeError>
where
    CM: FnMut(Value, &'static str, Value) -> CMFut,
    CMFut: Future<Output = Result<OperatorMethodDispatch, RuntimeError>>,
    RM: FnMut(Value, Value, &'static str) -> RMFut,
    RMFut: Future<Output = Result<OperatorMethodDispatch, RuntimeError>>,
    F: FnMut(Value, Value) -> FFut,
    FFut: Future<Output = Result<RootedValue, RuntimeError>>,
{
    binary_method_ordered(stack, "plus", call_method, right_method, fallback).await
}

pub async fn sub<CM, CMFut, RM, RMFut, F, FFut>(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    call_method: CM,
    right_method: RM,
    fallback: F,
) -> Result<(), RuntimeError>
where
    CM: FnMut(Value, &'static str, Value) -> CMFut,
    CMFut: Future<Output = Result<OperatorMethodDispatch, RuntimeError>>,
    RM: FnMut(Value, Value, &'static str) -> RMFut,
    RMFut: Future<Output = Result<OperatorMethodDispatch, RuntimeError>>,
    F: FnMut(Value, Value) -> FFut,
    FFut: Future<Output = Result<RootedValue, RuntimeError>>,
{
    binary_method_ordered(stack, "minus", call_method, right_method, fallback).await
}

pub async fn mul<CM, CMFut, RM, RMFut, F, FFut, RT>(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    mut call_method: CM,
    mut right_method: RM,
    mut fallback: F,
    mut retire: RT,
) -> Result<(), RuntimeError>
where
    CM: FnMut(Value, &'static str, Value) -> CMFut,
    CMFut: Future<Output = Result<OperatorMethodDispatch, RuntimeError>>,
    RM: FnMut(Value, Value, &'static str) -> RMFut,
    RMFut: Future<Output = Result<OperatorMethodDispatch, RuntimeError>>,
    F: FnMut(Value, Value) -> FFut,
    FFut: Future<Output = Result<RootedValue, RuntimeError>>,
    RT: FnMut([Option<Value>; 2]) -> Result<(), RuntimeError>,
{
    let (a, b) = pop2(stack)?;
    let _input_roots = crate::call::root_values([&a, &b])?;
    reject_typed_complex_integer_arithmetic(&[&a, &b])?;
    let result = match (&a, &b) {
        (Value::Object(_) | Value::ObjectArray(_), _) => {
            match call_method(a.clone(), "mtimes", b.clone()).await? {
                Some(value) => value,
                None => fallback(primitive_operand(&a)?, primitive_operand(&b)?).await?,
            }
        }
        (_, Value::Object(_) | Value::ObjectArray(_)) => {
            match right_method(a.clone(), b.clone(), "mtimes").await? {
                Some(value) => value,
                None => fallback(primitive_operand(&a)?, primitive_operand(&b)?).await?,
            }
        }
        _ => fallback(primitive_operand(&a)?, primitive_operand(&b)?).await?,
    };
    retire([Some(a), Some(b)])?;
    result.with_owned(|value| stack.try_push(value))
}

pub async fn binary_method_ordered<CM, CMFut, RM, RMFut, F, FFut>(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    method: &'static str,
    mut call_method: CM,
    mut call_right_method: RM,
    mut fallback: F,
) -> Result<(), RuntimeError>
where
    CM: FnMut(Value, &'static str, Value) -> CMFut,
    CMFut: Future<Output = Result<OperatorMethodDispatch, RuntimeError>>,
    RM: FnMut(Value, Value, &'static str) -> RMFut,
    RMFut: Future<Output = Result<OperatorMethodDispatch, RuntimeError>>,
    F: FnMut(Value, Value) -> FFut,
    FFut: Future<Output = Result<RootedValue, RuntimeError>>,
{
    let (a, b) = pop2(stack)?;
    let _input_roots = crate::call::root_values([&a, &b])?;
    reject_typed_complex_integer_arithmetic(&[&a, &b])?;
    let result = match (&a, &b) {
        (Value::Object(_) | Value::ObjectArray(_), _) => {
            match call_method(a.clone(), method, b.clone()).await? {
                Some(value) => value,
                None => fallback(primitive_operand(&a)?, primitive_operand(&b)?).await?,
            }
        }
        (_, Value::Object(_) | Value::ObjectArray(_)) => {
            match call_right_method(a.clone(), b.clone(), method).await? {
                Some(value) => value,
                None => fallback(primitive_operand(&a)?, primitive_operand(&b)?).await?,
            }
        }
        _ => fallback(primitive_operand(&a)?, primitive_operand(&b)?).await?,
    };
    result.with_owned(|value| stack.try_push(value))
}

pub async fn binary_fallback<F, FFut>(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    mut fallback: F,
) -> Result<(), RuntimeError>
where
    F: FnMut(Value, Value) -> FFut,
    FFut: Future<Output = Result<RootedValue, RuntimeError>>,
{
    let (a, b) = pop2(stack)?;
    let _input_roots = crate::call::root_values([&a, &b])?;
    reject_typed_complex_integer_arithmetic(&[&a, &b])?;
    fallback(a, b)
        .await?
        .with_owned(|value| stack.try_push(value))
}

pub async fn power<CM, CMFut, RM, RMFut, F, FFut>(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    call_method: CM,
    call_right_method: RM,
    fallback: F,
) -> Result<(), RuntimeError>
where
    CM: FnMut(Value, &'static str, Value) -> CMFut,
    CMFut: Future<Output = Result<OperatorMethodDispatch, RuntimeError>>,
    RM: FnMut(Value, Value, &'static str) -> RMFut,
    RMFut: Future<Output = Result<OperatorMethodDispatch, RuntimeError>>,
    F: FnMut(Value, Value) -> FFut,
    FFut: Future<Output = Result<RootedValue, RuntimeError>>,
{
    binary_method_ordered(stack, "power", call_method, call_right_method, fallback).await
}

pub async fn unary<UF, UFut>(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    mut op: UF,
) -> Result<(), RuntimeError>
where
    UF: FnMut(Value) -> UFut,
    UFut: Future<Output = Result<RootedValue, RuntimeError>>,
{
    let value = stack
        .pop()
        .ok_or(mex("StackUnderflow", "stack underflow"))?;
    let _input_roots = crate::call::root_values([&value])?;
    op(value).await?.with_owned(|result| stack.try_push(result))
}

pub async fn unary_arithmetic<UF, UFut>(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    mut op: UF,
) -> Result<(), RuntimeError>
where
    UF: FnMut(Value) -> UFut,
    UFut: Future<Output = Result<runmat_runtime::execution::RootedValue, RuntimeError>>,
{
    let value = stack
        .pop()
        .ok_or(mex("StackUnderflow", "stack underflow"))?;
    reject_typed_complex_integer_arithmetic(&[&value])?;
    let _input_roots = crate::call::root_values([&value])?;
    op(value).await?.with_owned(|result| stack.try_push(result))
}

/// Retain the moved VM operand until a selected host kernel has finished
/// reading it, then hand the original owner to the route before publishing the
/// rooted result. Unary plus aliases its argument and therefore passes no
/// retired owner; its empty batch still advances the source-ordered carrier.
pub async fn unary_arithmetic_with_retirement<UF, UFut, RT>(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    retain_operand: bool,
    mut op: UF,
    mut retire: RT,
) -> Result<(), RuntimeError>
where
    UF: FnMut(Value) -> UFut,
    UFut: Future<Output = Result<runmat_runtime::execution::RootedValue, RuntimeError>>,
    RT: FnMut([Option<Value>; 2]) -> Result<(), RuntimeError>,
{
    let value = stack
        .pop()
        .ok_or(mex("StackUnderflow", "stack underflow"))?;
    reject_typed_complex_integer_arithmetic(&[&value])?;
    let _input_roots = crate::call::root_values([&value])?;
    let (argument, retired) = if retain_operand {
        (value.clone(), Some(value))
    } else {
        (value, None)
    };
    let result = op(argument).await?;
    retire([retired, None])?;
    result.with_owned(|result| stack.try_push(result))
}

pub fn is_scalarish_for_division(value: &Value) -> bool {
    match value {
        Value::Int(_)
        | Value::Num(_)
        | Value::Complex(_, _)
        | Value::Bool(_)
        | Value::Symbolic(_) => true,
        Value::SymbolicArray(array) => is_scalar_shape(&array.shape),
        Value::LogicalArray(arr) => is_scalar_shape(&arr.shape),
        Value::Tensor(tensor) => is_scalar_shape(tensor.shape()),
        Value::ComplexTensor(tensor) => is_scalar_shape(tensor.shape()),
        Value::GpuTensor(handle) => is_scalar_shape(handle.shape()),
        _ => false,
    }
}

pub async fn execute_right_division<CM, CMFut, RM, RMFut, SF, SFFut, MF, MFFut>(
    lhs: &Value,
    rhs: &Value,
    mut call_method: CM,
    mut call_right_method: RM,
    mut scalarish_fallback: SF,
    mut matrix_fallback: MF,
) -> Result<RootedValue, RuntimeError>
where
    CM: FnMut(Value, &'static str, Value) -> CMFut,
    CMFut: Future<Output = Result<OperatorMethodDispatch, RuntimeError>>,
    RM: FnMut(Value, Value, &'static str) -> RMFut,
    RMFut: Future<Output = Result<OperatorMethodDispatch, RuntimeError>>,
    SF: FnMut(Value, Value) -> SFFut,
    SFFut: Future<Output = Result<RootedValue, RuntimeError>>,
    MF: FnMut(Value, Value) -> MFFut,
    MFFut: Future<Output = Result<RootedValue, RuntimeError>>,
{
    let selected = match (lhs, rhs) {
        (Value::Object(_), _) => call_method(lhs.clone(), "mrdivide", rhs.clone()).await?,
        (_, Value::Object(_)) => call_right_method(lhs.clone(), rhs.clone(), "mrdivide").await?,
        _ => None,
    };
    if let Some(result) = selected {
        return Ok(result);
    }
    let lhs = primitive_operand(lhs)?;
    let rhs = primitive_operand(rhs)?;
    if is_scalarish_for_division(&rhs) {
        scalarish_fallback(lhs, rhs).await
    } else {
        matrix_fallback(lhs, rhs).await
    }
}

pub async fn execute_left_division<CM, CMFut, RM, RMFut, SF, SFFut, MF, MFFut>(
    lhs: &Value,
    rhs: &Value,
    mut call_method: CM,
    mut call_right_method: RM,
    mut scalarish_fallback: SF,
    mut matrix_fallback: MF,
) -> Result<RootedValue, RuntimeError>
where
    CM: FnMut(Value, &'static str, Value) -> CMFut,
    CMFut: Future<Output = Result<OperatorMethodDispatch, RuntimeError>>,
    RM: FnMut(Value, Value, &'static str) -> RMFut,
    RMFut: Future<Output = Result<OperatorMethodDispatch, RuntimeError>>,
    SF: FnMut(Value, Value) -> SFFut,
    SFFut: Future<Output = Result<RootedValue, RuntimeError>>,
    MF: FnMut(Value, Value) -> MFFut,
    MFFut: Future<Output = Result<RootedValue, RuntimeError>>,
{
    let selected = match (lhs, rhs) {
        (Value::Object(_), _) => call_method(lhs.clone(), "mldivide", rhs.clone()).await?,
        (_, Value::Object(_)) => call_right_method(lhs.clone(), rhs.clone(), "mldivide").await?,
        _ => None,
    };
    if let Some(result) = selected {
        return Ok(result);
    }
    let lhs = primitive_operand(lhs)?;
    let rhs = primitive_operand(rhs)?;
    if is_scalarish_for_division(&lhs) {
        scalarish_fallback(lhs, rhs).await
    } else {
        matrix_fallback(lhs, rhs).await
    }
}

#[cfg(test)]
#[path = "arithmetic/replay_tests.rs"]
mod replay_tests;
