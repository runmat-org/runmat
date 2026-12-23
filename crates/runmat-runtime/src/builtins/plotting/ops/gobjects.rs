//! MATLAB-compatible `gobjects` builtin.

use runmat_builtins::{
    GOBJECTS_DESCRIPTOR, GOBJECTS_ERROR_ALLOCATION, GOBJECTS_ERROR_INVALID_SIZE,
    GOBJECTS_ERROR_TOO_MANY_OUTPUTS,
};

use runmat_macros::runtime_builtin;
use runmat_value::{IntValue, NumericDType, NumericScalar, Tensor, Value};

#[runtime_builtin(
    name = "gobjects",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::gobjects"
)]
pub async fn gobjects_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    {
        let _scope = runtime.as_ref().map(|runtime| runtime.enter());
        crate::output_count::validate_fixed_outputs(
            &GOBJECTS_DESCRIPTOR,
            &GOBJECTS_ERROR_TOO_MANY_OUTPUTS,
            "gobjects",
        )
        .map_err(super::coordinate_admission::terminal)?;
    }
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "gobjects")?;
    let result = if let Some(runtime) = runtime.as_ref() {
        runtime.scope(gobjects_impl(arguments.view(), &work)).await
    } else {
        gobjects_impl(arguments.view(), &work).await
    };
    work.finish(result)
}

async fn gobjects_impl(
    args: crate::call::FunctionArgumentView<'_>,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> crate::BuiltinResult<Value> {
    reject_unsupported_controls(args)?;
    let shape = parse_shape(args)?;
    let len = checked_element_count(&shape)?;
    let mut slots = Vec::new();
    slots.try_reserve_exact(len).map_err(|_| {
        crate::build_runtime_error(GOBJECTS_ERROR_ALLOCATION.message)
            .with_builtin("gobjects")
            .with_identifier(GOBJECTS_ERROR_ALLOCATION.identifier.unwrap())
            .build()
    })?;
    slots.resize(len, f64::NAN);
    work.check()?;
    let tensor = Tensor::new_with_dtype(slots, shape, NumericDType::F64).map_err(|source| {
        crate::build_runtime_error(format!("gobjects: {source}"))
            .with_builtin("gobjects")
            .with_identifier(GOBJECTS_ERROR_ALLOCATION.identifier.unwrap())
            .build()
    })?;
    Ok(Value::Tensor(tensor))
}

fn reject_unsupported_controls(
    args: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<()> {
    if args.iter().any(|arg| {
        matches!(
            arg,
            Value::Bool(_) | Value::LogicalArray(_) | Value::GpuTensor(_)
        )
    }) {
        return Err(
            crate::build_runtime_error(GOBJECTS_ERROR_INVALID_SIZE.message)
                .with_builtin("gobjects")
                .with_identifier(GOBJECTS_ERROR_INVALID_SIZE.identifier.unwrap())
                .build(),
        );
    }
    Ok(())
}

fn parse_shape(args: crate::call::FunctionArgumentView<'_>) -> crate::BuiltinResult<Vec<usize>> {
    if args.is_empty() {
        return Ok(vec![1, 1]);
    }
    if args.len() == 1 {
        let dimensions = dimensions_from_single_argument(&args[0])?;
        return Ok(match dimensions.len() {
            0 => vec![0, 0],
            1 => vec![dimensions[0], dimensions[0]],
            _ => dimensions,
        });
    }
    args.iter().map(parse_scalar_size).collect()
}

fn dimensions_from_single_argument(value: &Value) -> crate::BuiltinResult<Vec<usize>> {
    match value {
        Value::Num(_) | Value::Int(_) => Ok(vec![parse_scalar_size(value)?]),
        Value::Tensor(tensor) if tensor.len() == 1 => Ok(vec![parse_scalar_size(value)?]),
        Value::Tensor(tensor) if tensor.shape().len() == 2 && tensor.shape()[0] == 1 => (0..tensor
            .len())
            .map(|index| {
                parse_numeric_scalar_size(
                    tensor
                        .numeric_value_at(index)
                        .expect("index within gobjects size vector"),
                )
            })
            .collect(),
        _ => Err(invalid_size_error(
            "a single nonscalar size argument must be a numeric row vector",
        )),
    }
}

fn parse_scalar_size(value: &Value) -> crate::BuiltinResult<usize> {
    match value {
        Value::Num(number) => parse_float_size(*number),
        Value::Int(integer) => parse_integer_size(integer),
        Value::Tensor(tensor) if tensor.len() == 1 => parse_numeric_scalar_size(
            tensor
                .numeric_value_at(0)
                .expect("one-element gobjects size tensor"),
        ),
        _ => Err(invalid_size_error("size arguments must be numeric scalars")),
    }
}

fn parse_numeric_scalar_size(value: NumericScalar) -> crate::BuiltinResult<usize> {
    match value {
        NumericScalar::F64(value) => parse_float_size(value),
        NumericScalar::F32(value) => parse_float_size(f64::from(value)),
        value => parse_integer_size(
            &value
                .into_int_value()
                .expect("nonfloating numeric scalar is integer"),
        ),
    }
}

fn parse_integer_size(value: &IntValue) -> crate::BuiltinResult<usize> {
    let negative = match value {
        IntValue::I8(value) => *value < 0,
        IntValue::I16(value) => *value < 0,
        IntValue::I32(value) => *value < 0,
        IntValue::I64(value) => *value < 0,
        _ => false,
    };
    if negative {
        return Ok(0);
    }
    value
        .try_to_usize()
        .ok_or_else(|| invalid_size_error("integer size exceeds the platform dimension range"))
}

fn parse_float_size(value: f64) -> crate::BuiltinResult<usize> {
    if !value.is_finite() || value.fract() != 0.0 {
        return Err(invalid_size_error("sizes must be finite integer values"));
    }
    if value < 0.0 {
        return Ok(0);
    }
    if value >= 2.0_f64.powi(usize::BITS as i32) {
        return Err(invalid_size_error(
            "size exceeds the platform dimension range",
        ));
    }
    Ok(value as usize)
}

fn checked_element_count(shape: &[usize]) -> crate::BuiltinResult<usize> {
    let count = shape
        .iter()
        .try_fold(1usize, |count, dimension| count.checked_mul(*dimension));
    let Some(count) = count else {
        return Err(allocation_error());
    };
    if count > isize::MAX as usize / std::mem::size_of::<f64>() {
        return Err(allocation_error());
    }
    Ok(count)
}

fn invalid_size_error(detail: &str) -> crate::RuntimeError {
    crate::build_runtime_error(format!("{}: {detail}", GOBJECTS_ERROR_INVALID_SIZE.message))
        .with_builtin("gobjects")
        .with_identifier(GOBJECTS_ERROR_INVALID_SIZE.identifier.unwrap())
        .build()
}

fn allocation_error() -> crate::RuntimeError {
    crate::build_runtime_error(GOBJECTS_ERROR_ALLOCATION.message)
        .with_builtin("gobjects")
        .with_identifier(GOBJECTS_ERROR_ALLOCATION.identifier.unwrap())
        .build()
}

#[cfg(test)]
#[path = "gobjects_tests.rs"]
mod tests;
