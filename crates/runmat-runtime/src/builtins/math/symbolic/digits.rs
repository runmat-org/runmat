//! MATLAB-compatible `digits` helper for symbolic variable-precision defaults.

use std::cell::Cell;

use crate::{call::BuiltinArguments, context::RuntimeContext};
use runmat_builtins::{
    BuiltinErrorDescriptor, SymbolicPrecisionKind, SymbolicScalarOperation,
    DIGITS_DEFAULT_EXTENSION, DIGITS_DESCRIPTOR, DIGITS_ERRORS, DIGITS_ERROR_TOO_MANY_OUTPUTS,
    DIGITS_NUMERIC_TEXT_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{IntValue, Value};

use crate::{build_runtime_error, BuiltinResult, RuntimeError};

use super::text_scalar;
use crate::builtins::common::tensor;

const BUILTIN_NAME: &str = "digits";
pub(crate) use runmat_builtins::{
    SYMBOLIC_DEFAULT_DIGITS as DEFAULT_DIGITS, SYMBOLIC_MAX_DIGITS as MAX_DIGITS,
};
pub(crate) const MIN_DIGITS: usize = SymbolicPrecisionKind::Default.minimum();

thread_local! {
    static CURRENT_DIGITS: Cell<usize> = const { Cell::new(DEFAULT_DIGITS) };
}

#[runtime_builtin(
    name = "digits",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::symbolic::digits",
    context = true
)]
async fn digits_builtin(
    runtime: Option<RuntimeContext>,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &DIGITS_DESCRIPTOR,
        &DIGITS_ERROR_TOO_MANY_OUTPUTS,
        BUILTIN_NAME,
    )
    .map_err(super::invocation::terminal)?;
    if rest.len() > 1 {
        return Err(digits_error(&DIGITS_ERRORS[0]));
    }
    if let Some(value) = rest.first() {
        super::invocation::validate(SymbolicScalarOperation::Precision, 0, 1, value)?;
    }
    super::invocation::admit(
        SymbolicScalarOperation::Precision,
        runtime.as_ref(),
        rest.first().is_some_and(super::invocation::is_text),
    )?;
    let old = current_digits();
    if let Some(value) = rest.first() {
        reject_nonnumeric_digits_control(value)?;
        ensure_digits_text_extension(value)?;
        let new_digits = parse_digits(value)?;
        CURRENT_DIGITS.with(|digits| digits.set(new_digits));
    }
    Ok(Value::Num(old as f64))
}

fn reject_nonnumeric_digits_control(value: &Value) -> BuiltinResult<()> {
    if matches!(
        value,
        Value::Bool(_) | Value::LogicalArray(_) | Value::GpuTensor(_)
    ) {
        return Err(digits_error(&DIGITS_ERRORS[1]));
    }
    Ok(())
}

fn ensure_digits_text_extension(value: &Value) -> BuiltinResult<()> {
    let Some(text) = text_scalar(value).map_err(|source| {
        let mut error = digits_error(&DIGITS_ERRORS[1]);
        error.source = Some(Box::new(source));
        error
    })?
    else {
        return Ok(());
    };
    if text.trim().eq_ignore_ascii_case("default") {
        crate::compatibility::ensure_builtin_extension_enabled(
            &DIGITS_DEFAULT_EXTENSION,
            BUILTIN_NAME,
        )
    } else {
        crate::compatibility::ensure_builtin_extension_enabled(
            &DIGITS_NUMERIC_TEXT_EXTENSION,
            BUILTIN_NAME,
        )
    }
}

/// Sets the precision, or the default one, and returns what it was.
pub(crate) fn replace_digits(digits: Option<usize>) -> usize {
    CURRENT_DIGITS.with(|current| current.replace(digits.unwrap_or(DEFAULT_DIGITS)))
}

pub(crate) fn current_digits() -> usize {
    CURRENT_DIGITS.with(Cell::get)
}

#[cfg(test)]
pub(crate) fn set_current_digits_for_test(digits: usize) {
    CURRENT_DIGITS.with(|current| current.set(digits));
}

fn parse_digits(value: &Value) -> BuiltinResult<usize> {
    if let Some(text) = text_scalar(value).map_err(|source| {
        let mut error = digits_error(&DIGITS_ERRORS[1]);
        error.source = Some(Box::new(source));
        error
    })? {
        if text.trim().eq_ignore_ascii_case("default") {
            return Ok(DEFAULT_DIGITS);
        }
        if let Ok(parsed) = text.trim().parse::<f64>() {
            return validate_digits(parsed);
        }
        return Err(digits_error(&DIGITS_ERRORS[1]));
    }
    if let Some(value) = tensor::scalar_integer_value(value) {
        return validate_integer_digits(&value);
    }
    let parsed = match value {
        Value::Num(value) => *value,
        Value::Tensor(tensor) if tensor::is_scalar_tensor(tensor) => {
            tensor::tensor_value_f64(tensor, 0)
        }
        other => {
            return Err(digits_error_with_message(
                &DIGITS_ERRORS[1],
                format!(
                    "{}: got {__vt_other}",
                    DIGITS_ERRORS[1].message,
                    __vt_other = crate::value_text!(other)
                ),
            ))
        }
    };
    validate_digits(parsed)
}

pub(crate) fn validate_integer_digits(value: &IntValue) -> BuiltinResult<usize> {
    let value = value
        .try_to_usize()
        .ok_or_else(|| digits_error(&DIGITS_ERRORS[1]))?;
    if !SymbolicPrecisionKind::Default.accepts(value) {
        return Err(digits_error_with_message(
            &DIGITS_ERRORS[1],
            format!(
                "{}: supported range is {MIN_DIGITS}..={MAX_DIGITS}",
                DIGITS_ERRORS[1].message
            ),
        ));
    }
    Ok(value)
}

pub(crate) fn validate_digits(value: f64) -> BuiltinResult<usize> {
    if !value.is_finite() {
        return Err(digits_error(&DIGITS_ERRORS[1]));
    }
    let Some(rounded) = SymbolicPrecisionKind::Default.rounded(value) else {
        return Err(digits_error_with_message(
            &DIGITS_ERRORS[1],
            format!(
                "{}: supported range is {MIN_DIGITS}..={MAX_DIGITS}",
                DIGITS_ERRORS[1].message
            ),
        ));
    };
    Ok(rounded)
}

fn digits_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    digits_error_with_message(error, error.message)
}

fn digits_error_with_message(
    error: &'static BuiltinErrorDescriptor,
    message: impl std::fmt::Display,
) -> RuntimeError {
    let mut builder = build_runtime_error(message.to_string())
        .with_builtin(BUILTIN_NAME)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
#[path = "digits/admission_tests.rs"]
mod admission_tests;
#[cfg(test)]
mod tests;
