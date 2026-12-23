//! MATLAB-compatible scalar `sym` builtin for symbolic variables and constants.

use runmat_builtins::{
    BuiltinErrorDescriptor, SYM_DESCRIPTOR, SYM_ERRORS, SYM_ERROR_TOO_MANY_OUTPUTS,
};

use num_bigint::BigInt;
use runmat_value::{SymbolicExpr, Value};

use crate::{build_runtime_error, BuiltinResult, RuntimeError};

use super::{is_valid_identifier, symbolic_expr_to_value, text_scalar, value_to_symbolic_scalar};

const BUILTIN_NAME: &str = "sym";

#[runmat_macros::runtime_builtin(
    name = "sym",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::symbolic::sym"
)]
async fn sym_builtin(value: Value, rest: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &SYM_DESCRIPTOR,
        &SYM_ERROR_TOO_MANY_OUTPUTS,
        "sym",
    )?;
    if !rest.is_empty() {
        return Err(sym_error(&SYM_ERRORS[0]));
    }
    if matches!(&value, Value::CharArray(chars) if chars.shape.iter().skip(2).any(|dimension| *dimension != 1))
    {
        return Err(sym_error(&SYM_ERRORS[2]));
    }
    if let Some(expr) = value_to_symbolic_scalar(&value) {
        return Ok(symbolic_expr_to_value(expr));
    }
    if let Some(text) = text_scalar(&value).map_err(|source| {
        let mut error = sym_error(&SYM_ERRORS[2]);
        error.source = Some(Box::new(source));
        error
    })? {
        let trimmed = text.trim();
        if is_valid_identifier(trimmed) {
            return Ok(Value::Symbolic(SymbolicExpr::variable(trimmed)));
        }
        if let Some(expr) = parse_rational_literal(trimmed) {
            return Ok(symbolic_expr_to_value(expr));
        }
        if let Ok(integer) = trimmed.parse::<BigInt>() {
            return Ok(symbolic_expr_to_value(
                SymbolicExpr::rational(integer, BigInt::from(1_u8)).expect("nonzero denominator"),
            ));
        }
        if let Ok(value) = trimmed.parse::<f64>() {
            if value.is_finite() {
                return Ok(symbolic_expr_to_value(SymbolicExpr::constant(value)));
            }
        }
        return Err(sym_error(&SYM_ERRORS[1]));
    }
    Err(sym_error(&SYM_ERRORS[2]))
}

fn sym_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    let mut builder = build_runtime_error(error.message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn parse_rational_literal(text: &str) -> Option<SymbolicExpr> {
    let (lhs, rhs) = text.split_once('/')?;
    if rhs.contains('/') {
        return None;
    }
    let numerator = lhs.trim().parse::<BigInt>().ok()?;
    let denominator = rhs.trim().parse::<BigInt>().ok()?;
    SymbolicExpr::rational(numerator, denominator)
}

#[cfg(test)]
pub(crate) async fn sym_builtin_source(value: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
    sym_builtin(
        value,
        crate::call::BuiltinArguments::from_borrowed(&rest, None)?,
    )
    .await
}

#[cfg(test)]
mod tests;
