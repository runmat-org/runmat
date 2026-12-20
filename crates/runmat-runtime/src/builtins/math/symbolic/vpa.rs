//! MATLAB-compatible scalar `vpa` builtin for variable-precision symbolic decimals.

use crate::{call::BuiltinArguments, context::RuntimeContext};
use num_bigint::BigInt;
use num_traits::{FromPrimitive, One};
use runmat_builtins::{
    BuiltinErrorDescriptor, SymbolicPrecisionKind, SymbolicScalarOperation, VPA_DESCRIPTOR,
    VPA_ERRORS, VPA_ERROR_TOO_MANY_OUTPUTS,
};
use runmat_macros::runtime_builtin;
use runmat_value::{IntValue, SymbolicExpr, Value};

use crate::{build_runtime_error, BuiltinResult, RuntimeError};

use super::{
    digits::{current_digits, MAX_DIGITS},
    symbolic_expr_to_value, text_scalar, value_to_symbolic_scalar,
};
use crate::builtins::common::tensor;

mod decimal;
use decimal::{significant_decimal_from_f64, significant_decimal_from_rational};
const BUILTIN_NAME: &str = "vpa";

#[runtime_builtin(
    name = "vpa",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::symbolic::vpa",
    context = true
)]
async fn vpa_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &VPA_DESCRIPTOR,
        &VPA_ERROR_TOO_MANY_OUTPUTS,
        BUILTIN_NAME,
    )
    .map_err(super::invocation::terminal)?;
    if rest.len() > 1 {
        return Err(vpa_error(&VPA_ERRORS[0]));
    }
    let digits = match rest.first() {
        Some(value) => parse_precision(value)?,
        None => current_digits(),
    };
    super::invocation::validate(SymbolicScalarOperation::Decimal, 0, rest.len() + 1, &value)?;
    super::invocation::admit(SymbolicScalarOperation::Decimal, runtime.as_ref(), true)?;
    let expr = symbolic_input(&value)?;
    Ok(symbolic_expr_to_value(vpa_expr(&expr, digits)))
}

fn parse_precision(value: &Value) -> BuiltinResult<usize> {
    if let Some(value) = tensor::scalar_integer_value(value) {
        return validate_precision_integer(&value);
    }
    let parsed = match value {
        Value::Num(value) => *value,
        Value::Bool(value) => {
            if *value {
                1.0
            } else {
                0.0
            }
        }
        Value::Tensor(tensor) if tensor::is_scalar_tensor(tensor) => {
            tensor::tensor_value_f64(tensor, 0)
        }
        _ => return Err(vpa_error(&VPA_ERRORS[2])),
    };
    validate_precision(parsed)
}

fn validate_precision_integer(value: &IntValue) -> BuiltinResult<usize> {
    let value = value
        .try_to_usize()
        .ok_or_else(|| vpa_error(&VPA_ERRORS[2]))?;
    if !SymbolicPrecisionKind::Decimal.accepts(value) {
        return Err(vpa_error_with_message(
            &VPA_ERRORS[2],
            format!(
                "{}: supported range is 1..={MAX_DIGITS}",
                VPA_ERRORS[2].message
            ),
        ));
    }
    Ok(value)
}

fn validate_precision(value: f64) -> BuiltinResult<usize> {
    if !value.is_finite() {
        return Err(vpa_error(&VPA_ERRORS[2]));
    }
    let Some(rounded) = SymbolicPrecisionKind::Decimal.rounded(value) else {
        return Err(vpa_error_with_message(
            &VPA_ERRORS[2],
            format!(
                "{}: supported range is 1..={MAX_DIGITS}",
                VPA_ERRORS[2].message
            ),
        ));
    };
    Ok(rounded)
}

fn symbolic_input(value: &Value) -> BuiltinResult<SymbolicExpr> {
    if let Some(expr) = value_to_symbolic_scalar(value) {
        return Ok(expr);
    }
    if let Some(text) = text_scalar(value).map_err(|source| {
        let mut error = vpa_error(&VPA_ERRORS[1]);
        error.source = Some(Box::new(source));
        error
    })? {
        let trimmed = text.trim();
        if let Some(expr) = parse_rational_literal(trimmed) {
            return Ok(expr);
        }
        if let Ok(value) = trimmed.parse::<f64>() {
            if value.is_finite() {
                return Ok(SymbolicExpr::constant(value));
            }
        }
    }
    Err(vpa_error(&VPA_ERRORS[1]))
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

fn vpa_expr(expr: &SymbolicExpr, digits: usize) -> SymbolicExpr {
    match expr {
        SymbolicExpr::Constant(value) => decimal_from_f64(*value, digits),
        SymbolicExpr::Rational {
            numerator,
            denominator,
        } => decimal_from_rational(numerator, denominator, digits),
        SymbolicExpr::DecimalLiteral { value, .. } => decimal_from_f64(*value, digits),
        SymbolicExpr::Variable(_) | SymbolicExpr::FunctionReference(_, _) => expr.clone(),
        SymbolicExpr::FunctionCall(name, args) => SymbolicExpr::FunctionCall(
            name.clone(),
            runmat_value::ExactArrayStorage::shared_unbounded(
                args.iter().map(|arg| vpa_expr(arg, digits)).collect(),
            )
            .into(),
        ),
        SymbolicExpr::Equation(lhs, rhs) => SymbolicExpr::Equation(
            runmat_value::symbolic::SymbolicOwner::new_unbounded(vpa_expr(lhs, digits)),
            runmat_value::symbolic::SymbolicOwner::new_unbounded(vpa_expr(rhs, digits)),
        ),
        SymbolicExpr::Derivative {
            expr,
            variable,
            order,
        } => SymbolicExpr::Derivative {
            expr: runmat_value::symbolic::SymbolicOwner::new_unbounded(vpa_expr(expr, digits)),
            variable: variable.clone(),
            order: *order,
        },
        SymbolicExpr::Neg(inner) => SymbolicExpr::Neg(
            runmat_value::symbolic::SymbolicOwner::new_unbounded(vpa_expr(inner, digits)),
        ),
        SymbolicExpr::Add(lhs, rhs) => SymbolicExpr::Add(
            runmat_value::symbolic::SymbolicOwner::new_unbounded(vpa_expr(lhs, digits)),
            runmat_value::symbolic::SymbolicOwner::new_unbounded(vpa_expr(rhs, digits)),
        ),
        SymbolicExpr::Sub(lhs, rhs) => SymbolicExpr::Sub(
            runmat_value::symbolic::SymbolicOwner::new_unbounded(vpa_expr(lhs, digits)),
            runmat_value::symbolic::SymbolicOwner::new_unbounded(vpa_expr(rhs, digits)),
        ),
        SymbolicExpr::Mul(lhs, rhs) => SymbolicExpr::Mul(
            runmat_value::symbolic::SymbolicOwner::new_unbounded(vpa_expr(lhs, digits)),
            runmat_value::symbolic::SymbolicOwner::new_unbounded(vpa_expr(rhs, digits)),
        ),
        SymbolicExpr::Div(lhs, rhs) => {
            if let Some(SymbolicExpr::Rational {
                numerator,
                denominator,
            }) = expr_as_exact_rational(lhs, rhs)
            {
                decimal_from_rational(&numerator, &denominator, digits)
            } else {
                SymbolicExpr::Div(
                    runmat_value::symbolic::SymbolicOwner::new_unbounded(vpa_expr(lhs, digits)),
                    runmat_value::symbolic::SymbolicOwner::new_unbounded(vpa_expr(rhs, digits)),
                )
            }
        }
        SymbolicExpr::Pow(lhs, rhs) => {
            if let Some(value) = expr.numeric_constant_value() {
                decimal_from_f64(value, digits)
            } else {
                SymbolicExpr::Pow(
                    runmat_value::symbolic::SymbolicOwner::new_unbounded(vpa_expr(lhs, digits)),
                    runmat_value::symbolic::SymbolicOwner::new_unbounded(vpa_expr(rhs, digits)),
                )
            }
        }
        SymbolicExpr::Function(function, inner) => {
            if let Some(value) = expr.numeric_constant_value() {
                decimal_from_f64(value, digits)
            } else {
                SymbolicExpr::Function(
                    *function,
                    runmat_value::symbolic::SymbolicOwner::new_unbounded(vpa_expr(inner, digits)),
                )
            }
        }
    }
}

fn expr_as_exact_rational(lhs: &SymbolicExpr, rhs: &SymbolicExpr) -> Option<SymbolicExpr> {
    let numerator = exact_integer(lhs)?;
    let denominator = exact_integer(rhs)?;
    SymbolicExpr::rational(numerator, denominator)
}

fn exact_integer(expr: &SymbolicExpr) -> Option<BigInt> {
    match expr {
        SymbolicExpr::Constant(value) if value.is_finite() && value.fract() == 0.0 => {
            BigInt::from_f64(*value)
        }
        SymbolicExpr::Rational {
            numerator,
            denominator,
        } if denominator.is_one() => Some(numerator.as_ref().clone()),
        _ => None,
    }
}

fn decimal_from_f64(value: f64, digits: usize) -> SymbolicExpr {
    let text = significant_decimal_from_f64(value, digits);
    SymbolicExpr::decimal_literal(text, value, digits)
}

fn decimal_from_rational(numerator: &BigInt, denominator: &BigInt, digits: usize) -> SymbolicExpr {
    let text = significant_decimal_from_rational(numerator, denominator, digits);
    let value = runmat_value::symbolic::rational_to_f64(numerator, denominator).unwrap_or(f64::NAN);
    SymbolicExpr::decimal_literal(text, value, digits)
}

fn vpa_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    vpa_error_with_message(error, error.message)
}
fn vpa_error_with_message(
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
mod tests;
