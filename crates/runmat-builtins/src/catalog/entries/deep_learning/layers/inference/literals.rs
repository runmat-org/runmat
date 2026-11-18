//! Validation for literal layer sizes and factors at source-check time.
use runmat_types::{LiteralContext, LiteralValue};

pub(super) fn invalid_dimension_literal(literal: &LiteralValue) -> bool {
    match literal {
        LiteralValue::Integer { text, .. } => text.parse::<i128>().is_ok_and(|value| {
            let magnitude = value.unsigned_abs();
            if magnitude == 0 || magnitude > u64::MAX as u128 || value < 0 {
                return true;
            }
            let significant_bits = u128::BITS - magnitude.leading_zeros();
            significant_bits > f64::MANTISSA_DIGITS
                && magnitude.trailing_zeros() < significant_bits - f64::MANTISSA_DIGITS
        }),
        LiteralValue::Real { text, .. } => text.parse::<f64>().is_ok_and(|value| {
            !value.is_finite() || value < 1.0 || value.fract() != 0.0 || value > usize::MAX as f64
        }),
        LiteralValue::Number(value) => {
            !value.is_finite() || *value < 1.0 || value.fract() != 0.0 || *value > usize::MAX as f64
        }
        LiteralValue::Vector(values) => {
            values.is_empty() || values.iter().any(invalid_dimension_literal)
        }
        _ => false,
    }
}

pub(super) fn invalid_nonnegative_factor_literal(literal: &LiteralValue) -> bool {
    match literal {
        LiteralValue::Vector(values) => values.iter().any(invalid_nonnegative_factor_literal),
        LiteralValue::Matrix(rows) => rows
            .iter()
            .flatten()
            .any(invalid_nonnegative_factor_literal),
        _ => LiteralContext::numeric_from_literal(literal)
            .is_some_and(|value| !value.is_finite() || value < 0.0),
    }
}

pub(super) fn invalid_input_extent_literal(literal: &LiteralValue) -> bool {
    match literal {
        LiteralValue::Vector(values) => {
            values.is_empty() || values.iter().any(invalid_input_extent_literal)
        }
        LiteralValue::Matrix(_) => true,
        _ if LiteralContext::numeric_from_literal(literal).is_some_and(f64::is_nan) => false,
        _ => invalid_dimension_literal(literal),
    }
}
