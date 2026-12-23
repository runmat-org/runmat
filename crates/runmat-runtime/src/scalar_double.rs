//! Arithmetic and relations on two real double scalars.
//!
//! For a pair of real double scalars, `plus`, `minus`, `times`, `mtimes` and
//! the six relations return IEEE results: a double scalar for arithmetic and
//! a logical scalar for a relation. Placement never selects a provider for
//! such a pair, so the interpreter and native operator sites evaluate it here
//! without a builtin call. Every other operand pair returns `None` and takes
//! the canonical builtin.

use runmat_types::OperatorKind;
use runmat_value::Value;

/// The result of `operator` on two real double scalars, or `None` when either
/// operand is not a real double scalar or the operator has no scalar rule here.
#[inline]
pub fn binary(operator: OperatorKind, left: &Value, right: &Value) -> Option<Value> {
    let (Value::Num(a), Value::Num(b)) = (left, right) else {
        return None;
    };
    let (a, b) = (*a, *b);
    Some(match operator {
        OperatorKind::Add => Value::Num(a + b),
        OperatorKind::Subtract => Value::Num(a - b),
        OperatorKind::MatrixMultiply | OperatorKind::ElementwiseMultiply => Value::Num(a * b),
        OperatorKind::Equal => Value::Bool(a == b),
        OperatorKind::NotEqual => Value::Bool(a != b),
        OperatorKind::Less => Value::Bool(a < b),
        OperatorKind::LessEqual => Value::Bool(a <= b),
        OperatorKind::Greater => Value::Bool(a > b),
        OperatorKind::GreaterEqual => Value::Bool(a >= b),
        _ => return None,
    })
}

#[cfg(test)]
mod tests;
