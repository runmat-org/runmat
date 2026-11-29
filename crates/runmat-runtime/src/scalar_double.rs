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
mod tests {
    use super::*;

    #[test]
    fn double_scalars_follow_ieee_and_other_operands_take_the_builtin() {
        let num = Value::Num;
        assert_eq!(
            binary(OperatorKind::Add, &num(1.5), &num(2.0)),
            Some(num(3.5))
        );
        assert_eq!(
            binary(OperatorKind::Subtract, &num(0.0), &num(0.0)),
            Some(num(0.0))
        );
        assert_eq!(
            binary(OperatorKind::MatrixMultiply, &num(3.0), &num(-2.0)),
            Some(num(-6.0))
        );
        assert_eq!(
            binary(OperatorKind::Equal, &num(f64::NAN), &num(f64::NAN)),
            Some(Value::Bool(false))
        );
        assert_eq!(
            binary(OperatorKind::NotEqual, &num(f64::NAN), &num(f64::NAN)),
            Some(Value::Bool(true))
        );
        assert_eq!(
            binary(OperatorKind::Equal, &num(-0.0), &num(0.0)),
            Some(Value::Bool(true))
        );
        assert_eq!(
            binary(OperatorKind::LessEqual, &num(2.0), &num(2.0)),
            Some(Value::Bool(true))
        );
        assert_eq!(
            binary(OperatorKind::Add, &Value::Bool(true), &num(1.0)),
            None
        );
        assert_eq!(binary(OperatorKind::Mrdivide, &num(1.0), &num(2.0)), None);
    }
}
