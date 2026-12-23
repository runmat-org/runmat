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
