use super::*;
use runmat_value::{LogicalArray, Tensor};

#[test]
fn form_specific_signal_geometry_does_not_constrain_causal_arrays() {
    let matrix = Value::Tensor(Tensor::new(vec![1.0; 4], vec![2, 2]).unwrap());
    assert!(preflight(
        IirForm::Causal,
        &Value::Num(1.0),
        &Value::Num(1.0),
        &matrix,
        None
    )
    .is_ok());
    assert_eq!(
        preflight(
            IirForm::ZeroPhase,
            &Value::Num(1.0),
            &Value::Num(1.0),
            &matrix,
            None
        ),
        Err(fault(IirOperand::Signal, IirFaultKind::NonVector))
    );
}

#[test]
fn denominator_zero_and_short_reflection_are_known_without_payload_download() {
    let logical_zero = Value::LogicalArray(LogicalArray::new(vec![0], vec![1, 1]).unwrap());
    assert_eq!(
        preflight(
            IirForm::Causal,
            &Value::Num(1.0),
            &logical_zero,
            &Value::Num(1.0),
            None
        ),
        Err(fault(
            IirOperand::Denominator,
            IirFaultKind::LeadingDenominatorZero
        ))
    );
    assert_eq!(
        preflight(
            IirForm::Causal,
            &Value::Num(1.0),
            &Value::Num(0.0),
            &Value::Num(1.0),
            None
        ),
        Err(fault(
            IirOperand::Denominator,
            IirFaultKind::LeadingDenominatorZero
        ))
    );
    let b = Value::Tensor(Tensor::new(vec![1.0, 1.0], vec![1, 2]).unwrap());
    let x = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap());
    assert_eq!(
        preflight(IirForm::ZeroPhase, &b, &Value::Num(1.0), &x, None),
        Err(fault(IirOperand::Signal, IirFaultKind::SignalTooShort))
    );
}
