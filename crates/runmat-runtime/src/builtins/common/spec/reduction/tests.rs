use super::*;
use crate::value_fact::value_fact;

#[test]
fn zero_cardinality_precedes_overflow_and_other_overflow_is_unknown() {
    assert_eq!(checked_reduction_elements(&[usize::MAX, 2, 0]), Some(0));
    assert_eq!(checked_reduction_elements(&[usize::MAX, 2]), None);
    assert_eq!(checked_reduction_elements(&[]), Some(1));
}

#[test]
fn contract_input_is_real_floating_single_output_and_does_not_touch_payloads() {
    let fact = value_fact(&Value::Num(3.0));
    let request = FusionReductionContext {
        input: &fact,
        controls: &[],
        requested_outputs: 1,
    };
    assert_eq!(
        request.real_floating_input().unwrap(),
        Some((NumericClass::Double, vec![1, 1]))
    );
    let extra = FusionReductionContext {
        requested_outputs: 2,
        ..request
    };
    assert!(extra.real_floating_input().unwrap().is_none());
    for value in [
        Value::Complex(1.0, 2.0),
        Value::Bool(true),
        Value::String("unsupported".into()),
    ] {
        let fact = value_fact(&value);
        assert!(FusionReductionContext {
            input: &fact,
            controls: &[],
            requested_outputs: 1
        }
        .real_floating_input()
        .unwrap()
        .is_none());
    }
}
