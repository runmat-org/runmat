use super::*;
use runmat_types::*;

#[test]
fn switch_case_helper_is_hidden_and_takes_two_arguments() {
    let call = CallRequest {
        literals: LiteralContext::new(vec![LiteralValue::Unknown; 2]),
        arguments: vec![
            ValueFact::scalar(ValueKindFact::Character),
            ValueFact::unknown(DynamicReason::RuntimeValue),
        ],
        outputs: OutputSelection::new(RequestedOutputCount::Exactly(1)),
    };
    assert!(inference::infer(&call, &SWITCH_CASE_MATCHES_CATALOG_ENTRY)
        .diagnostics
        .is_empty());
    let mut excess = call;
    excess.outputs = OutputSelection::new(RequestedOutputCount::Exactly(2));
    assert!(
        !inference::infer(&excess, &SWITCH_CASE_MATCHES_CATALOG_ENTRY)
            .diagnostics
            .is_empty()
    );
    assert_eq!(
        SWITCH_CASE_MATCHES_DESCRIPTOR.completion_policy,
        BuiltinCompletionPolicy::HiddenInternal
    );
}
