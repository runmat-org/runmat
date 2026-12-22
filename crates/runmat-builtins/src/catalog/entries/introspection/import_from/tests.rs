use super::*;
use runmat_types::*;

#[test]
fn import_from_is_hidden_and_takes_a_path() {
    assert_eq!(
        IMPORT_FROM_DESCRIPTOR.completion_policy,
        BuiltinCompletionPolicy::HiddenInternal
    );
    let call = CallRequest {
        literals: LiteralContext::new(Vec::new()),
        arguments: Vec::new(),
        outputs: OutputSelection::new(RequestedOutputCount::Exactly(1)),
    };
    assert!(!inference::infer(&call, &IMPORT_FROM_CATALOG_ENTRY)
        .diagnostics
        .is_empty());
}

#[test]
fn infer_import_and_run_as_value_objects() {
    for entry in [IMPORT_FROM_CATALOG_ENTRY, DESIGN_RUN_CATALOG_ENTRY] {
        assert!(entry.contract.effects.contains(&EffectKind::MaySuspend));
    }
    let mut call = CallRequest {
        literals: LiteralContext::new(vec![LiteralValue::String("p.part".into())]),
        arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
        outputs: OutputSelection::new(RequestedOutputCount::Exactly(1)),
    };
    let result = inference::infer(&call, &IMPORT_FROM_CATALOG_ENTRY);
    assert!(matches!(result.outputs[0].kind, ValueKindFact::Object(_)));
    call.arguments = result.outputs;
    let fresh = inference::infer(&call, &DESIGN_RUN_CATALOG_ENTRY);
    assert_eq!(fresh.outputs[0].kind, call.arguments[0].kind);
}
