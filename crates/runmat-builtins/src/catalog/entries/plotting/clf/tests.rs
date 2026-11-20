use super::*;
use runmat_types::*;
#[test]
fn canonical_output_contract_and_host_result() {
    let arguments = vec![];
    for count in [0, 1, 2] {
        let request = CallRequest {
            arguments: arguments.clone(),
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(count)),
        };
        let result = inference::infer(&request, &CLF_CATALOG_ENTRY);
        assert_eq!(result.diagnostics.is_empty(), count <= 1);
        assert_eq!(result.effects, CLF_CATALOG_ENTRY.contract.effect_set());
        if count == 1 {
            assert_eq!(result.outputs[0].residency, ResidencyFact::Host);
        }
    }
    let typed = inference::infer(
        &CallRequest {
            arguments: vec![
                ValueFact::scalar(ValueKindFact::Object(ObjectFact {
                    class: None,
                    runtime_class: Some(standard::FIGURE.owned()),
                    properties: Default::default(),
                    properties_complete: false,
                    handle_semantics: Some(true),
                })),
                ValueFact::scalar(ValueKindFact::String),
            ],
            literals: LiteralContext::new(vec![
                LiteralValue::Unknown,
                LiteralValue::String("reset".into()),
            ]),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(1)),
        },
        &CLF_CATALOG_ENTRY,
    );
    assert!(typed.diagnostics.is_empty());
    assert!(matches!(
        &typed.outputs[0].kind,
        ValueKindFact::Object(object) if
            object.runtime_class.as_ref().is_some_and(|class| class.is(standard::FIGURE))
    ));
}
