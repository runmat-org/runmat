use super::*;

#[test]
fn chart_handles_output_selection_and_effects_are_declared() {
    for (entry, minimum) in [
        (&super::super::textscatter::TEXTSCATTER_CATALOG_ENTRY, 2),
        (&super::super::textscatter3::TEXTSCATTER3_CATALOG_ENTRY, 2),
        (&super::super::wordcloud::WORDCLOUD_CATALOG_ENTRY, 1),
    ] {
        let mut request = CallRequest {
            arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue); minimum],
            literals: LiteralContext::default(),
            outputs: OutputSelection::default(),
        };
        let result = infer(&request, entry);
        assert!(result.diagnostics.is_empty());
        assert_eq!(result.outputs[0].shape, ShapeFact::Scalar);
        assert_eq!(
            result.outputs[0].kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real
            })
        );
        assert!(entry.contract.effects.contains(&EffectKind::UserInterface));
        request.outputs = OutputSelection::new(RequestedOutputCount::Exactly(2));
        assert!(!infer(&request, entry).diagnostics.is_empty());
        for form in entry.descriptor.signatures {
            let prefix = form.inputs.len() - 1;
            assert!(prefix >= minimum);
            assert!(form.accepts_input_count(prefix + 2));
            assert!(!form.accepts_input_count(prefix + 1));
        }
        request.arguments.truncate(minimum - 1);
        assert!(infer(&request, entry)
            .diagnostics
            .iter()
            .any(|d| d.code == "RM-CATALOG-TEXT-CHART-ARITY"));
    }
}
