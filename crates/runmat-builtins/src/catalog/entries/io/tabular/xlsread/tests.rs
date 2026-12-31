use super::*;
use runmat_types::*;

#[test]
fn one_two_three_outputs_retain_native_classes_and_unknown_shapes() {
    let filename = ValueFact::scalar(ValueKindFact::String);
    for outputs in 0..=3 {
        let request = CallRequest {
            arguments: vec![filename.clone()],
            literals: LiteralContext::new(vec![LiteralValue::String("fixture.xlsx".into())]),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
        };
        let inferred = inference::infer(&request, &XLSREAD_CATALOG_ENTRY);
        assert_eq!(inferred.outputs.len(), outputs);
        if outputs > 0 {
            assert_eq!(
                inferred.outputs[0].kind,
                ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })
            );
        }
        if outputs > 1 {
            assert!(matches!(inferred.outputs[1].kind, ValueKindFact::Cell(_)));
        }
        if outputs > 2 {
            assert!(matches!(inferred.outputs[2].kind, ValueKindFact::Cell(_)));
        }
    }
}

#[test]
fn workbook_metadata_checks_paths_and_output_prefixes() {
    for (entry, limit) in [(&SHEETNAMES_CATALOG_ENTRY, 1), (&XLSFINFO_CATALOG_ENTRY, 3)] {
        let mut request = CallRequest {
            arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
            literals: LiteralContext::default(),
            outputs: OutputSelection::default(),
        };
        let rejected = |request: &CallRequest| {
            crate::infer_catalog_call(entry, request)
                .diagnostics
                .iter()
                .any(|d| d.severity == InferenceSeverity::Error)
        };
        for count in 0..=limit + 1 {
            request.outputs = OutputSelection::new(RequestedOutputCount::Exactly(count));
            assert_eq!(rejected(&request), count > limit);
        }
        request.outputs = OutputSelection::new(RequestedOutputCount::One);
        request.arguments.clear();
        assert!(rejected(&request));
        request.arguments = vec![ValueFact::scalar(ValueKindFact::String); 2];
        assert!(rejected(&request));
        request.arguments.pop();
        request.literals = LiteralContext::new(vec![LiteralValue::String("   ".into())]);
        assert!(rejected(&request));
        request.literals = LiteralContext::new(vec![LiteralValue::String("fixture.xlsx".into())]);
        assert!(!rejected(&request));
        request.literals = LiteralContext::default();
        request.arguments[0].shape = ShapeFact::from(vec![Some(1), Some(2)]);
        assert!(rejected(&request));
        request.arguments[0].kind = ValueKindFact::Character;
        assert!(!rejected(&request));
        request.arguments[0].shape = ShapeFact::from(vec![Some(2), Some(1)]);
        assert!(rejected(&request));
    }
}
