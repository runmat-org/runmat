use super::*;
use runmat_types::*;

#[test]
fn structured_signatures_include_control_and_grouped_search_forms() {
    let labels: Vec<_> = FINDOBJ_DESCRIPTOR
        .signatures
        .iter()
        .map(|signature| signature.label)
        .collect();
    for form in [
        "'flat'",
        "'-depth'",
        "'-property'",
        "'-regexp'",
        "{grouped predicates}",
    ] {
        assert!(
            labels.iter().any(|label| label.contains(form)),
            "missing {form}"
        );
    }
}

#[test]
fn findobj_output_class_is_known_but_count_is_dynamic() {
    let result = inference::infer(
        &CallRequest {
            arguments: vec![],
            literals: LiteralContext::default(),
            outputs: OutputSelection::default(),
        },
        &FINDOBJ_CATALOG_ENTRY,
    );
    assert!(result.diagnostics.is_empty());
    assert_eq!(
        result.outputs[0].numeric().map(|n| n.class),
        Some(NumericClass::Double)
    );
    assert!(matches!(result.outputs[0].shape, ShapeFact::Unknown));
    assert!(result.effects.0.contains(&EffectKind::MaySuspend));
}

#[test]
fn explicit_app_control_root_admits_typed_handle_results_only() {
    let mut root = ObjectFact {
        class: None,
        runtime_class: Some(standard::UI_PANEL.owned()),
        properties: Default::default(),
        properties_complete: false,
        handle_semantics: Some(true),
    };
    let infer = |root| {
        inference::infer(
            &CallRequest {
                arguments: vec![ValueFact::scalar(ValueKindFact::Object(root))],
                literals: LiteralContext::default(),
                outputs: OutputSelection::default(),
            },
            &FINDOBJ_CATALOG_ENTRY,
        )
    };
    let result = infer(root.clone());
    assert!(result.diagnostics.is_empty());
    assert!(matches!(&result.outputs[0].kind,
        ValueKindFact::Object(object) if object.handle_semantics == Some(true)
            && object.runtime_class.is_none()));
    root.runtime_class = Some(standard::FIGURE.owned());
    let result = infer(root.clone());
    assert!(result.diagnostics.is_empty());
    assert!(matches!(&result.outputs[0].kind,
        ValueKindFact::Object(object) if object.handle_semantics == Some(true)));
    root.runtime_class = Some(standard::AXES.owned());
    assert!(!infer(root).diagnostics.is_empty());
}

#[test]
fn findobj_known_resident_control_does_not_prove_output() {
    let mut control = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    }));
    control.residency = ResidencyFact::Device { provider: None };
    let result = inference::infer(
        &CallRequest {
            arguments: vec![control],
            literals: LiteralContext::default(),
            outputs: OutputSelection::default(),
        },
        &FINDOBJ_CATALOG_ENTRY,
    );
    assert!(!result.diagnostics.is_empty());
    assert_eq!(result.outputs[0].kind, ValueKindFact::Unknown);
}
