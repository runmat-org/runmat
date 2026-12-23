use super::*;
use runmat_types::{InferenceSeverity, LiteralValue};

#[test]
fn rejects_non_callable_first_argument() {
    let result = infer(
        vec![
            numeric(NumericClass::Double, vec![Some(1), Some(1)]),
            numeric(NumericClass::Double, vec![Some(2), Some(2)]),
        ],
        LiteralContext::default(),
    );
    assert!(result.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "RM-CATALOG-ARRAYFUN-FUNCTION"
            && diagnostic.severity == InferenceSeverity::Error
    }));
}

#[test]
fn reports_incompatible_shapes() {
    let result = infer(
        vec![
            builtin("plus"),
            numeric(NumericClass::Double, vec![Some(2), Some(3)]),
            numeric(NumericClass::Double, vec![Some(4), Some(1)]),
        ],
        LiteralContext::default(),
    );
    assert!(result
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-ARRAYFUN-SIZE"));
}

#[test]
fn dynamic_uniform_output_keeps_result_dynamic() {
    let literals = LiteralContext::new(vec![
        LiteralValue::Unknown,
        LiteralValue::Unknown,
        LiteralValue::String("UniformOutput".into()),
        LiteralValue::Unknown,
    ]);
    let result = infer(
        vec![
            builtin("sin"),
            numeric(NumericClass::Single, vec![Some(1), Some(3)]),
            ValueFact::scalar(ValueKindFact::String),
            ValueFact::scalar(ValueKindFact::Logical),
        ],
        literals,
    );
    assert!(matches!(result.outputs[0].kind, ValueKindFact::Unknown));
    assert_eq!(result.outputs[0].shape.element_count(), Some(3));
}

#[test]
fn reports_unknown_options_and_invalid_controls() {
    use crate::{resolve_option_name, OptionNameError};
    let names = [("InputFormat", 0), ("Input", 1), ("Index", 2)];
    assert_eq!(resolve_option_name("input", &names), Ok(1));
    assert_eq!(resolve_option_name("INPUTF", &names), Ok(0));
    assert_eq!(
        resolve_option_name("i", &names),
        Err(OptionNameError::Ambiguous)
    );
    for bad in ["", "unknown", "inputz", "é"] {
        assert_eq!(
            resolve_option_name(bad, &names),
            Err(OptionNameError::Unknown)
        );
    }
    let input = numeric(NumericClass::Double, vec![Some(1), Some(3)]);
    let unknown_literals = LiteralContext::new(vec![
        LiteralValue::Unknown,
        LiteralValue::Unknown,
        LiteralValue::String("MysteryFlag".into()),
        LiteralValue::Bool(true),
    ]);
    let unknown = infer(
        vec![
            builtin("sin"),
            input.clone(),
            ValueFact::scalar(ValueKindFact::String),
            ValueFact::scalar(ValueKindFact::Logical),
        ],
        unknown_literals,
    );
    assert!(unknown
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-ARRAYFUN-OPTION"));

    let invalid = infer(
        vec![
            builtin("sin"),
            input,
            ValueFact::scalar(ValueKindFact::String),
            ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            })),
        ],
        LiteralContext::new(vec![
            LiteralValue::Unknown,
            LiteralValue::Unknown,
            LiteralValue::String("UniformOutput".into()),
            LiteralValue::Number(2.0),
        ]),
    );
    assert!(invalid
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-ARRAYFUN-UNIFORM-OUTPUT"));
}

#[test]
fn callback_capabilities_are_propagated() {
    let mut capability = CapabilitySet::default();
    capability
        .0
        .insert(runmat_types::CapabilityRequirement::Filesystem);
    let mut callback = callable(
        CallableIdentity::DynamicName(runmat_types::SymbolName("callback".into())),
        Some(ValueFact::scalar(ValueKindFact::Logical)),
    );
    let ValueKindFact::Callable(fact) = &mut callback.kind else {
        unreachable!();
    };
    fact.capabilities = capability;
    fact.outputs
        .push(ValueFact::scalar(ValueKindFact::Character));
    let mapped = infer_catalog_call(
        builtin_catalog_entry_by_name("arrayfun").unwrap(),
        &CallRequest {
            arguments: vec![
                callback.clone(),
                numeric(NumericClass::Double, vec![Some(1), Some(3)]),
            ],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(2)),
        },
    );
    assert!(mapped.diagnostics.is_empty(), "{:?}", mapped.diagnostics);
    assert_eq!(mapped.outputs.len(), 2);
    assert_eq!(mapped.outputs[0].kind, ValueKindFact::Logical);
    assert_eq!(mapped.outputs[1].kind, ValueKindFact::Character);
    assert_eq!(mapped.outputs[1].shape.element_count(), Some(3));
    let result = infer(
        vec![
            callback,
            numeric(NumericClass::Double, vec![Some(1), Some(3)]),
        ],
        LiteralContext::default(),
    );
    assert!(result
        .capabilities
        .0
        .contains(&runmat_types::CapabilityRequirement::Filesystem));
    assert!(!result
        .capabilities
        .0
        .contains(&runmat_types::CapabilityRequirement::Accelerator));
}
