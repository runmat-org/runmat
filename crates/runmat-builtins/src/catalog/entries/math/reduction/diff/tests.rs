use super::*;
use runmat_types::{
    CallInference, CallRequest, LiteralContext, LiteralValue, NumericClass, NumericDomain,
    NumericFact, OutputSelection, RequestedOutputCount, ShapeFact, StorageFact, ValueFact,
    ValueKindFact,
};
fn numeric(class: NumericClass, shape: &[usize]) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(shape.iter().copied().map(Some).collect::<Vec<_>>()),
        StorageFact::Dense,
    )
}
fn invoke(arguments: Vec<ValueFact>, literals: Vec<LiteralValue>, outputs: usize) -> CallInference {
    inference::infer(
        &CallRequest {
            arguments,
            literals: LiteralContext::new(literals),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
        },
        &DIFF_CATALOG_ENTRY,
    )
}
fn scalar() -> ValueFact {
    numeric(NumericClass::Double, &[1, 1])
}
#[test]
fn canonical_binding_and_independent_examples_are_explicit() {
    assert_eq!(
        DIFF_CATALOG_ENTRY.bindings,
        REQUIRED_DEFAULT_BINDING.as_slice()
    );
    assert_eq!(DIFF_CATALOG_ENTRY.documentation.examples.len(), 7);
    assert_eq!(
        DIFF_CATALOG_ENTRY.placement.fusion,
        BuiltinFusionPolicy::Boundary
    );
    assert!(DIFF_CATALOG_ENTRY
        .documentation
        .examples
        .iter()
        .all(|example| !matches!(example.verification, BuiltinExampleVerification::Succeeds)));
}
#[test]
fn difference_keeps_exact_class_and_empty_selected_extent() {
    let a = numeric(NumericClass::Int8, &[0, 5]);
    let result = invoke(
        vec![a, scalar(), scalar()],
        vec![
            LiteralValue::Unknown,
            LiteralValue::Number(2.),
            LiteralValue::Number(2.),
        ],
        1,
    );
    assert!(result.diagnostics.is_empty());
    assert_eq!(
        result.outputs[0].shape,
        ShapeFact::from(vec![Some(0), Some(3)])
    );
    assert_eq!(
        result.outputs[0].numeric().unwrap().class,
        NumericClass::Int8
    );
    let logical = ValueFact::proven(
        ValueKindFact::Logical,
        ShapeFact::from(vec![Some(1), Some(3)]),
        StorageFact::Dense,
    );
    let identity = invoke(
        vec![logical.clone(), scalar()],
        vec![LiteralValue::Unknown, LiteralValue::Number(0.)],
        1,
    );
    assert_eq!(identity.outputs[0].kind, ValueKindFact::Logical);
    let positive = invoke(vec![logical], vec![LiteralValue::Unknown], 1);
    assert_eq!(
        positive.outputs[0].numeric().unwrap().class,
        NumericClass::Double
    );
    assert!(!invoke(vec![scalar()], vec![LiteralValue::Unknown], 2)
        .diagnostics
        .is_empty());
}
#[test]
fn symbolic_order_and_variable_roles_accept_both_public_orders() {
    for reversed in [false, true] {
        let symbol = ValueFact::scalar(ValueKindFact::Symbolic);
        let text = ValueFact::scalar(ValueKindFact::String);
        let (arguments, literals) = if reversed {
            (
                vec![symbol, scalar(), text],
                vec![
                    LiteralValue::Unknown,
                    LiteralValue::Number(2.),
                    LiteralValue::String("x".into()),
                ],
            )
        } else {
            (
                vec![symbol, text, scalar()],
                vec![
                    LiteralValue::Unknown,
                    LiteralValue::String("x".into()),
                    LiteralValue::Number(2.),
                ],
            )
        };
        let result = invoke(arguments, literals, 1);
        assert!(result.diagnostics.is_empty());
        assert_eq!(result.outputs[0].kind, ValueKindFact::Symbolic);
    }
}

#[test]
fn numeric_controls_validate_before_identity_and_defer_unknown_scalars() {
    use LiteralValue::{Matrix, Number, Unknown, Vector};
    let data = numeric(NumericClass::Single, &[3, 5]);
    for dim in [Number(0.), Number(-1.), Number(1.5), Number(f64::INFINITY)] {
        assert!(!invoke(
            vec![data.clone(), scalar(), scalar()],
            vec![Unknown, Number(0.), dim],
            1
        )
        .diagnostics
        .is_empty());
    }
    for bad in [
        ValueKindFact::Logical,
        ValueKindFact::String,
        ValueKindFact::Character,
    ] {
        for i in [1, 2] {
            let mut arguments = vec![data.clone(), scalar(), scalar()];
            arguments[i] = ValueFact::scalar(bad.clone());
            assert!(!invoke(arguments, vec![Unknown; 3], 1)
                .diagnostics
                .is_empty());
        }
    }
    let result = invoke(
        vec![data.clone(), scalar(), scalar()],
        vec![
            Unknown,
            Vector(vec![Number(2.)]),
            Matrix(vec![vec![Number(2.)]]),
        ],
        1,
    );
    assert!(result.diagnostics.is_empty());
    assert_eq!(
        result.outputs[0].shape,
        ShapeFact::from(vec![Some(3), Some(3)])
    );
    let deferred = invoke(
        vec![data.clone(), scalar()],
        vec![Unknown, Vector(vec![Unknown])],
        1,
    );
    assert!(deferred.diagnostics.is_empty());
    assert_eq!(deferred.outputs[0].shape, ShapeFact::Unknown);
    let result = invoke(
        vec![data, numeric(NumericClass::Double, &[0, 0])],
        vec![Unknown; 2],
        1,
    );
    assert!(result.diagnostics.is_empty());
    assert_eq!(
        result.outputs[0].shape,
        ShapeFact::from(vec![Some(2), Some(5)])
    );
}

#[test]
fn all_difference_signatures_have_distinct_control_roles() {
    let mut labels = std::collections::HashSet::new();
    for (symbolic, roles, expected) in [(false, [None, None], 3), (true, [None, None], 5)] {
        let mut count = 0;
        for n in 0..=2 {
            for form in DifferenceForm::candidates(symbolic, n, roles) {
                count += 1;
                assert!(labels.insert(form.signature.label));
                let known = [0, 1].map(|i| Some(form.variable == Some(i)));
                let mut selected = DifferenceForm::candidates(symbolic, n, known);
                assert_eq!(
                    selected.next().unwrap().signature.label,
                    form.signature.label
                );
                assert!(selected.next().is_none());
            }
        }
        assert_eq!(count, expected);
    }
    assert_eq!(labels.len(), DIFF_DESCRIPTOR.signatures.len());
    for pair in [[true, true], [false, false]] {
        assert!(DifferenceForm::candidates(true, 2, pair.map(Some))
            .next()
            .is_none());
    }
    let sym = ValueFact::scalar(ValueKindFact::Symbolic);
    let text = ValueFact::scalar(ValueKindFact::String);
    for name in ["x y", "1x", ""] {
        assert!(!invoke(
            vec![sym.clone(), text.clone()],
            vec![LiteralValue::Unknown, LiteralValue::String(name.into())],
            1
        )
        .diagnostics
        .is_empty());
    }
    assert!(!invoke(
        vec![sym, text.clone(), text],
        vec![LiteralValue::Unknown; 3],
        1
    )
    .diagnostics
    .is_empty());
}
