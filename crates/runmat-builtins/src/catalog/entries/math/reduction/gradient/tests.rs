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
        &GRADIENT_CATALOG_ENTRY,
    )
}
fn scalar() -> ValueFact {
    numeric(NumericClass::Double, &[1, 1])
}
#[test]
fn canonical_binding_and_independent_examples_are_explicit() {
    assert_eq!(
        GRADIENT_CATALOG_ENTRY.bindings,
        REQUIRED_DEFAULT_BINDING.as_slice()
    );
    assert_eq!(GRADIENT_CATALOG_ENTRY.documentation.examples.len(), 5);
    assert_eq!(
        GRADIENT_CATALOG_ENTRY.placement.fusion,
        BuiltinFusionPolicy::Boundary
    );
    assert!(GRADIENT_CATALOG_ENTRY
        .documentation
        .examples
        .iter()
        .all(|example| !matches!(example.verification, BuiltinExampleVerification::Succeeds)));
}
#[test]
fn gradient_full_shape_native_complex_class_and_available_outputs_are_known() {
    let mut a = numeric(NumericClass::Single, &[3, 4, 2]);
    a.kind = ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Single,
        domain: NumericDomain::Complex,
    });
    let result = invoke(vec![a.clone()], vec![LiteralValue::Unknown], 3);
    assert!(result.diagnostics.is_empty());
    assert_eq!(result.outputs.len(), 3);
    for output in result.outputs {
        assert_eq!(output.shape, a.shape);
        assert_eq!(output.kind, a.kind);
    }
    assert!(!invoke(vec![a], vec![LiteralValue::Unknown], 4)
        .diagnostics
        .is_empty());
    let row = numeric(NumericClass::Single, &[4]);
    let result = invoke(vec![row], vec![LiteralValue::Unknown], 1);
    assert_eq!(
        result.outputs[0].shape,
        ShapeFact::from(vec![Some(1), Some(4)])
    );
    assert!(!invoke(
        vec![scalar(), scalar()],
        vec![LiteralValue::Unknown, LiteralValue::Number(0.)],
        1
    )
    .diagnostics
    .is_empty());
}

#[test]
fn unknown_samples_defer_axis_counts_but_cannot_make_invalid_spacing_valid() {
    let unknown = ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue);
    for (spacing, literal, valid) in [
        (unknown.clone(), LiteralValue::Unknown, true),
        (
            numeric(NumericClass::Double, &[4, 1]),
            LiteralValue::Unknown,
            true,
        ),
        (
            numeric(NumericClass::Double, &[2, 2]),
            LiteralValue::Unknown,
            false,
        ),
        (
            numeric(NumericClass::Double, &[0, 1]),
            LiteralValue::Unknown,
            false,
        ),
        (scalar(), LiteralValue::Number(0.0), false),
    ] {
        let result = invoke(
            vec![unknown.clone(), spacing],
            vec![LiteralValue::Unknown, literal],
            1,
        );
        assert_eq!(
            result.diagnostics.is_empty(),
            valid,
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn literal_spacing_checks_the_neighbors_used_by_each_difference() {
    use LiteralValue::{Number as N, Unknown, Vector};
    let row = numeric(NumericClass::Double, &[1, 3]);
    for (values, valid) in [
        (vec![N(0.), N(2.), N(1.)], true),
        (vec![N(0.), Unknown, N(1.)], true),
        (vec![N(0.), Unknown, N(0.)], false),
        (vec![N(0.), N(0.), Unknown], false),
        (vec![N(0.), N(f64::INFINITY), N(2.)], false),
    ] {
        let result = invoke(
            vec![row.clone(), row.clone()],
            vec![Unknown, Vector(values)],
            1,
        );
        assert_eq!(
            result.diagnostics.is_empty(),
            valid,
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn rank_alone_bounds_gradient_outputs_without_expanding_unknown_extents() {
    let mut samples = scalar();
    samples.shape = ShapeFact::Ranked { rank: usize::MAX };
    let result = invoke(vec![samples.clone()], vec![LiteralValue::Unknown], 2);
    assert!(result.diagnostics.is_empty());
    assert_eq!(result.outputs.len(), 2);
    assert_eq!(result.outputs[1].shape, samples.shape);
}
