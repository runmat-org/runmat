use super::classes::{SIGNAL_KNOT, SPECTRUM_AXIS};
use super::conformance::{object, run};
use super::inference::{PolicyArg, PolicyCall, SHAPE, TYPED};
use runmat_types::{
    CellFact, NumericClass, NumericDomain, NumericFact, ShapeFact, StorageFact, ValueFact,
    ValueKindFact,
};

mod fixture {
    use super::super::classes::SPECTRUM_AXIS;
    use super::super::entry::policy_entry;
    use super::super::inference::PolicyArg;

    policy_entry!(
        FIXTURE_CATALOG_ENTRY,
        name: "fea.SpectrumAxis.fixture",
        result: SPECTRUM_AXIS,
        signature: "axis = fea.SpectrumAxis.fixture(values, knots)",
        inputs: [
            ("values", NumericArray, "Vector.", PolicyArg::RealVector3),
            ("knots", Any, "Knots.", PolicyArg::TypedCell { classes: &[super::SIGNAL_KNOT], minimum: 2 }),
        ],
        output: ("axis", "Fixture axis."),
        integer_capabilities: &[],
        integer_audit: None,
        documentation: crate::BuiltinDocumentation::EMPTY,
    );
}

fn double(shape: ShapeFact) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        shape,
        StorageFact::Dense,
    )
}

fn knots(count: usize, element: ValueFact) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Cell(CellFact {
            element: Box::new(element.clone()),
            elements: vec![element; count],
            elements_complete: true,
        }),
        ShapeFact::from(vec![Some(count), Some(1)]),
        StorageFact::Dense,
    )
}

#[test]
fn vector_and_cell_shapes_are_checked_only_when_proven() {
    let entry = &fixture::FIXTURE_CATALOG_ENTRY;
    let valid = run(
        entry,
        vec![
            double(ShapeFact::from(vec![Some(3), Some(1)])),
            knots(3, object(SIGNAL_KNOT)),
        ],
    );
    assert!(valid.diagnostics.is_empty(), "{:?}", valid.diagnostics);

    let matrix = run(
        entry,
        vec![
            double(ShapeFact::from(vec![Some(3), Some(3)])),
            knots(2, object(SIGNAL_KNOT)),
        ],
    );
    assert!(matrix
        .diagnostics
        .iter()
        .any(|d| d.code == SHAPE && d.argument == Some(0)));

    let short = run(
        entry,
        vec![
            double(ShapeFact::from(vec![None, Some(1)])),
            knots(1, object(SIGNAL_KNOT)),
        ],
    );
    assert_eq!(short.diagnostics.len(), 1, "{:?}", short.diagnostics);
    assert_eq!(short.diagnostics[0].code, SHAPE);

    let foreign = run(
        entry,
        vec![double(ShapeFact::Scalar), knots(2, object(SPECTRUM_AXIS))],
    );
    assert!(foreign
        .diagnostics
        .iter()
        .any(|d| d.code == TYPED && d.argument == Some(1)));
    assert!(
        foreign.diagnostics.iter().any(|d| d.argument == Some(0)),
        "scalar is not a 3-vector"
    );
}

#[test]
fn rules_are_plain_static_data() {
    let call = PolicyCall {
        result: SPECTRUM_AXIS,
        arguments: &[PolicyArg::Count],
    };
    assert_eq!(call.arguments.len(), 1);
    assert_eq!(fixture::POLICY_CALL.arguments.len(), 2);
    assert_eq!(fixture::DESCRIPTOR.signatures[0].inputs.len(), 2);
}

#[test]
fn vector3_requires_two_dimensions_and_defers_only_possible_orientations() {
    for (dims, valid) in [
        (vec![Some(1), Some(3)], true),
        (vec![Some(3), Some(1)], true),
        (vec![None, Some(3)], true),
        (vec![Some(1), None], true),
        (vec![None, Some(2)], false),
        (vec![Some(1), Some(1), Some(3)], false),
        (vec![Some(0), None], false),
    ] {
        let result = run(
            &fixture::FIXTURE_CATALOG_ENTRY,
            vec![
                double(ShapeFact::from(dims.clone())),
                knots(2, object(SIGNAL_KNOT)),
            ],
        );
        assert_eq!(
            result.diagnostics.is_empty(),
            valid,
            "{dims:?} {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn vector_minimum_only_rejects_impossible_orientations() {
    use super::inference::possible_vector;
    for (dims, one, two) in [
        (vec![Some(1), Some(1)], true, false),
        (vec![Some(1), None], true, true),
        (vec![None, Some(1)], true, true),
        (vec![None, Some(2)], true, true),
        (vec![Some(0), None], false, false),
        (vec![Some(3), Some(2)], false, false),
        (vec![Some(1), Some(1), None], false, false),
    ] {
        let shape = ShapeFact::from(dims);
        assert_eq!(possible_vector(&shape, 1), one, "{shape:?}");
        assert_eq!(possible_vector(&shape, 2), two, "{shape:?}");
    }
    assert!(!possible_vector(&ShapeFact::Ranked { rank: usize::MAX }, 1));
}
