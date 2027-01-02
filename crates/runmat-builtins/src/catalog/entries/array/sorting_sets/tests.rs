use super::*;
use crate::*;
use runmat_types::*;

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
fn call(
    entry: &BuiltinCatalogEntry,
    arguments: Vec<ValueFact>,
    literals: Vec<LiteralValue>,
    outputs: usize,
) -> CallInference {
    crate::infer_catalog_call(
        entry,
        &CallRequest {
            arguments,
            literals: LiteralContext::new(literals),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
        },
    )
}
#[test]
fn complete_family_has_canonical_bindings_asserted_examples_and_bounded_outputs() {
    let expected = [
        ("argsort", 1, 1, 7),
        ("sort", 1, 2, 7),
        ("sortrows", 1, 2, 8),
        ("issorted", 1, 1, 8),
        ("issortedrows", 1, 1, 1),
        ("unique", 1, 3, 9),
        ("uniquetol", 1, 3, 1),
        ("union", 2, 3, 6),
        ("intersect", 2, 3, 6),
        ("setdiff", 2, 2, 8),
        ("setxor", 2, 3, 4),
        ("ismember", 2, 2, 8),
        ("ismembertol", 2, 2, 6),
    ];
    let mut entries = Vec::new();
    super::extend_entries(&mut entries);
    assert_eq!(entries.len(), expected.len());
    for (entry, (name, arity, count, examples)) in entries.iter().zip(expected) {
        assert_eq!(entry.identity.name, name);
        assert_eq!(entry.bindings, &REQUIRED_DEFAULT_BINDING);
        assert_eq!(entry.documentation.examples.len(), examples);
        assert!(entry.documentation.examples.iter().all(|example| matches!(
            example.verification,
            BuiltinExampleVerification::Assertions { .. }
        )));
        let arguments = vec![numeric(NumericClass::Single, &[3, 2]); arity];
        let inferred = call(entry, arguments.clone(), vec![], count);
        assert!(
            inferred.diagnostics.is_empty(),
            "{}: {:?}",
            entry.identity.name,
            inferred.diagnostics
        );
        assert_eq!(inferred.outputs.len(), count);
        assert!(!call(entry, arguments, vec![], count + 1)
            .diagnostics
            .is_empty());
        assert!(!call(entry, vec![], vec![], 1).diagnostics.is_empty());
    }
}
#[test]
fn classes_shapes_and_host_predicates_are_distinct() {
    let mut input = numeric(NumericClass::UInt64, &[2, 3]);
    input.residency = ResidencyFact::Device {
        provider: Some("fixture".into()),
    };
    let sorted = call(&SORT_CATALOG_ENTRY, vec![input.clone()], vec![], 2);
    assert_eq!(sorted.outputs[0].kind, input.kind);
    assert_eq!(sorted.outputs[0].shape, input.shape);
    assert_eq!(
        sorted.outputs[1].numeric().unwrap().class,
        NumericClass::Double
    );
    assert_eq!(sorted.outputs[1].residency, input.residency);
    for entry in [&ISSORTED_CATALOG_ENTRY, &ISSORTEDROWS_CATALOG_ENTRY] {
        let result = call(entry, vec![input.clone()], vec![], 1);
        assert_eq!(result.outputs[0].kind, ValueKindFact::Logical);
        assert_eq!(result.outputs[0].shape, ShapeFact::Scalar);
        assert_eq!(result.outputs[0].residency, ResidencyFact::Host);
    }
    for entry in [
        &UNION_CATALOG_ENTRY,
        &INTERSECT_CATALOG_ENTRY,
        &SETDIFF_CATALOG_ENTRY,
        &SETXOR_CATALOG_ENTRY,
    ] {
        let result = call(
            entry,
            vec![
                numeric(NumericClass::Single, &[1, 3]),
                numeric(NumericClass::Double, &[1, 2]),
            ],
            vec![],
            1,
        );
        assert_eq!(
            result.outputs[0].numeric().unwrap().class,
            NumericClass::Single
        );
    }
}
#[test]
fn known_controls_diagnose_invalid_values_and_preserve_data_dependent_extents() {
    let data = numeric(NumericClass::Double, &[3, 2]);
    let control = numeric(NumericClass::Double, &[1, 1]);
    let bad_dimension = call(
        &SORT_CATALOG_ENTRY,
        vec![data.clone(), control.clone()],
        vec![LiteralValue::Unknown, LiteralValue::Number(0.0)],
        1,
    );
    assert!(!bad_dimension.diagnostics.is_empty());
    let deferred = call(
        &ISMEMBERTOL_CATALOG_ENTRY,
        vec![
            data.clone(),
            data.clone(),
            ValueFact::unknown(DynamicReason::RuntimeValue),
            control.clone(),
        ],
        vec![],
        2,
    );
    assert!(deferred.diagnostics.is_empty());
    assert_eq!(deferred.outputs[0].shape, ShapeFact::Unknown);
    let by_rows = call(
        &ISMEMBERTOL_CATALOG_ENTRY,
        vec![
            data.clone(),
            data.clone(),
            ValueFact::scalar(ValueKindFact::String),
            control.clone(),
        ],
        vec![
            LiteralValue::Unknown,
            LiteralValue::Unknown,
            LiteralValue::Character("ByRows".into()),
            LiteralValue::Number(1.0),
        ],
        2,
    );
    assert!(by_rows.diagnostics.is_empty());
    assert_eq!(
        by_rows.outputs[0].shape,
        ShapeFact::from(vec![Some(3), Some(1)])
    );
    let bad_tolerance = call(
        &ISMEMBERTOL_CATALOG_ENTRY,
        vec![data.clone(), data.clone(), control],
        vec![
            LiteralValue::Unknown,
            LiteralValue::Unknown,
            LiteralValue::Number(0.0),
        ],
        1,
    );
    assert!(!bad_tolerance.diagnostics.is_empty());
    let text = ValueFact::scalar(ValueKindFact::Character);
    let rows = call(
        &UNIQUE_CATALOG_ENTRY,
        vec![data, text],
        vec![
            LiteralValue::Unknown,
            LiteralValue::Character("rows".into()),
        ],
        3,
    );
    assert!(rows.diagnostics.is_empty());
    assert_eq!(rows.outputs[0].shape, ShapeFact::from(vec![None, Some(2)]));
    assert_eq!(
        rows.outputs[2].shape,
        ShapeFact::from(vec![Some(3), Some(1)])
    );
}

#[test]
fn set_orientations_and_setdiff_left_class_are_typed_per_declaration() {
    let a = numeric(NumericClass::Double, &[1, 3]);
    let b = numeric(NumericClass::Single, &[3, 1]);
    for entry in [&UNION_CATALOG_ENTRY, &INTERSECT_CATALOG_ENTRY] {
        let inferred = call(entry, vec![a.clone(), b.clone()], vec![], 1);
        assert_eq!(
            inferred.outputs[0].shape,
            ShapeFact::from(vec![None, Some(1)])
        );
        assert_eq!(
            inferred.outputs[0].numeric().unwrap().class,
            NumericClass::Single
        );
        let inferred = call(
            entry,
            vec![a.clone(), numeric(NumericClass::Single, &[1, 3])],
            vec![],
            1,
        );
        assert_eq!(
            inferred.outputs[0].shape,
            ShapeFact::from(vec![Some(1), None])
        );
    }
    let inferred = call(&SETDIFF_CATALOG_ENTRY, vec![a, b], vec![], 2);
    assert_eq!(
        inferred.outputs[0].numeric().unwrap().class,
        NumericClass::Double
    );
    assert_eq!(
        inferred.outputs[0].shape,
        ShapeFact::from(vec![Some(1), None])
    );
    assert_eq!(
        inferred.outputs[1].shape,
        ShapeFact::from(vec![None, Some(1)])
    );
    let logical = ValueFact::proven(
        ValueKindFact::Logical,
        ShapeFact::from(vec![Some(1), Some(3)]),
        StorageFact::Dense,
    );
    let inferred = call(
        &SETDIFF_CATALOG_ENTRY,
        vec![logical, numeric(NumericClass::Double, &[1, 1])],
        vec![],
        1,
    );
    assert_eq!(inferred.outputs[0].kind, ValueKindFact::Logical);
    let inferred = call(
        &SETDIFF_CATALOG_ENTRY,
        vec![
            numeric(NumericClass::Double, &[1, 3]),
            numeric(NumericClass::UInt64, &[1, 2]),
        ],
        vec![],
        2,
    );
    assert!(inferred.diagnostics.is_empty());
    assert_eq!(
        inferred.outputs[0].numeric().unwrap().class,
        NumericClass::Double
    );
    assert_eq!(
        inferred.outputs[0].shape,
        ShapeFact::from(vec![Some(1), None])
    );
    assert_eq!(
        inferred.outputs[1].numeric().unwrap().class,
        NumericClass::Double
    );
}

#[test]
fn dimension_placeholders_follow_the_selected_sort_operation() {
    let data = numeric(NumericClass::Double, &[2, 3]);
    for (entry, placeholder) in [
        (&SORT_CATALOG_ENTRY, true),
        (&ARGSORT_CATALOG_ENTRY, true),
        (&ISSORTED_CATALOG_ENTRY, false),
    ] {
        for kind in [data.kind.clone(), ValueKindFact::Logical] {
            for shape in [
                ShapeFact::from(vec![Some(0), Some(1)]),
                ShapeFact::from(vec![Some(0), None]),
                ShapeFact::from(vec![None, Some(2)]),
                ShapeFact::Ranked { rank: 2 },
                ShapeFact::Unknown,
            ] {
                let arg = ValueFact::proven(kind.clone(), shape.clone(), StorageFact::Dense);
                let could_be_dim =
                    !shape.is_definitely_nonscalar() && matches!(kind, ValueKindFact::Numeric(_));
                let result = call(entry, vec![data.clone(), arg.clone()], vec![], 1);
                assert_eq!(
                    result.diagnostics.is_empty(),
                    placeholder || could_be_dim,
                    "{} {arg:?}",
                    entry.identity.name
                );
                if placeholder {
                    let dim = ValueFact::scalar(data.kind.clone());
                    let result = call(
                        entry,
                        vec![data.clone(), arg, dim],
                        vec![
                            LiteralValue::Unknown,
                            LiteralValue::Unknown,
                            LiteralValue::Number(2.),
                        ],
                        1,
                    );
                    assert!(
                        result.diagnostics.is_empty(),
                        "{} {:?}",
                        entry.identity.name,
                        result.diagnostics
                    );
                }
            }
            let arg = ValueFact::proven(
                kind,
                ShapeFact::from(vec![Some(2), Some(1)]),
                StorageFact::Dense,
            );
            assert!(!call(entry, vec![data.clone(), arg], vec![], 1)
                .diagnostics
                .is_empty());
        }
        let bad_dim = ValueFact::proven(data.kind.clone(), ShapeFact::Unknown, StorageFact::Dense);
        assert!(!call(
            entry,
            vec![data.clone(), bad_dim],
            vec![LiteralValue::Unknown, LiteralValue::Number(0.)],
            1
        )
        .diagnostics
        .is_empty());
    }
}
