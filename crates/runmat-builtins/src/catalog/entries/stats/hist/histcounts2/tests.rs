use super::*;
use runmat_types::*;

fn value(shape: &[usize]) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(shape.iter().copied().map(Some).collect::<Vec<_>>()),
        StorageFact::Dense,
    )
}

fn complex_value(shape: &[usize]) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Complex,
        }),
        ShapeFact::from(shape.iter().copied().map(Some).collect::<Vec<_>>()),
        StorageFact::Dense,
    )
}

fn infer(arguments: Vec<ValueFact>, literals: Vec<LiteralValue>, count: usize) -> CallInference {
    super::inference::infer(
        &CallRequest {
            arguments,
            literals: LiteralContext::new(literals),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(count)),
        },
        &HISTCOUNTS2_CATALOG_ENTRY,
    )
}

#[test]
fn explicit_edges_determine_matrix_edges_and_original_index_shapes() {
    let result = infer(
        vec![
            value(&[2, 2]),
            value(&[2, 2]),
            value(&[1, 4]),
            value(&[1, 6]),
        ],
        vec![LiteralValue::Unknown; 4],
        5,
    );
    assert!(result.diagnostics.is_empty());
    for (slot, shape) in [[3, 5], [1, 4], [1, 6], [2, 2], [2, 2]].iter().enumerate() {
        assert_eq!(result.outputs[slot].shape, value(shape).shape);
        assert_eq!(
            result.outputs[slot].numeric().unwrap().class,
            NumericClass::Double
        );
    }
}

#[test]
fn scalar_counts_and_unknown_controls_are_conservative() {
    let counts = infer(
        vec![
            value(&[4, 1]),
            value(&[4, 1]),
            value(&[1, 1]),
            value(&[1, 1]),
        ],
        vec![
            LiteralValue::Unknown,
            LiteralValue::Unknown,
            LiteralValue::Number(2.),
            LiteralValue::Number(4.),
        ],
        3,
    );
    assert_eq!(counts.outputs[0].shape, value(&[2, 4]).shape);
    let dynamic = infer(
        vec![value(&[4, 1]), value(&[4, 1])],
        vec![LiteralValue::Unknown; 2],
        3,
    );
    assert_eq!(dynamic.outputs[0].shape, ShapeFact::Unknown);
    let matrix_edges = infer(
        vec![
            value(&[4, 1]),
            value(&[4, 1]),
            value(&[2, 2]),
            value(&[2, 2]),
        ],
        vec![LiteralValue::Unknown; 4],
        3,
    );
    assert_eq!(matrix_edges.outputs[0].shape, ShapeFact::Unknown);
    assert!(!infer(
        vec![value(&[4, 1]), value(&[4, 1])],
        vec![LiteralValue::Unknown; 2],
        6
    )
    .diagnostics
    .is_empty());
}

#[test]
fn complex_observations_are_rejected_by_static_admission() {
    let result = infer(
        vec![complex_value(&[1, 3]), value(&[1, 3])],
        vec![LiteralValue::Unknown; 2],
        1,
    );
    assert!(result
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-HISTCOUNTS2-DATA"));
    let sparse = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        value(&[1, 3]).shape,
        StorageFact::Sparse,
    );
    assert!(infer(
        vec![value(&[1, 3]), sparse],
        vec![LiteralValue::Unknown; 2],
        1,
    )
    .diagnostics
    .iter()
    .any(|diagnostic| diagnostic.code == "RM-CATALOG-HISTCOUNTS2-DATA"));
}

#[test]
fn descriptor_covers_core_forms() {
    let mut args = vec![value(&[4, 1]); 2];
    args.push(ValueFact::unknown(
        runmat_types::DynamicReason::RuntimeValue,
    ));
    let mut literals = vec![LiteralValue::Unknown; args.len()];
    assert!(infer(args.clone(), literals.clone(), 1)
        .diagnostics
        .is_empty());
    literals[2] = LiteralValue::Character("Normalization".into());
    assert!(!infer(args, literals, 1).diagnostics.is_empty());
    let labels: Vec<&str> = HISTCOUNTS2_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"N = histcounts2(X, Y)"));
    assert!(labels.contains(&"N = histcounts2(X, Y, binsX, binsY)"));
    assert!(labels.contains(&"[N, Xedges, Yedges] = histcounts2(X, Y, Name, Value, ...)"));
}

#[test]
fn empty_x_or_y_edges_leave_histogram_dimensions_unknown() {
    for shape in [[0, 1], [1, 0], [0, 0], [0, 4], [4, 0]] {
        for (x, y) in [(shape, [1, 4]), ([1, 4], shape)] {
            let result = infer(
                vec![value(&[3, 1]), value(&[3, 1]), value(&x), value(&y)],
                vec![LiteralValue::Unknown; 4],
                3,
            );
            assert!(result
                .diagnostics
                .iter()
                .any(|d| d.code == "RM-CATALOG-HISTOGRAM-EDGES"));
            assert_eq!(result.outputs[0].shape, ShapeFact::Unknown);
        }
        for option in ["XBinEdges", "YBinEdges"] {
            let result = infer(
                vec![
                    value(&[3, 1]),
                    value(&[3, 1]),
                    ValueFact::unknown(DynamicReason::RuntimeValue),
                    value(&shape),
                ],
                vec![
                    LiteralValue::Unknown,
                    LiteralValue::Unknown,
                    LiteralValue::Character(option.into()),
                    LiteralValue::Unknown,
                ],
                3,
            );
            assert!(result
                .diagnostics
                .iter()
                .any(|d| d.code == "RM-CATALOG-HISTOGRAM-EDGES"));
            assert_eq!(result.outputs[0].shape, ShapeFact::Unknown);
        }
    }
}
