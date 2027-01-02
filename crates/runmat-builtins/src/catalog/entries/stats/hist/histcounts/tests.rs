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
            class: NumericClass::Double,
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
        &HISTCOUNTS_CATALOG_ENTRY,
    )
}

#[test]
fn explicit_edges_and_bin_counts_produce_double_row_outputs() {
    let result = infer(
        vec![value(&[5, 1]), value(&[1, 6])],
        vec![LiteralValue::Unknown, LiteralValue::Unknown],
        2,
    );
    assert!(result.diagnostics.is_empty());
    assert_eq!(result.outputs[0].shape, value(&[1, 5]).shape);
    assert_eq!(result.outputs[1].shape, value(&[1, 6]).shape);
    assert_eq!(
        result.outputs[0].numeric().unwrap().class,
        NumericClass::Double
    );
    for class in [standard::DATETIME, standard::DURATION] {
        let kind = ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(class.owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(false),
        });
        let dates = |shape: &[usize]| {
            ValueFact::proven(kind.clone(), value(shape).shape, StorageFact::Opaque)
        };
        let time = infer(
            vec![dates(&[5, 1]), dates(&[1, 6])],
            vec![LiteralValue::Unknown; 2],
            3,
        );
        assert!(time.diagnostics.is_empty());
        assert_eq!(time.outputs[0].shape, value(&[1, 5]).shape);
        assert_eq!(time.outputs[1].kind, kind);
        assert_eq!(time.outputs[1].shape, value(&[1, 6]).shape);
        assert_eq!(time.outputs[2].shape, value(&[5, 1]).shape);
    }
    let count = infer(
        vec![value(&[5, 1]), value(&[1, 1])],
        vec![LiteralValue::Unknown, LiteralValue::Number(3.)],
        2,
    );
    assert_eq!(count.outputs[0].shape, value(&[1, 3]).shape);
}

#[test]
fn defaults_and_dynamic_controls_remain_unknown() {
    assert_eq!(
        infer(vec![value(&[5, 1])], vec![LiteralValue::Unknown], 2).outputs[0].shape,
        ShapeFact::Unknown
    );
    let dynamic = infer(
        vec![value(&[5, 1]), value(&[1, 1])],
        vec![LiteralValue::Unknown, LiteralValue::Unknown],
        2,
    );
    assert_eq!(dynamic.outputs[0].shape, ShapeFact::Unknown);
    let huge = infer(
        vec![value(&[5, 1]), value(&[1, 1])],
        vec![LiteralValue::Unknown, LiteralValue::Number(f64::MAX)],
        2,
    );
    assert_eq!(huge.outputs[0].shape, ShapeFact::Unknown);
    let matrix_edges = infer(
        vec![value(&[5, 1]), value(&[2, 3])],
        vec![LiteralValue::Unknown; 2],
        2,
    );
    assert_eq!(matrix_edges.outputs[0].shape, ShapeFact::Unknown);
}

#[test]
fn complex_observations_are_rejected_by_static_admission() {
    let result = infer(vec![complex_value(&[1, 3])], vec![LiteralValue::Unknown], 1);
    assert!(result
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-HISTCOUNTS-DATA"));
    let sparse = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        value(&[1, 3]).shape,
        StorageFact::Sparse,
    );
    assert!(infer(vec![sparse], vec![LiteralValue::Unknown], 1)
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-HISTCOUNTS-DATA"));
}

#[test]
fn third_output_tracks_observation_shape_and_excess_outputs_fail() {
    let result = infer(vec![value(&[2, 3])], vec![LiteralValue::Unknown], 3);
    assert_eq!(result.outputs.len(), 3);
    assert_eq!(result.outputs[2].shape, value(&[2, 3]).shape);
    assert_eq!(
        result.outputs[2].numeric().unwrap().class,
        NumericClass::Double
    );

    let excess = infer(vec![value(&[2, 3])], vec![LiteralValue::Unknown], 4);
    assert!(excess
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-HISTCOUNTS-OUTPUTS"));
}

#[test]
fn descriptor_covers_core_forms() {
    let mut args = vec![value(&[4, 1]); 1];
    args.push(ValueFact::unknown(
        runmat_types::DynamicReason::RuntimeValue,
    ));
    let mut literals = vec![LiteralValue::Unknown; args.len()];
    assert!(infer(args.clone(), literals.clone(), 1)
        .diagnostics
        .is_empty());
    literals[1] = LiteralValue::Character("Normalization".into());
    assert!(!infer(args, literals, 1).diagnostics.is_empty());
    let labels: Vec<&str> = HISTCOUNTS_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"N = histcounts(X)"));
    assert!(labels.contains(&"N = histcounts(X, bins)"));
    assert!(labels.contains(&"[N, edges] = histcounts(X, Name, Value, ...)"));
    assert!(labels.contains(&"[N, edges, bin] = histcounts(X, bins, Name, Value, ...)"));
}

#[test]
fn empty_histogram_edges_never_infer_a_wrapped_bin_count() {
    for shape in [[0, 1], [1, 0], [0, 0], [0, 4], [4, 0]] {
        for result in [
            infer(
                vec![value(&[3, 1]), value(&shape)],
                vec![LiteralValue::Unknown; 2],
                2,
            ),
            infer(
                vec![
                    value(&[3, 1]),
                    ValueFact::unknown(DynamicReason::RuntimeValue),
                    value(&shape),
                ],
                vec![
                    LiteralValue::Unknown,
                    LiteralValue::Character("BinEdges".into()),
                    LiteralValue::Unknown,
                ],
                2,
            ),
        ] {
            assert!(result
                .diagnostics
                .iter()
                .any(|d| d.code == "RM-CATALOG-HISTOGRAM-EDGES"));
            assert_eq!(result.outputs[0].shape, ShapeFact::Unknown);
            assert_eq!(result.outputs[1].shape, ShapeFact::Unknown);
        }
    }
}
