use super::*;
use runmat_types::{
    LiteralContext, LiteralValue, NumericClass, NumericDomain, NumericFact, OutputSelection,
    RequestedOutputCount,
};

#[path = "tests/options.rs"]
mod options;

#[test]
fn variadic_empty_placeholders_preserve_dimension_and_default_inference() {
    for selector in [LiteralValue::Number(2.0), LiteralValue::Vector(vec![])] {
        let expected = if matches!(selector, LiteralValue::Number(_)) {
            vec![Some(2), Some(1)]
        } else {
            vec![Some(1), Some(3)]
        };
        let result = infer_logical(
            &request(
                ShapeFact::from(vec![Some(2), Some(3)]),
                vec![
                    LiteralValue::Unknown,
                    LiteralValue::Vector(vec![]),
                    selector,
                    LiteralValue::Vector(vec![]),
                ],
            ),
            &crate::ALL_CATALOG_ENTRY,
            LogicalReductionKind::All,
        );
        assert!(result.diagnostics.is_empty());
        assert_eq!(result.outputs[0].shape, ShapeFact::from(expected));
    }
}

fn request(shape: ShapeFact, literals: Vec<LiteralValue>) -> runmat_types::CallRequest {
    let argument_count = literals.len().max(1);
    let input = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        shape,
        StorageFact::Dense,
    );
    let mut arguments = vec![input];
    arguments.resize_with(argument_count, || {
        ValueFact::unknown(DynamicReason::RuntimeValue)
    });
    runmat_types::CallRequest {
        arguments,
        literals: LiteralContext::new(literals),
        outputs: OutputSelection::new(RequestedOutputCount::One),
    }
}

#[test]
fn empty_reductions_distinguish_default_from_explicit_axes() {
    for name in ["sum", "prod", "mean", "median", "std", "var", "all", "any"] {
        let entry = crate::builtin_catalog_entry_by_name(name).unwrap();
        for (rows, cols) in [(0, 0), (0, 3), (3, 0)] {
            for axis in [None, Some(1), Some(2)] {
                let mut literals = vec![LiteralValue::Unknown];
                if let Some(dim) = axis {
                    if matches!(name, "std" | "var") {
                        literals.push(LiteralValue::Number(0.0));
                    }
                    literals.push(LiteralValue::Number(dim as f64));
                }
                let req = request(ShapeFact::from(vec![Some(rows), Some(cols)]), literals);
                let result = crate::infer_catalog_call(entry, &req);
                let expected = match axis {
                    None if rows == 0 && cols == 0 => [1, 1],
                    Some(2) => [rows, 1],
                    _ => [1, cols],
                };
                assert!(
                    result.diagnostics.is_empty(),
                    "{name} {axis:?}: {:?}",
                    result.diagnostics
                );
                assert_eq!(
                    result.outputs[0].shape.known_dims(),
                    Some(expected.map(Some).to_vec()),
                    "{name} {rows}x{cols} {axis:?}"
                );
            }
        }
    }
}

#[test]
fn logical_reductions_preserve_rank_and_reduce_known_dimensions() {
    for name in ["all", "any"] {
        let entry = crate::builtin_catalog_entry_by_name(name).unwrap();
        for (rows, cols) in [(4, 0), (1, 0)] {
            let mut req = request(
                ShapeFact::from(vec![Some(rows), Some(cols)]),
                vec![LiteralValue::Unknown, LiteralValue::Number(2.0)],
            );
            req.arguments[0].storage = StorageFact::Sparse;
            let result = crate::infer_catalog_call(entry, &req);
            assert!(result.diagnostics.is_empty());
            assert_eq!(result.outputs[0].storage, StorageFact::Sparse);
            assert_eq!(
                result.outputs[0].shape.known_dims().unwrap(),
                [Some(rows), Some(1)]
            );
        }
    }
    let shape = ShapeFact::from(vec![Some(2), Some(3), Some(4)]);
    let default = infer_logical(
        &request(shape.clone(), vec![LiteralValue::Unknown]),
        &crate::ALL_CATALOG_ENTRY,
        LogicalReductionKind::All,
    );
    assert_eq!(
        default.outputs[0].shape,
        ShapeFact::from(vec![Some(1), Some(3), Some(4)])
    );

    let along_two = infer_logical(
        &request(
            shape,
            vec![LiteralValue::Unknown, LiteralValue::Number(2.0)],
        ),
        &crate::ANY_CATALOG_ENTRY,
        LogicalReductionKind::Any,
    );
    assert_eq!(
        along_two.outputs[0].shape,
        ShapeFact::from(vec![Some(2), Some(1), Some(4)])
    );
}

#[test]
fn all_selector_produces_a_logical_scalar() {
    let result = infer_logical(
        &request(
            ShapeFact::from(vec![Some(2), Some(3)]),
            vec![LiteralValue::Unknown, LiteralValue::String("all".into())],
        ),
        &crate::ANY_CATALOG_ENTRY,
        LogicalReductionKind::Any,
    );
    assert_eq!(result.outputs[0].kind, ValueKindFact::Logical);
    assert_eq!(result.outputs[0].shape, ShapeFact::Scalar);
}

#[test]
fn vecdim_reduces_each_selected_dimension_without_changing_rank() {
    let result = infer_logical(
        &request(
            ShapeFact::from(vec![Some(2), Some(3), Some(4)]),
            vec![
                LiteralValue::Unknown,
                LiteralValue::Vector(vec![LiteralValue::Number(1.0), LiteralValue::Number(3.0)]),
            ],
        ),
        &crate::ALL_CATALOG_ENTRY,
        LogicalReductionKind::All,
    );
    assert_eq!(
        result.outputs[0].shape,
        ShapeFact::from(vec![Some(1), Some(3), Some(1)])
    );
}

#[test]
fn unknown_selector_may_reduce_all_dimensions_and_change_rank() {
    let result = infer_logical(
        &request(
            ShapeFact::from(vec![Some(2), Some(3), Some(4)]),
            vec![LiteralValue::Unknown, LiteralValue::Unknown],
        ),
        &crate::ANY_CATALOG_ENTRY,
        LogicalReductionKind::Any,
    );
    assert_eq!(result.outputs[0].shape, ShapeFact::Unknown);
    assert_eq!(result.outputs[0].storage, StorageFact::Unknown);
}

#[test]
fn invalid_input_and_arity_are_diagnostics_not_invented_facts() {
    let mut request = runmat_types::CallRequest {
        arguments: vec![
            ValueFact::scalar(ValueKindFact::String),
            ValueFact::unknown(DynamicReason::RuntimeValue),
            ValueFact::unknown(DynamicReason::RuntimeValue),
            ValueFact::unknown(DynamicReason::RuntimeValue),
        ],
        literals: LiteralContext::new(vec![LiteralValue::Unknown; 4]),
        outputs: OutputSelection::new(RequestedOutputCount::Exactly(2)),
    };
    let result = infer_logical(
        &request,
        &crate::ALL_CATALOG_ENTRY,
        LogicalReductionKind::All,
    );
    assert!(result
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-LOGICAL-REDUCTION-INPUT"));
    assert!(!result
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-LOGICAL-REDUCTION-ARITY"));
    assert!(result
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-TYPE-CALL-ARITY"));

    request.arguments.clear();
    let missing = infer_logical(
        &request,
        &crate::ANY_CATALOG_ENTRY,
        LogicalReductionKind::Any,
    );
    assert!(missing
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-LOGICAL-REDUCTION-ARITY"));
}
