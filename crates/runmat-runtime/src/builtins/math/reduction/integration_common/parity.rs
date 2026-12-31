use super::*;
use runmat_builtins::{builtin_catalog_entry_by_name, infer_catalog_call, TrapezoidForm};
use runmat_types::{
    CallRequest, LiteralContext, LiteralValue, OutputSelection, RequestedOutputCount,
};

fn matrix(rows: usize, cols: usize) -> Value {
    Value::Tensor(
        Tensor::new(
            (1..=rows * cols).map(|n| n as f64).collect(),
            vec![rows, cols],
        )
        .unwrap(),
    )
}

#[test]
fn trapezoid_call_forms_match_execution_for_coordinates_and_dimensions() {
    use LiteralValue::{Number, Unknown};
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    for name in ["trapz", "cumtrapz"] {
        let entry = builtin_catalog_entry_by_name(name).unwrap();
        let mut labels = std::collections::HashSet::new();
        let y = matrix(2, 3);
        for (args, valid, roles) in [
            (vec![y.clone()], true, (0, None, None)),
            (
                vec![matrix(1, 3), matrix(1, 3), Value::Num(1.)],
                false,
                (1, Some(0), Some(2)),
            ),
            (
                vec![matrix(1, 3), matrix(1, 3), Value::Num(2.)],
                true,
                (1, Some(0), Some(2)),
            ),
            (vec![Value::from("bad")], false, (0, None, None)),
            (vec![y.clone(), Value::Num(2.)], true, (0, None, Some(1))),
            (vec![y.clone(), Value::Num(0.)], false, (0, None, Some(1))),
            (vec![Value::Num(0.5), y.clone()], true, (1, Some(0), None)),
            (vec![matrix(2, 1), y.clone()], true, (1, Some(0), None)),
            (vec![matrix(3, 2), y.clone()], false, (1, Some(0), None)),
            (vec![matrix(1, 6), y.clone()], false, (1, Some(0), None)),
            (
                vec![matrix(1, 3), y.clone(), Value::Num(2.)],
                true,
                (1, Some(0), Some(2)),
            ),
            (
                vec![matrix(1, 3), y.clone(), Value::Num(1.)],
                false,
                (1, Some(0), Some(2)),
            ),
            (
                vec![matrix(2, 3), y.clone(), Value::Num(2.)],
                true,
                (1, Some(0), Some(2)),
            ),
            (
                vec![matrix(3, 2), y.clone(), Value::Num(2.)],
                false,
                (1, Some(0), Some(2)),
            ),
            (
                vec![matrix(1, 3), y.clone(), Value::Bool(true)],
                false,
                (1, Some(0), Some(2)),
            ),
        ] {
            let form = TrapezoidForm::select(
                entry.descriptor,
                args.len(),
                Some(is_scalar_like(&args[0])),
                args.get(1).map(is_dimension_candidate),
            )
            .unwrap();
            assert_eq!((form.samples, form.spacing, form.dimension), roles);
            labels.insert(form.signature.label);
            for n in 0..=2 {
                let request = CallRequest {
                    arguments: args.iter().map(crate::value_fact::value_fact).collect(),
                    literals: LiteralContext::new(
                        args.iter()
                            .map(|x| match x {
                                Value::Num(n) => Number(*n),
                                _ => Unknown,
                            })
                            .collect(),
                    ),
                    outputs: OutputSelection::new(RequestedOutputCount::Exactly(n)),
                };
                let inferred = infer_catalog_call(entry, &request);
                let actual = futures::executor::block_on(
                    crate::call_builtin_sequence_async_with_outputs(name, &args, n),
                );
                let expected = valid && n <= 1;
                assert_eq!(
                    inferred.diagnostics.is_empty(),
                    expected,
                    "{} {args:?} {n} {:?}",
                    form.signature.label,
                    inferred.diagnostics
                );
                assert_eq!(
                    actual.is_ok(),
                    expected,
                    "{} {args:?} {n} {:?}",
                    form.signature.label,
                    actual.as_ref().err()
                );
                if expected && n == 1 {
                    let result = actual.unwrap();
                    assert_eq!(result.value().len(), 1);
                    assert_eq!(inferred.outputs.len(), 1);
                    let observed =
                        crate::value_fact::value_fact(result.value().iter().next().unwrap());
                    assert_eq!(observed.kind, inferred.outputs[0].kind);
                    let expected_shape = &inferred.outputs[0].shape;
                    assert!(
                        observed.shape.is_proven_equivalent(expected_shape),
                        "{name} {args:?}: observed {:?}, inferred {expected_shape:?}",
                        observed.shape
                    );
                }
            }
        }
        assert_eq!(labels.len(), entry.descriptor.signatures.len());
    }
}

#[test]
fn coordinate_matrices_require_extensions_but_vectors_are_portable() {
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    for (name, identifier) in [
        ("trapz", "RunMat:compatibility:TrapzTensorSpacingExtension"),
        (
            "cumtrapz",
            "RunMat:compatibility:CumtrapzTensorSpacingExtension",
        ),
    ] {
        for (x, ok) in [
            (matrix(2, 3), false),
            (matrix(1, 3), true),
            (matrix(3, 1), true),
            (Value::Num(2.), true),
        ] {
            let args = [x, matrix(2, 3), Value::Num(2.)];
            let out = futures::executor::block_on(crate::call_builtin_sequence_async_with_outputs(
                name, &args, 1,
            ));
            if ok {
                assert!(out.is_ok(), "{name}: {:?}", out.as_ref().err());
            } else {
                assert_eq!(out.err().unwrap().identifier(), Some(identifier));
            }
        }
    }
}
