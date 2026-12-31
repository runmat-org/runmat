use super::*;
use runmat_builtins::{
    builtin_catalog_entry_by_name, infer_catalog_call, GradientAxes, GradientForm,
};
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
fn gradient_call_forms_match_execution_for_axis_order_spacing_and_output_counts() {
    let entry = builtin_catalog_entry_by_name("gradient").unwrap();
    let mut labels = std::collections::HashSet::new();
    let y = matrix(2, 4);
    let x = matrix(1, 4);
    let z = matrix(2, 1);
    let h = Value::Num(2.);
    let volume =
        Value::Tensor(Tensor::new((1..=24).map(f64::from).collect(), vec![2, 4, 3]).unwrap());
    for (args, count, valid) in [
        (vec![y.clone()], 2, true),
        (vec![y.clone(), h.clone()], 2, true),
        (vec![y.clone(), x.clone(), z.clone()], 2, true),
        (vec![y.clone(), h.clone(), z.clone()], 2, true),
        (vec![y.clone(), x.clone()], 2, false),
        (vec![y.clone(), z.clone(), x.clone()], 2, false),
        (vec![y.clone(), matrix(2, 2), z.clone()], 2, false),
        (vec![y.clone(), x.clone(), z.clone(), h.clone()], 2, false),
        (vec![y.clone(), Value::Num(0.)], 2, false),
        (vec![y.clone(), Value::from("bad")], 2, false),
        (vec![y.clone(), matrix(1, 0)], 2, false),
        (vec![x.clone(), matrix(4, 1)], 1, true),
        (vec![matrix(4, 1), x.clone()], 1, true),
        (vec![x.clone(), matrix(2, 2)], 1, false),
        (vec![x.clone(), h.clone(), h.clone()], 1, false),
        (
            vec![volume.clone(), x.clone(), z.clone(), matrix(3, 1)],
            3,
            true,
        ),
        (vec![volume, x, z], 3, false),
    ] {
        let shape = value_shape(&args[0]);
        let axes = GradientAxes::resolve(shape.len(), Some(shape[0]), Some(shape[1])).unwrap();
        assert_eq!(axes.count(), count);
        for n in 0..=count + 1 {
            let expected = valid && n <= count;
            if expected {
                let form = GradientForm::select(axes, args.len() - 1, n).unwrap();
                let index = usize::from(args.len() > 1) + 2 * usize::from(n > 1 || args.len() > 2);
                assert_eq!(
                    form.signature.label,
                    entry.descriptor.signatures[index].label
                );
                labels.insert(form.signature.label);
            }
            let request = CallRequest {
                arguments: args.iter().map(crate::value_fact::value_fact).collect(),
                literals: LiteralContext::new(
                    args.iter()
                        .map(|x| match x {
                            Value::Num(n) => LiteralValue::Number(*n),
                            _ => LiteralValue::Unknown,
                        })
                        .collect(),
                ),
                outputs: OutputSelection::new(RequestedOutputCount::Exactly(n)),
            };
            let inferred = infer_catalog_call(entry, &request);
            let actual = futures::executor::block_on(
                crate::call_builtin_sequence_async_with_outputs("gradient", &args, n),
            );
            assert_eq!(
                inferred.diagnostics.is_empty(),
                expected,
                "{args:?} {n} {:?}",
                inferred.diagnostics
            );
            assert_eq!(
                actual.is_ok(),
                expected,
                "{args:?} {n} {:?}",
                actual.as_ref().err()
            );
            if expected && n > 0 {
                let values = actual.unwrap();
                assert_eq!(values.value().len(), n);
                assert_eq!(inferred.outputs.len(), n);
                for (v, fact) in values.value().iter().zip(inferred.outputs.iter()) {
                    let observed = crate::value_fact::value_fact(v);
                    assert_eq!(observed.kind, fact.kind);
                    assert_eq!(observed.shape, fact.shape);
                }
            }
        }
    }
    assert_eq!(labels.len(), entry.descriptor.signatures.len());
}
