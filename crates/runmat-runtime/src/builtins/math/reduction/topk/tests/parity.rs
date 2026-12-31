use super::*;
use runmat_types::{
    CallRequest, LiteralContext, LiteralValue, NumericClass, OutputSelection, RequestedOutputCount,
};

#[test]
fn topk_signatures_counts_and_selector_literals_match_dispatch() {
    use LiteralValue::{Number, Unknown};
    for name in ["maxk", "mink"] {
        let entry = builtin_catalog_entry_by_name(name).unwrap();
        let mut seen = std::collections::HashSet::new();
        for dim in [false, true] {
            for option in [false, true] {
                for (value, literal, valid) in [
                    (Value::Num(1.), Number(1.), true),
                    (Value::Num(0.), Number(0.), true),
                    (
                        Value::Int(IntValue::U8(2)),
                        LiteralValue::Integer {
                            text: "0x02u8".into(),
                            class: NumericClass::UInt8,
                        },
                        true,
                    ),
                    (Value::Num(1.), LiteralValue::Vector(vec![Number(1.)]), true),
                    (Value::Num(-1.), Number(-1.), false),
                    (Value::Num(1.5), Number(1.5), false),
                    (Value::Num(f64::INFINITY), Number(f64::INFINITY), false),
                    (
                        Value::Complex(1., 2.),
                        LiteralValue::Complex {
                            real: "1".into(),
                            imaginary: "2".into(),
                            class: NumericClass::Double,
                        },
                        false,
                    ),
                ] {
                    let mut args = vec![tensor(vec![3., 1., 4., 1., 5., 9.], vec![2, 3]), value];
                    let mut literals = vec![Unknown, literal];
                    if dim {
                        args.push(Value::Num(2.));
                        literals.push(Number(2.));
                    }
                    if option {
                        for s in ["ComparisonMethod", "abs"] {
                            args.push(Value::from(s));
                            literals.push(LiteralValue::String(s.into()));
                        }
                    }
                    for count in 0..=3 {
                        if count <= 2 {
                            let form =
                                TopKForm::for_outputs(entry.descriptor, args.len(), count).unwrap();
                            assert_eq!(form.dimension.is_some(), dim);
                            assert_eq!(form.option.is_some(), option);
                            assert_eq!(form.signature.outputs.len(), count.max(1));
                            seen.insert(form.signature.label);
                        }
                        let inferred = infer_catalog_call(
                            entry,
                            &CallRequest {
                                arguments: args.iter().map(crate::value_fact::value_fact).collect(),
                                literals: LiteralContext::new(literals.clone()),
                                outputs: OutputSelection::new(RequestedOutputCount::Exactly(count)),
                            },
                        );
                        let actual = futures::executor::block_on(
                            crate::call_builtin_sequence_async_with_outputs(name, &args, count),
                        );
                        let expected = valid && count <= 2;
                        assert_eq!(
                            inferred.diagnostics.is_empty(),
                            expected,
                            "{name} {literals:?} {count} {:?}",
                            inferred.diagnostics
                        );
                        assert_eq!(
                            actual.is_ok(),
                            expected,
                            "{name} {literals:?} {count} {:?}",
                            actual.as_ref().err()
                        );
                        if expected && count > 0 {
                            let actual = actual.unwrap();
                            assert_eq!(actual.value().len(), count);
                            assert_eq!(inferred.outputs.len(), count);
                            for (value, fact) in actual.value().iter().zip(&inferred.outputs) {
                                let observed = crate::value_fact::value_fact(value);
                                assert_eq!(observed.kind, fact.kind);
                                assert_eq!(observed.shape, fact.shape, "{name} {literals:?}");
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(seen.len(), entry.descriptor.signatures.len());
    }
}

#[tokio::test]
async fn strided_selection_matches_stable_full_sort_on_every_page() {
    for kind in [TopKKind::Min, TopKKind::Max] {
        for complex in [false, true] {
            for take in [1, 3, 6, 7] {
                let data: Vec<f64> = (0..42)
                    .map(|index| {
                        let row = index % 2;
                        let page = index / 14;
                        let column = (index / 2) % 7;
                        [4., 2., 4., f64::NAN, 1., 2., f64::NAN][column] + (row + 10 * page) as f64
                    })
                    .collect();
                let input = if complex {
                    Value::ComplexTensor(
                        ComplexTensor::new(data.iter().map(|&n| (n, 1.)).collect(), vec![2, 7, 3])
                            .unwrap(),
                    )
                } else {
                    tensor(data.clone(), vec![2, 7, 3])
                };
                let controls = [
                    Value::Num(take as f64),
                    Value::Num(2.),
                    Value::from("ComparisonMethod"),
                    Value::from("real"),
                ];
                let result = evaluate_topk(
                    kind,
                    input,
                    crate::call::FunctionArgumentView::from_slice(&controls),
                )
                .await
                .unwrap();
                let Value::Tensor(indices) = result.indices else {
                    panic!("expected indices")
                };
                assert_eq!(indices.shape(), &[2, take, 3]);
                let indices = indices.materialize_f64();
                let values: Vec<_> = match result.values {
                    Value::Tensor(v) => v.materialize_f64(),
                    Value::ComplexTensor(v) => v
                        .materialize_f64()
                        .into_iter()
                        .map(|(r, i)| {
                            assert_eq!(i, 1.);
                            r
                        })
                        .collect(),
                    _ => panic!("expected selected data"),
                };
                for page in 0..3 {
                    for row in 0..2 {
                        let at = |col: usize| data[row + 2 * col + page * 14];
                        let mut columns: Vec<_> = (0..7).collect();
                        columns.sort_by(|&l, &r| {
                            let (x, y) = (at(l), at(r));
                            x.is_nan().cmp(&y.is_nan()).then_with(|| {
                                let cmp = x.partial_cmp(&y).unwrap_or(Ordering::Equal);
                                if kind == TopKKind::Max {
                                    cmp.reverse()
                                } else {
                                    cmp
                                }
                            })
                        });
                        for (rank, &col) in columns.iter().take(take).enumerate() {
                            let dest = row + 2 * rank + page * 2 * take;
                            assert_eq!(indices[dest], (col + 1) as f64);
                            assert_eq!(values[dest].to_bits(), at(col).to_bits());
                        }
                    }
                }
            }
        }
    }
}
