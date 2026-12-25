use super::*;
use crate::value_fact::value_fact;

fn receipt(value: &Value, controls: &[Value]) -> Option<FusionReductionContract> {
    let fact = value_fact(value);
    futures::executor::block_on(DECLARATION.resolve(FusionReductionContext {
        input: &fact,
        controls,
        requested_outputs: 1,
    }))
    .unwrap()
}
fn single(values: Vec<f32>, shape: Vec<usize>) -> Value {
    Value::Tensor(Tensor::from_f32(values, shape).unwrap())
}

#[test]
fn minimum_preserves_class_negative_zero_and_nan_policy() {
    let fact = value_fact(&single(vec![1.0; 6], vec![2, 3]));
    let empty = || Value::Tensor(Tensor::new(vec![], vec![0, 0]).unwrap());
    for controls in [
        vec![],
        vec![empty(), Value::String("AlL".into())],
        vec![
            empty(),
            empty(),
            Value::String("OMITNAN".into()),
            Value::String("includenan".into()),
        ],
        vec![
            empty(),
            Value::Tensor(Tensor::new(vec![2.0, 1.0, 2.0], vec![1, 3]).unwrap()),
        ],
        vec![empty(), Value::Num(1.0 + 5.0e-7)],
        vec![
            empty(),
            Value::CharArray(runmat_value::CharArray::new_row("ComparisonMethod")),
            Value::String("AbS".into()),
            Value::String("ComparisonMethod".into()),
            Value::String("ReAl".into()),
        ],
    ] {
        let request = FusionReductionControls {
            values: &controls,
            requested_outputs: 1,
        };
        let plan = lexical_plan(&request).expect("existing valid host controls are quoted");
        assert!(resources(FusionReductionPreparationQuery {
            controls: request,
            input_rank_upper: 2
        })
        .is_some());
        let ParsedCall::Reduction(original) = futures::executor::block_on(parse_call(
            crate::call::FunctionArgumentView::from_slice(&controls),
        ))
        .unwrap() else {
            panic!("reduction controls");
        };
        assert_eq!(
            Prepared(plan.materialize().unwrap())
                .resolve(&fact)
                .unwrap(),
            Prepared(original).resolve(&fact).unwrap()
        );
    }
    for controls in [
        vec![
            empty(),
            Value::String("ComparisonMethod".into()),
            Value::String("abs".into()),
        ],
        vec![empty(), Value::String("linear".into())],
        vec![Value::Num(2.0)],
    ] {
        assert!(resources(FusionReductionPreparationQuery {
            controls: FusionReductionControls {
                values: &controls,
                requested_outputs: 1
            },
            input_rank_upper: 2
        })
        .is_none());
        assert!(
            futures::executor::block_on(prepare(FusionReductionControls {
                values: &controls,
                requested_outputs: 1
            }))
            .unwrap()
            .is_none()
        );
    }
    let duplicate = [
        empty(),
        Value::String("all".into()),
        Value::String("ALL".into()),
    ];
    let original = futures::executor::block_on(parse_call(
        crate::call::FunctionArgumentView::from_slice(&duplicate),
    ))
    .err()
    .unwrap();
    assert!(resources(FusionReductionPreparationQuery {
        controls: FusionReductionControls {
            values: &duplicate,
            requested_outputs: 1
        },
        input_rank_upper: 2
    })
    .is_none());
    let fallback = futures::executor::block_on(prepare(FusionReductionControls {
        values: &duplicate,
        requested_outputs: 1,
    }))
    .err()
    .unwrap();
    assert_eq!(original.identifier, fallback.identifier);
    assert_eq!(original.to_string(), fallback.to_string());
    let input = single(vec![0.0, -0.0], vec![2, 1]);
    let contract = receipt(&input, &[]).unwrap();
    assert_eq!(contract.output_class, NumericClass::Single);
    assert_eq!(contract.ties, FusionReductionTies::FirstWithNegativeZero);
    let Value::Tensor(result) = futures::executor::block_on(min_builtin(
        None,
        input.clone(),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .unwrap() else {
        panic!("Single minimum");
    };
    assert!(result.materialize_f64()[0].is_sign_negative());
    let empty = Value::Tensor(Tensor::new(vec![], vec![0, 0]).unwrap());
    let options = [empty.clone(), Value::String("omitnan".into())];
    let nan = single(vec![f32::NAN, f32::NAN], vec![2, 1]);
    assert_eq!(
        receipt(&nan, &options).unwrap().empty,
        FusionReductionEmpty::NaN
    );
    let Value::Tensor(result) = futures::executor::block_on(min_builtin(
        None,
        nan,
        crate::builtins::common::test_support::builtin_arguments(options.to_vec()),
    ))
    .unwrap() else {
        panic!("Single minimum");
    };
    assert!(result.materialize_f64()[0].is_nan());
    assert!(receipt(&input, &[Value::Num(2.0)]).is_none()); // pairwise, not axis
    assert!(receipt(&empty, &[]).is_none());
}
