use super::*;
use crate::value_fact::value_fact;

async fn sum_builtin(
    observation: Option<crate::dispatcher::direct_call_observation::CallAdmissionSink>,
    value: Value,
    rest: Vec<Value>,
) -> BuiltinResult<Value> {
    super::super::sum_builtin(
        None,
        observation,
        value,
        crate::builtins::common::test_support::builtin_arguments(rest),
    )
    .await
    .map(|owned| owned.value().clone())
}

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
fn host_classes_and_actual_owner_parser_define_sum_receipt() {
    // Differential against the original operation parser, not a second
    // expected-options table. No extra numerical execution is required.
    let fact = value_fact(&single(vec![1.0; 6], vec![2, 3]));
    for controls in [
        vec![],
        vec![Value::String("AlL".into())],
        vec![Value::CharArray(runmat_value::CharArray::new_row("ALL"))],
        vec![
            Value::Tensor(Tensor::new(vec![], vec![1, 0]).unwrap()),
            Value::Num(2.0),
        ],
        vec![
            Value::Tensor(Tensor::new(vec![2.0, 1.0, 2.0], vec![1, 3]).unwrap()),
            Value::String("NaTiVe".into()),
        ],
        vec![
            Value::Num(1.0 + 5.0e-7),
            Value::String("OMITMISSING".into()),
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
        let original = futures::executor::block_on(parse_arguments(
            crate::call::FunctionArgumentView::from_slice(&controls),
        ))
        .unwrap();
        assert_eq!(
            Prepared(plan.materialize().unwrap())
                .resolve(&fact)
                .unwrap(),
            Prepared(original).resolve(&fact).unwrap()
        );
    }
    let nonvector = [Value::Tensor(Tensor::new(vec![], vec![0, 0]).unwrap())];
    assert!(lexical_plan(&FusionReductionControls {
        values: &nonvector,
        requested_outputs: 1,
    })
    .is_none());
    assert!(futures::executor::block_on(parse_arguments(
        crate::call::FunctionArgumentView::from_slice(&nonvector),
    ))
    .is_err());
    let duplicate = [
        Value::String("default".into()),
        Value::String("DEFAULT".into()),
    ];
    assert!(resources(FusionReductionPreparationQuery {
        controls: FusionReductionControls {
            values: &duplicate,
            requested_outputs: 1
        },
        input_rank_upper: 2
    })
    .is_none());
    let original = futures::executor::block_on(parse_arguments(
        crate::call::FunctionArgumentView::from_slice(&duplicate),
    ))
    .err()
    .unwrap();
    let fallback = futures::executor::block_on(prepare(FusionReductionControls {
        values: &duplicate,
        requested_outputs: 1,
    }))
    .err()
    .unwrap();
    assert_eq!(original.identifier, fallback.identifier);
    assert_eq!(original.to_string(), fallback.to_string());
    let input = single(vec![16_777_216.0, 1.0], vec![2, 1]);
    let base = receipt(&input, &[]).unwrap();
    assert_eq!(base.accumulator_class, NumericClass::Double);
    assert_eq!(base.output_class, NumericClass::Single);
    assert_eq!(base.axes, vec![0]);
    assert_eq!(base.output_shape, vec![1, 1]);
    assert_eq!(
        futures::executor::block_on(sum_builtin(None, input.clone(), vec![])).unwrap(),
        single(vec![16_777_216.0], vec![1, 1])
    );
    let double = receipt(&input, &[Value::String("double".into())]).unwrap();
    assert_eq!(double.output_class, NumericClass::Double);
    assert_eq!(
        futures::executor::block_on(sum_builtin(
            None,
            input.clone(),
            vec![Value::String("double".into())]
        ))
        .unwrap(),
        Value::Num(16_777_217.0)
    );
    let native = receipt(&input, &[Value::String("native".into())]).unwrap();
    assert_eq!(native.output_class, NumericClass::Single);
    let noop = receipt(&input, &[Value::Num(3.0)]).unwrap();
    assert!(noop.identity);
    assert_eq!(noop.output_class, NumericClass::Single);
    assert_eq!(noop.output_shape, vec![2, 1]);
    let double_noop = receipt(&input, &[Value::Num(3.0), Value::String("double".into())]).unwrap();
    assert!(double_noop.identity);
    assert_eq!(double_noop.output_class, NumericClass::Double);
    let nan = single(vec![f32::NAN], vec![1, 1]);
    let omitted = receipt(&nan, &[Value::String("omitnan".into())]).unwrap();
    assert_eq!(omitted.empty, FusionReductionEmpty::PositiveZero);
    assert_eq!(omitted.nan_mode, ReductionNaN::Omit);
    assert_eq!(
        futures::executor::block_on(sum_builtin(
            None,
            nan,
            vec![Value::String("omitnan".into())]
        ))
        .unwrap(),
        single(vec![0.0], vec![1, 1])
    );
    let fact = value_fact(&input);
    assert!(
        futures::executor::block_on(DECLARATION.resolve(FusionReductionContext {
            input: &fact,
            controls: &[Value::Num(0.5)],
            requested_outputs: 1
        }))
        .is_err()
    );
}
