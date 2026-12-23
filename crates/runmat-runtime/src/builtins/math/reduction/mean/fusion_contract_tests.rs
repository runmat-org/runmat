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
fn stages(value: &Value, controls: &[Value]) -> Option<Vec<FusionReductionContract>> {
    let fact = value_fact(value);
    futures::executor::block_on(DECLARATION.resolve_stages(FusionReductionContext {
        input: &fact,
        controls,
        requested_outputs: 1,
    }))
    .unwrap()
}
fn single(values: Vec<f32>, shape: Vec<usize>) -> Value {
    Value::Tensor(Tensor::from_f32(values, shape).unwrap())
}

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn publication_carrier_does_not_assume_positive_payload_or_certify_opaque_input() {
    let value = single(vec![-3.0, -5.0, -7.0, -9.0], vec![2, 2, 1]);
    let input = value_fact(&value);
    let controls = [
        Value::Tensor(Tensor::new(vec![2.0, 3.0], vec![1, 2]).unwrap()),
        Value::String("native".into()),
    ];
    let actual = futures::executor::block_on(mean_builtin(
        value,
        crate::builtins::common::test_support::builtin_arguments(controls.to_vec()),
    ))
    .unwrap();
    let mut output = value_fact(&actual);
    output.storage = runmat_types::StorageFact::Unknown;
    let certify = |input: &runmat_types::ValueFact| {
        futures::executor::block_on(DECLARATION.certify_publication_storage(
            FusionReductionContext {
                input,
                controls: &controls,
                requested_outputs: 1,
            },
            &output,
        ))
        .unwrap()
    };
    assert_eq!(certify(&input), Some(runmat_types::StorageFact::Dense));
    for storage in [
        runmat_types::StorageFact::Unknown,
        runmat_types::StorageFact::Sparse,
        runmat_types::StorageFact::Opaque,
    ] {
        let mut wrong = input.clone();
        wrong.storage = storage;
        assert_eq!(certify(&wrong), None);
    }
}

#[test]
fn mean_uses_double_sum_and_actual_valid_count_before_single_restoration() {
    let fact = value_fact(&single(vec![1.0; 6], vec![2, 3]));
    for controls in [
        vec![],
        vec![Value::String(" AlL ".into())],
        vec![Value::CharArray(runmat_value::CharArray::new_row(
            "\u{2003}ALL\u{2003}",
        ))],
        vec![
            Value::Tensor(Tensor::new(vec![], vec![0, 0]).unwrap()),
            Value::Num(2.0),
        ],
        vec![
            Value::Tensor(Tensor::new(vec![0.0, 2.0, 2.0], vec![1, 3]).unwrap()),
            Value::String("NaTiVe".into()),
        ],
        vec![Value::Num(1.0), Value::String("OMITMISSING".into())],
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
                .resolve_stages(&fact)
                .unwrap(),
            Prepared(original).resolve_stages(&fact).unwrap()
        );
    }
    let weights = [Value::String("Weights".into()), Value::Num(1.0)];
    assert!(resources(FusionReductionPreparationQuery {
        controls: FusionReductionControls {
            values: &weights,
            requested_outputs: 1
        },
        input_rank_upper: 2
    })
    .is_none());
    assert!(futures::executor::block_on(parse_arguments(
        crate::call::FunctionArgumentView::from_slice(&weights)
    ))
    .unwrap()
    .weights
    .is_some());
    assert!(
        futures::executor::block_on(prepare(FusionReductionControls {
            values: &weights,
            requested_outputs: 1
        }))
        .unwrap()
        .is_none()
    );
    let duplicate = [
        Value::String("default".into()),
        Value::String("DEFAULT".into()),
    ];
    let original = futures::executor::block_on(parse_arguments(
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
    let input = single(vec![16_777_216.0, 1.0, 1.0], vec![3, 1]);
    let contract = receipt(&input, &[]).unwrap();
    assert_eq!(contract.accumulator_class, NumericClass::Double);
    assert_eq!(contract.output_class, NumericClass::Single);
    assert_eq!(contract.count, FusionReductionCount::SliceLength);
    let actual = futures::executor::block_on(mean_builtin(
        input.clone(),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .unwrap();
    let Value::Tensor(actual) = actual else {
        panic!("Single mean must retain typed carrier");
    };
    assert_eq!(actual.numeric_dtype(), NumericDType::F32);
    assert_eq!(actual.materialize_f64(), vec![5_592_406.0]);
    let omitted = receipt(&input, &[Value::String("omitnan".into())]).unwrap();
    assert_eq!(omitted.count, FusionReductionCount::NonNan);
    assert_eq!(omitted.empty, FusionReductionEmpty::NaN);
    let double = receipt(&input, &[Value::String("double".into())]).unwrap();
    assert_eq!(double.output_class, NumericClass::Double);
    let scalar = single(vec![-0.0], vec![1, 1]);
    assert!(receipt(&scalar, &[]).unwrap().identity);
    let Value::Tensor(result) = futures::executor::block_on(mean_builtin(
        scalar,
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .unwrap() else {
        panic!("Single mean");
    };
    assert!(result.materialize_f64()[0].is_sign_negative());
    let dimensions = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
    assert!(receipt(&input, &[dimensions]).is_none());
}

#[test]
fn vecdim_receipt_keeps_double_scratch_until_single_publication() {
    let input = single(vec![1.0; 2 * 3 * 4], vec![2, 3, 4]);
    let axes = Value::Tensor(Tensor::new(vec![3.0, 2.0], vec![1, 2]).unwrap());
    let controls = [axes.clone(), Value::String("native".into())];
    let sequence = stages(&input, &controls).expect("ordered mean stages");
    assert_eq!(sequence.len(), 2);
    assert_eq!(sequence[0].axes, vec![1]);
    assert_eq!(sequence[0].input_class, NumericClass::Single);
    assert_eq!(sequence[0].accumulator_class, NumericClass::Double);
    assert_eq!(sequence[0].output_class, NumericClass::Double);
    assert_eq!(sequence[0].output_shape, sequence[1].input_shape);
    assert_eq!(sequence[1].axes, vec![2]);
    assert_eq!(sequence[1].input_class, NumericClass::Double);
    assert_eq!(sequence[1].output_class, NumericClass::Single);
    assert!(receipt(&input, &controls).is_none());

    let double = stages(&input, &[axes, Value::String("double".into())]).unwrap();
    assert_eq!(double[0].output_class, NumericClass::Double);
    assert_eq!(double[1].output_class, NumericClass::Double);
    let nested_first = stages(&input, &[Value::Num(2.0)]).unwrap();
    assert_eq!(nested_first.len(), 1);
    assert_eq!(nested_first[0].output_class, NumericClass::Single);
}

#[test]
fn vecdim_out_of_rank_identity_preserves_intermediate_carrier() {
    let input = single(vec![1.0; 6], vec![2, 3]);
    let axes = |first, second| Value::Tensor(Tensor::new(vec![first, second], vec![1, 2]).unwrap());
    let identities = stages(&input, &[axes(4.0, 5.0)]).unwrap();
    assert_eq!(identities.len(), 2);
    assert!(identities.iter().all(|stage| stage.identity));
    assert_eq!(identities[0].output_class, NumericClass::Single);
    assert_eq!(identities[1].input_class, NumericClass::Single);
    assert_eq!(identities[1].output_class, NumericClass::Single);

    let mixed = stages(&input, &[axes(1.0, 4.0)]).unwrap();
    assert!(!mixed[0].identity);
    assert_eq!(mixed[0].output_class, NumericClass::Double);
    assert!(mixed[1].identity);
    assert_eq!(mixed[1].input_class, NumericClass::Double);
    assert_eq!(mixed[1].output_class, NumericClass::Single);
}

#[test]
fn vecdim_singleton_shape_tracks_tensor_until_publication() {
    for input in [
        single(vec![-0.0], vec![1, 1, 1]),
        Value::Tensor(Tensor::new(vec![-0.0], vec![1, 1, 1]).unwrap()),
    ] {
        for template in [None, Some("native"), Some("double")] {
            let mut controls = vec![Value::Num(4.0)];
            if let Some(template) = template {
                controls.push(Value::String(template.into()));
            }
            let contract = receipt(&input, &controls).unwrap();
            assert!(contract.identity);
            assert!(contract.axes.is_empty());
            assert_eq!(contract.accumulator_class, NumericClass::Double);
            let expected_shape = if contract.output_class == NumericClass::Single {
                vec![1, 1, 1]
            } else {
                vec![1, 1]
            };
            assert_eq!(contract.output_shape, expected_shape);
            let actual = futures::executor::block_on(mean_builtin(
                input.clone(),
                crate::builtins::common::test_support::builtin_arguments(controls),
            ))
            .unwrap();
            let fact = value_fact(&actual);
            assert_eq!(fact.numeric().unwrap().class, contract.output_class);
            let shape: Option<Vec<_>> = fact.shape.known_dims().unwrap().into_iter().collect();
            assert_eq!(shape.unwrap(), contract.output_shape);
            let bits = match actual {
                Value::Num(value) => value.to_bits(),
                Value::Tensor(tensor) => tensor.materialize_f64()[0].to_bits(),
                other => panic!("unexpected mean identity carrier {other:?}"),
            };
            assert_eq!(bits, (-0.0f64).to_bits());
        }
    }
    let input = single(vec![3.0, 5.0], vec![1, 1, 2]);
    let axes = |dims: Vec<f64>| Value::Tensor(Tensor::new(dims, vec![1, 2]).unwrap());
    let one = stages(&input, &[Value::Num(3.0)]).unwrap();
    assert_eq!(one[0].output_shape, vec![1, 1]);
    assert_eq!(one[0].output_class, NumericClass::Single);
    let Value::Tensor(one_actual) = futures::executor::block_on(mean_builtin(
        input.clone(),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(3.0)]),
    ))
    .unwrap() else {
        panic!("Single one-element mean is republished as a tensor");
    };
    assert_eq!(one_actual.shape(), one[0].output_shape);
    let pair = stages(&input, &[axes(vec![3.0, 4.0])]).unwrap();
    assert_eq!(pair[0].output_shape, vec![1, 1, 1]);
    assert_eq!(pair[0].output_class, NumericClass::Double);
    assert_eq!(pair[1].input_shape, vec![1, 1, 1]);
    assert_eq!(pair[1].output_shape, vec![1, 1]);
    assert_eq!(pair[1].output_class, NumericClass::Single);
    let Value::Tensor(pair_actual) = futures::executor::block_on(mean_builtin(
        input.clone(),
        crate::builtins::common::test_support::builtin_arguments(vec![axes(vec![3.0, 4.0])]),
    ))
    .unwrap() else {
        panic!("Single vecdim publication remains a tensor");
    };
    assert_eq!(pair_actual.shape(), pair[1].output_shape);
    let double = stages(
        &input,
        &[axes(vec![3.0, 4.0]), Value::String("double".into())],
    )
    .unwrap();
    assert_eq!(double[1].output_shape, vec![1, 1]);
    let double_actual = futures::executor::block_on(mean_builtin(
        input,
        crate::builtins::common::test_support::builtin_arguments(vec![
            axes(vec![3.0, 4.0]),
            Value::String("double".into()),
        ]),
    ))
    .unwrap();
    assert!(matches!(double_actual, Value::Num(4.0)));
}
