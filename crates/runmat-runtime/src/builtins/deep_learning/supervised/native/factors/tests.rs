use super::*;
use crate::builtins::deep_learning::layers::{
    bilstm_layer_builtin, feature_input_layer_builtin, lstm_layer_builtin,
    sequence_input_layer_builtin,
};
use crate::builtins::deep_learning::tests::fully_connected_layer_builtin;
use futures::executor::block_on;
use runmat_value::Tensor;

fn option(name: &str, values: Vec<f64>, shape: Vec<usize>) -> (String, Value) {
    (
        name.into(),
        Value::Tensor(Tensor::new(values, shape).unwrap()),
    )
}

fn recurrent_layers(bidirectional: bool) -> Vec<Value> {
    let input = block_on(sequence_input_layer_builtin(
        Value::Num(3.0),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .unwrap();
    let recurrent = if bidirectional {
        block_on(bilstm_layer_builtin(
            Value::Num(2.0),
            crate::builtins::common::test_support::builtin_arguments(vec![]),
        ))
        .unwrap()
    } else {
        block_on(lstm_layer_builtin(
            Value::Num(2.0),
            crate::builtins::common::test_support::builtin_arguments(vec![]),
        ))
        .unwrap()
    };
    vec![input, recurrent]
}

#[test]
fn gru_recurrent_bias_rows_repeat_the_three_gate_factors() {
    let rows = RecurrentGateRows::for_layer(12, DeepLearningLayerKind::Gru, 2).unwrap();
    assert_eq!(rows.factor_count(), 3);
    let indices: Vec<_> = (0..12).map(|index| rows.factor_index(index)).collect();
    assert_eq!(indices, [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2]);
}

#[test]
fn factors_bind_to_typed_roles_and_reject_invalid_mutations() {
    let input = block_on(feature_input_layer_builtin(
        Value::Num(2.0),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .unwrap();
    let dense = block_on(fully_connected_layer_builtin(
        None,
        Value::Num(3.0),
        vec![
            Value::String("WeightLearnRateFactor".into()),
            Value::Num(0.25),
        ],
    ))
    .unwrap();
    let mut layers = vec![input, dense];
    let plan = FactorPlan::admit(&layers, None, "test").unwrap();
    let rows = parameters::view_layers(&layers, "test").unwrap();
    assert_eq!(
        plan.get(&rows[0].key, "test").unwrap().learning.at_slot(0),
        0.25
    );
    assert_eq!(
        plan.get(&rows[1].key, "test").unwrap().learning.at_slot(0),
        1.0
    );
    assert_eq!(plan.get(&rows[0].key, "test").unwrap().l2.at_slot(0), 1.0);
    assert_eq!(plan.get(&rows[1].key, "test").unwrap().l2.at_slot(0), 0.0);
    let Value::Object(layer) = &mut layers[1] else {
        panic!("dense layer expected")
    };
    layer
        .replace_dl_property("BiasL2Factor", Value::Num(f64::NAN))
        .expect("fixture property");
    assert!(FactorPlan::admit(&layers, None, "test").is_err());
}

#[test]
fn lstm_gate_vectors_follow_canonical_row_order_for_all_parameter_roles() {
    let mut layers = recurrent_layers(false);
    let Value::Object(layer) = &mut layers[1] else {
        panic!("LSTM layer expected")
    };
    let (name, value) = option(
        "InputWeightsLearnRateFactor",
        vec![1.0, 2.0, 3.0, 4.0],
        vec![1, 4],
    );
    layer
        .replace_dl_property(&name, value)
        .expect("fixture property");
    let (name, value) = option(
        "RecurrentWeightsL2Factor",
        vec![4.0, 3.0, 2.0, 1.0],
        vec![1, 4],
    );
    layer
        .replace_dl_property(&name, value)
        .expect("fixture property");
    let (name, value) = option("BiasLearnRateFactor", vec![0.0, 1.0, 2.0, 3.0], vec![1, 4]);
    layer
        .replace_dl_property(&name, value)
        .expect("fixture property");
    let rows = parameters::view_layers(&layers, "test").unwrap();
    let plan = FactorPlan::admit(&layers, None, "test").unwrap();
    for row in rows {
        let native = plan
            .get(&row.key, "test")
            .unwrap()
            .native::<f32>(0.1, 0.5, "test")
            .unwrap();
        let expected_rate = match row.key.role {
            ParameterRole::InputWeights => [0.1, 0.2, 0.3, 0.4],
            ParameterRole::RecurrentWeights => [0.1; 4],
            ParameterRole::Bias => [0.0, 0.1, 0.2, 0.3],
            _ => panic!("unexpected recurrent role"),
        };
        let expected_l2 = match row.key.role {
            ParameterRole::RecurrentWeights => [2.0, 1.5, 1.0, 0.5],
            ParameterRole::Bias => [0.0; 4],
            _ => [0.5; 4],
        };
        for gate in 0..4 {
            for unit in 0..2 {
                let (rate, l2) = native.at(gate * 2 + unit);
                assert!((rate - expected_rate[gate]).abs() < 1.0e-6);
                assert!((l2 - expected_l2[gate]).abs() < 1.0e-6);
            }
        }
        let (second_column_rate, _) = native.at(8 + 4);
        assert!((second_column_rate - expected_rate[2]).abs() < 1.0e-6);
    }
}

#[test]
fn bilstm_gate_vectors_include_backward_direction_and_reject_bad_geometry() {
    let mut layers = recurrent_layers(true);
    let Value::Object(layer) = &mut layers[1] else {
        panic!("BiLSTM layer expected")
    };
    let (name, value) = option("BiasL2Factor", (1..=8).map(f64::from).collect(), vec![1, 8]);
    layer
        .replace_dl_property(&name, value)
        .expect("fixture property");
    let rows = parameters::view_layers(&layers, "test").unwrap();
    let bias = rows
        .iter()
        .find(|row| row.key.role == ParameterRole::Bias)
        .unwrap();
    let plan = FactorPlan::admit(&layers, None, "test").unwrap();
    let native = plan
        .get(&bias.key, "test")
        .unwrap()
        .native::<f64>(0.1, 0.25, "test")
        .unwrap();
    for gate in 0..8 {
        for unit in 0..2 {
            let (rate, l2) = native.at(gate * 2 + unit);
            assert_eq!(rate, 0.1);
            assert_eq!(l2, 0.25 * (gate + 1) as f64);
        }
    }
    let Value::Object(layer) = &mut layers[1] else {
        unreachable!()
    };
    let (name, column) = option("BiasL2Factor", (1..=8).map(f64::from).collect(), vec![8, 1]);
    layer
        .replace_dl_property(&name, column)
        .expect("fixture property");
    assert!(FactorPlan::admit(&layers, None, "test").is_err());
    let Value::Object(layer) = &mut layers[1] else {
        unreachable!()
    };
    let (name, short) = option("BiasL2Factor", vec![1.0; 4], vec![1, 4]);
    layer
        .replace_dl_property(&name, short)
        .expect("fixture property");
    assert!(FactorPlan::admit(&layers, None, "test").is_err());
}

#[test]
fn recurrent_constructor_accepts_only_documented_row_vectors() {
    let correct = option("InputWeightsLearnRateFactor", vec![1.0; 4], vec![1, 4]);
    assert!(block_on(lstm_layer_builtin(
        Value::Num(2.0),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String(correct.0.into()),
            correct.1
        ]),
    ))
    .is_ok());
    let wrong_orientation = option("InputWeightsLearnRateFactor", vec![1.0; 4], vec![4, 1]);
    assert!(block_on(lstm_layer_builtin(
        Value::Num(2.0),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String(wrong_orientation.0.into()),
            wrong_orientation.1
        ]),
    ))
    .is_err());
    let wrong_gate_count = option("BiasL2Factor", vec![1.0; 4], vec![1, 4]);
    assert!(block_on(bilstm_layer_builtin(
        Value::Num(2.0),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String(wrong_gate_count.0.into()),
            wrong_gate_count.1
        ]),
    ))
    .is_err());
}
