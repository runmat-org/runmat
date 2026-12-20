use super::*;

fn update(role: StateRole, shape: Vec<usize>, value: f64) -> StateUpdate {
    let count = shape.iter().product();
    StateUpdate {
        layer_index: 0,
        role,
        value: Tensor::new(vec![value; count], shape).unwrap(),
    }
}

#[test]
fn publishes_canonical_rows_without_changing_network() {
    let network = super::super::tests::recurrent_network();
    let before = project(&network, "forward").unwrap();
    let result = publish_updates(
        &network,
        vec![
            update(StateRole::CellState, vec![3, 2], 4.0),
            update(StateRole::HiddenState, vec![3, 2], 2.0),
        ],
        "forward",
    )
    .unwrap();
    assert_eq!(project(&network, "forward").unwrap(), before);
    let Value::Object(updated) = apply(network, result, "set.State").unwrap() else {
        panic!("expected network");
    };
    let rows = view(&updated, "forward").unwrap();
    assert_eq!(rows[0].key.role, StateRole::HiddenState);
    assert_eq!(rows[1].key.role, StateRole::CellState);
    for (row, expected) in rows.into_iter().zip([2.0, 4.0]) {
        let shape =
            super::super::super::parameters::numeric_payload_shape(row.value, "State", "forward")
                .unwrap();
        assert_eq!(shape, [3, 2]);
        let Value::Object(wrapper) = row.value else {
            panic!("expected public dlarray State");
        };
        let Value::Tensor(tensor) = wrapper.properties().get("Data").unwrap() else {
            panic!("expected native State payload");
        };
        assert_eq!(tensor.as_f64_slice().unwrap(), &[expected; 6]);
    }
}

#[test]
fn publication_preserves_single_storage() {
    let network = super::super::tests::recurrent_network();
    let value =
        Tensor::from_numeric_storage(runmat_value::NumericStorage::F32(vec![0.25; 3]), vec![3, 1])
            .unwrap();
    let result = publish_updates(
        &network,
        vec![StateUpdate {
            layer_index: 0,
            role: StateRole::HiddenState,
            value,
        }],
        "forward",
    )
    .unwrap();
    let Value::Object(updated) = apply(network, result, "set.State").unwrap() else {
        panic!("expected network");
    };
    let rows = view(&updated, "forward").unwrap();
    let Value::Object(wrapper) = rows[0].value else {
        panic!("expected dlarray");
    };
    let Value::Tensor(tensor) = wrapper.properties().get("Data").unwrap() else {
        panic!("expected tensor");
    };
    assert_eq!(tensor.as_f32_slice().unwrap(), &[0.25; 3]);
}

#[test]
fn rejects_invalid_or_duplicate_updates_atomically() {
    let network = super::super::tests::recurrent_network();
    let before = project(&network, "forward").unwrap();
    let mut unknown = update(StateRole::HiddenState, vec![3, 1], 1.0);
    unknown.layer_index = 4;
    for updates in [
        vec![unknown],
        vec![update(StateRole::HiddenState, vec![2, 1], 1.0)],
        vec![
            update(StateRole::HiddenState, vec![3, 1], 1.0),
            update(StateRole::HiddenState, vec![3, 1], 2.0),
        ],
        vec![
            update(StateRole::HiddenState, vec![3, 1], 1.0),
            update(StateRole::CellState, vec![3, 2], 2.0),
        ],
    ] {
        assert!(admit_updates(&network, &updates, "forward").is_err());
        assert!(publish_updates(&network, updates, "forward").is_err());
        assert_eq!(project(&network, "forward").unwrap(), before);
    }
}

#[test]
fn admits_complete_returned_state_without_replacing_input_rows() {
    let network = super::super::tests::recurrent_network();
    let updates = [
        update(StateRole::HiddenState, vec![3, 2], 2.0),
        update(StateRole::CellState, vec![3, 2], 4.0),
    ];
    assert!(admit_updates(&network, &updates, "forward").is_ok());
    assert_eq!(view(&network, "forward").unwrap().len(), 2);
}
