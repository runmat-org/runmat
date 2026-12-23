use super::*;

pub(super) fn recurrent_network() -> ObjectInstance {
    let mut layer = ObjectInstance::new(runmat_builtins::LSTM_LAYER_CLASS.owned());
    layer
        .replace_dl_property("Name", Value::String("memory".into()))
        .expect("fixture property");
    layer
        .replace_dl_property("NumHiddenUnits", Value::Num(3.0))
        .expect("fixture property");
    let layers = vec![Value::Object(layer)];
    let state = initial(&layers, "get.State").unwrap();
    let mut network = ObjectInstance::new(DLNETWORK_CLASS.owned());
    network
        .replace_dl_property("Layers", Value::Cell(CellArray::new(layers, 1, 1).unwrap()))
        .expect("fixture property");
    network
        .replace_dl_property(STORAGE_PROPERTY, state)
        .expect("fixture property");
    network
}

#[test]
fn network_state_table_is_canonical_and_validated() {
    let network = recurrent_network();
    let rows = view(&network, "forward").unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].key.role, StateRole::HiddenState);
    assert_eq!(rows[1].key.role, StateRole::CellState);
    let Value::Object(stored) = network.properties().get(STORAGE_PROPERTY).unwrap() else {
        panic!("stored State table expected");
    };
    let stored_values = super::super::table_rows::values(stored, "State", "forward").unwrap();
    assert!(std::ptr::eq(rows[0].value, &stored_values.data()[0]));
    assert!(std::ptr::eq(rows[1].value, &stored_values.data()[1]));
    super::super::super::class_registration::ensure_network_class_registered(DLNETWORK_CLASS);
    let public = crate::class_registry::lookup_property(
        network.class_name(),
        &runmat_types::MemberName::from("State"),
    )
    .expect("public State property")
    .0;
    assert!(public.is_dependent);
    let private = crate::class_registry::lookup_property(
        network.class_name(),
        &runmat_types::MemberName::from(STORAGE_PROPERTY),
    )
    .expect("private state backing")
    .0;
    assert_eq!(private.get_access, runmat_types::MemberAccess::Private);
    assert_eq!(private.set_access, runmat_types::MemberAccess::Private);
    let Value::Object(table) = project(&network, "get.State").unwrap() else {
        panic!("expected State table")
    };
    let variables = crate::builtins::table::table_variables(&table).unwrap();
    let Value::StringArray(roles) = variables.fields.get("Parameter").unwrap() else {
        panic!("expected string roles")
    };
    assert_eq!(roles.data(), ["HiddenState", "CellState"]);
    let Value::Cell(values) = variables.fields.get("Value").unwrap() else {
        panic!("expected values")
    };
    assert_eq!(values.shape, [2, 1]);
    assert!(!network.properties().contains_key("State"));

    let mut variables = variables;
    let Value::Cell(values) =
        crate::builtins::deep_learning::tests::fixture_field_mut(&mut variables, "Value").unwrap()
    else {
        panic!("expected values")
    };
    crate::builtins::deep_learning::tests::fixture_array_mut(values)[0] =
        Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![3, 1]).unwrap());
    let updated = crate::builtins::table::table_replace_variables_like(&table, variables).unwrap();
    let Value::Object(network) = apply(network, updated, "set.State").unwrap() else {
        panic!("expected network")
    };
    let Value::Object(projected) = project(&network, "get.State").unwrap() else {
        panic!("expected table")
    };
    let variables = crate::builtins::table::table_variables(&projected).unwrap();
    let Value::Cell(values) = variables.fields.get("Value").unwrap() else {
        panic!("expected values")
    };
    assert!(
        matches!(&values.data()[0], Value::Object(object) if object.class_name().is(DLARRAY_CLASS))
    );

    let mut variables = variables;
    let Value::Cell(values) =
        crate::builtins::deep_learning::tests::fixture_field_mut(&mut variables, "Value").unwrap()
    else {
        panic!("expected values")
    };
    crate::builtins::deep_learning::tests::fixture_array_mut(values)[1] =
        Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap());
    let invalid =
        crate::builtins::table::table_replace_variables_like(&projected, variables).unwrap();
    assert!(apply(network.clone(), invalid, "set.State").is_err());
    assert!(project(&network, "get.State").is_ok());
}

#[test]
fn stateless_network_has_an_empty_state_table() {
    let state = initial(&[], "dlnetwork").unwrap();
    let Value::Object(table) = state else {
        panic!("expected table")
    };
    let variables = crate::builtins::table::table_variables(&table).unwrap();
    let Value::Cell(values) = variables.fields.get("Value").unwrap() else {
        panic!("expected values")
    };
    assert_eq!(values.shape, [0, 1]);
}

#[test]
fn missing_state_initialization_preserves_filled_canonical_rows() {
    let mut network = recurrent_network();
    let Value::Cell(layers) = network.properties().get("Layers").unwrap() else {
        panic!("Layers expected")
    };
    let keys = schema::keys(layers.data(), "trainnet").unwrap();
    let supplied = Value::Tensor(Tensor::from_f32(vec![4., 5., 6.], vec![3, 1]).unwrap());
    let empty = Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap());
    let partial = table::table(&keys, vec![supplied.clone(), empty], "trainnet").unwrap();
    network
        .replace_dl_property(STORAGE_PROPERTY, partial)
        .expect("fixture property");

    initialize_missing(&mut network, "trainnet").unwrap();
    let rows = view(&network, "trainnet").unwrap();
    let supplied_data = match rows[0].value {
        Value::Object(wrapper) if wrapper.class_name().is(DLARRAY_CLASS) => {
            wrapper.properties().get("Data").unwrap()
        }
        value => value,
    };
    assert_eq!(supplied_data, &supplied);
    let default_data = match rows[1].value {
        Value::Object(wrapper) if wrapper.class_name().is(DLARRAY_CLASS) => {
            wrapper.properties().get("Data").unwrap()
        }
        value => value,
    };
    let Value::Tensor(default_data) = default_data else {
        panic!("default tensor expected")
    };
    assert_eq!(default_data.shape(), &[3, 1]);
    assert_eq!(default_data.as_f64_slice(), Some(&[0., 0., 0.][..]));
    // Learnables are still unfilled, so filling State must not claim the
    // entire network has been initialized.
    assert_eq!(
        network.properties().get("Initialized"),
        Some(&Value::Bool(false))
    );
}

#[test]
fn malformed_partial_state_does_not_mutate_network() {
    let mut network = recurrent_network();
    let Value::Object(stored) = network.properties().get(STORAGE_PROPERTY).unwrap() else {
        panic!("State table expected")
    };
    let mut variables = crate::builtins::table::table_variables(stored).unwrap();
    let Value::Cell(values) =
        crate::builtins::deep_learning::tests::fixture_field_mut(&mut variables, "Value").unwrap()
    else {
        panic!("State values expected")
    };
    crate::builtins::deep_learning::tests::fixture_array_mut(values)[0] =
        Value::Tensor(Tensor::new(vec![1., 2.], vec![2, 1]).unwrap());
    let invalid = crate::builtins::table::table_replace_variables_like(stored, variables).unwrap();
    network
        .replace_dl_property(STORAGE_PROPERTY, invalid)
        .expect("fixture property");
    let original = network.clone();
    assert!(initialize_missing(&mut network, "trainnet").is_err());
    assert_eq!(network, original);
}
