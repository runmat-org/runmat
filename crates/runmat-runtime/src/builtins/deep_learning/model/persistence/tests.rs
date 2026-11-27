use super::*;
use crate::builtins::{
    common::test_support::builtin_arguments, deep_learning::model::layer_collection::stored_layers,
};
use futures::executor::block_on;

async fn fixture(class: runmat_types::StaticClassIdentity) -> Value {
    use crate::builtins::deep_learning::layers::{
        feature_input_layer_builtin, fully_connected_layer_builtin,
    };
    let input = feature_input_layer_builtin(
        Value::Num(2.),
        builtin_arguments(vec![
            Value::string("Name"),
            Value::string("features"),
            Value::string("Normalization"),
            Value::string("none"),
        ]),
    )
    .await
    .unwrap();
    let projection = fully_connected_layer_builtin(
        None,
        Value::Num(1.),
        builtin_arguments(vec![
            Value::string("Name"),
            Value::string("projection"),
            Value::string("Weights"),
            Value::Tensor(Tensor::new(vec![2., 3.], vec![1, 2]).unwrap()),
            Value::string("Bias"),
            Value::Num(1.),
        ]),
    )
    .await
    .unwrap();
    let values = [input, projection];
    let connections = (class == DAG_NETWORK_CLASS)
        .then(|| super::super::topology::sequential_connections(&values, "test").unwrap());
    super::super::network_object_from_layer_graph(
        class,
        CellArray::new(Vec::from(values), 2, 1).unwrap(),
        connections,
        std::collections::BTreeMap::new(),
        "test",
    )
    .unwrap()
}

fn assert_layer_column(value: &Value) -> &ObjectInstance {
    let Value::Object(network) = value else {
        panic!("canonical network");
    };
    let Some(Value::ObjectArray(layers)) = network.property("Layers") else {
        panic!("typed Layers property");
    };
    assert!(layers.class_name().is(runmat_types::standard::LAYER_CLASS));
    assert_eq!(layers.shape(), [2, 1]);
    assert!(
        matches!(&layers.data()[0], Value::Object(layer) if layer.class_name().is(runmat_builtins::FEATURE_INPUT_LAYER_CLASS))
    );
    assert!(
        matches!(&layers.data()[1], Value::Object(layer) if layer.class_name().is(runmat_builtins::FULLY_CONNECTED_LAYER_CLASS))
    );
    network
}

#[test]
fn legacy_network_mat_cells_upgrade_without_creating_missing_metadata() {
    for class in [SERIES_NETWORK_CLASS, DAG_NETWORK_CLASS] {
        let value = block_on(fixture(class));
        let network = assert_layer_column(&value);
        let stored = stored_layers(network, "test").unwrap();
        // A marker is metadata; it cannot turn sequential topology into a
        // host DAG or merge away malformed connection columns.
        let mut mislabeled = network.clone();
        mislabeled
            .replace_dl_property(
                "Layers",
                Value::Cell(CellArray::new(stored.to_vec(), 2, 1).unwrap()),
            )
            .unwrap();
        mislabeled
            .replace_dl_property(
                "SupportedExecution",
                Value::string(super::super::topology::HOST_DAG_FEEDFORWARD),
            )
            .unwrap();
        assert!(reconcile_serialized_network(&mut mislabeled, None).is_err());
        let mut old = ObjectInstance::new(class.owned());
        old.replace_dl_property(
            "Layers",
            Value::Cell(CellArray::new(stored.to_vec(), 2, 1).unwrap()),
        )
        .unwrap();
        reconcile_serialized_network(&mut old, None).unwrap();
        let old = Value::Object(old);
        let old = assert_layer_column(&old);
        assert_eq!(stored_layers(old, "test").unwrap(), stored);
        assert!(old.property("LayerNames").is_none());
        assert!(old
            .property(super::super::state::STORAGE_PROPERTY)
            .is_none());
    }
}

#[test]
fn layer_graph_mat_reconciles_empty_and_rejects_invalid_connections() {
    use crate::builtins::deep_learning::model::topology::connection_rows;

    let mut empty = ObjectInstance::new(LAYER_GRAPH_CLASS.owned());
    empty
        .replace_dl_property("Layers", string_array(vec![], vec![0, 1], "test").unwrap())
        .unwrap();
    reconcile_serialized_layer_collection(&mut empty, None).unwrap();
    assert!(
        matches!(empty.property("Layers"), Some(Value::ObjectArray(layers))
        if layers.class_name().is(runmat_types::standard::LAYER_CLASS) && layers.shape() == [0, 1])
    );
    assert!(
        matches!(empty.property("Connections"), Some(Value::Object(table))
        if crate::builtins::table::table_height(table).unwrap() == 0)
    );

    let model = block_on(fixture(SERIES_NETWORK_CLASS));
    let model = assert_layer_column(&model);
    let mut old = ObjectInstance::new(LAYER_GRAPH_CLASS.owned());
    old.replace_dl_property(
        "Layers",
        Value::Cell(CellArray::new(stored_layers(model, "test").unwrap().to_vec(), 2, 1).unwrap()),
    )
    .unwrap();
    old.replace_dl_property(
        "Connections",
        connection_rows(
            vec!["features".into(), "features".into()],
            vec!["projection".into(), "projection".into()],
            "test",
        )
        .unwrap(),
    )
    .unwrap();
    let error = reconcile_serialized_layer_collection(&mut old, None).unwrap_err();
    assert!(error.message().contains("duplicate data destination"));
    assert!(matches!(old.property("Layers"), Some(Value::Cell(_))));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn legacy_network_mat_roundtrip_restores_typed_layers_and_prediction() {
    use crate::{
        builtins::io::mat::matfile::{matfile_builtin, matfile_subsasgn},
        context::RuntimeContext,
        execution::RuntimeExecutionService,
        object::indexing::standard_substruct_fixture_from_parts,
    };

    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("legacy-networks.mat");
    let file = Value::string(path.to_string_lossy().into_owned());
    let runtime = || RuntimeContext::new(std::rc::Rc::new(RuntimeExecutionService::new()));
    {
        let writer = runtime();
        block_on(writer.scope(async {
            let series = fixture(SERIES_NETWORK_CLASS).await;
            let dag = fixture(DAG_NETWORK_CLASS).await;
            let mut gelu_layers = stored_layers(assert_layer_column(&series), "test")
                .unwrap()
                .to_vec();
            gelu_layers.push(
                crate::builtins::deep_learning::layer_helpers::layer_object(
                    runmat_types::standard::GELU_LAYER_CLASS,
                    "GELU",
                    vec![(
                        "Approximation",
                        Value::CharArray(runmat_value::CharArray::new_row("tanh")),
                    )],
                    std::collections::BTreeMap::from([(
                        runmat_builtins::DeepLearningLayerOption::Name,
                        Value::string("activation"),
                    )]),
                    "test",
                )
                .unwrap(),
            );
            let gelu = super::super::network_object_from_layer_graph(
                SERIES_NETWORK_CLASS,
                CellArray::new(gelu_layers, 3, 1).unwrap(),
                None,
                std::collections::BTreeMap::new(),
                "test",
            )
            .unwrap();
            let mut legacy_dag = assert_layer_column(&dag).clone();
            let series_payload =
                mat_layer_collection_properties(assert_layer_column(&series), Some(&writer))
                    .unwrap()
                    .expect("SeriesNetwork property projection");
            let dag_payload = mat_layer_collection_properties(&legacy_dag, Some(&writer))
                .unwrap()
                .expect("DAGNetwork property projection");
            for payload in [&series_payload, &dag_payload] {
                let Value::Struct(fields) = payload.value() else {
                    panic!("MAT property envelope");
                };
                assert!(matches!(
                    fields.fields.get("Layers"),
                    Some(Value::Cell(layers)) if layers.shape == [2, 1]
                ));
            }
            let Value::Struct(fields) = dag_payload.value() else {
                unreachable!("MAT property envelope");
            };
            // Reproduce the pre-migration MAT writer input for DAGNetwork.
            legacy_dag
                .replace_dl_property("Layers", fields.fields.get("Layers").unwrap().clone())
                .unwrap();
            assert!(mat_layer_collection_properties(&legacy_dag, Some(&writer))
                .unwrap()
                .is_none());
            let handle = matfile_builtin(
                Some(writer.clone()),
                file.clone(),
                builtin_arguments(vec![Value::string("Writable"), Value::Bool(true)]),
            )
            .await
            .unwrap();
            for (name, value) in [
                ("series", series),
                ("dag", dag),
                ("legacyDag", Value::Object(legacy_dag)),
                ("gelu", gelu),
            ] {
                let member =
                    standard_substruct_fixture_from_parts(".", Value::string(name)).unwrap();
                matfile_subsasgn(Some(writer.clone()), handle.value().clone(), member, value)
                    .await
                    .unwrap();
            }
        }));
    }
    let reader = runtime();
    let restored = block_on(
        crate::dispatcher::call_builtin_async_with_outputs_in_context(&reader, "load", &[file], 1),
    )
    .expect("fresh-session MAT load");
    let Value::Struct(loaded) = restored.value() else {
        panic!("imported variables");
    };
    for (name, class) in [
        ("series", SERIES_NETWORK_CLASS),
        ("dag", DAG_NETWORK_CLASS),
        ("legacyDag", DAG_NETWORK_CLASS),
    ] {
        let net = assert_layer_column(loaded.fields.get(name).unwrap());
        assert!(net.class_name().is(class));
        assert_eq!(net.property("Initialized"), Some(&Value::Bool(true)));
        assert!(matches!(
            net.property("LayerNames"),
            Some(Value::StringArray(_))
        ));
        // SeriesNetwork and DAGNetwork publish cell arrays of char ports.
        assert!(matches!(net.property("InputNames"), Some(Value::Cell(_))));
        assert!(matches!(net.property("OutputNames"), Some(Value::Cell(_))));
        if class == DAG_NETWORK_CLASS {
            let Some(Value::Object(table)) = net.property("Connections") else {
                panic!("expected a restored Connections table");
            };
            let columns = crate::builtins::table::table_variables_ref(table)
                .unwrap()
                .unwrap();
            for (name, expected) in [("Source", "features"), ("Destination", "projection")] {
                let Some(Value::StringArray(column)) = columns.fields.get(name) else {
                    panic!("expected a restored string column: {name}");
                };
                assert_eq!(column.shape, [1, 1]);
                assert_eq!(column.data()[0].as_str(), Some(expected));
            }
        }
        let x = Value::Tensor(Tensor::new(vec![1., 2., 4., 5.], vec![2, 2]).unwrap());
        let y = block_on(
            reader.scope(super::super::predict_deep_learning_object_in_runtime(
                Some(&reader),
                Some(1),
                net.clone(),
                x,
                builtin_arguments(vec![]),
            )),
        )
        .unwrap();
        let [Value::Tensor(y)] = y.as_slice() else {
            panic!("numeric prediction");
        };
        assert_eq!(y.as_f64_slice().unwrap(), &[15., 20.]);
    }

    let Some(Value::Object(gelu_network)) = loaded.fields.get("gelu") else {
        panic!("restored mixed GELU network");
    };
    let Some(Value::ObjectArray(layers)) = gelu_network.property("Layers") else {
        panic!("typed mixed layer column");
    };
    assert_eq!(layers.shape(), [3, 1]);
    let Value::Object(gelu) = &layers.data()[2] else {
        panic!("restored GELU layer")
    };
    assert!(gelu.is_class(runmat_types::standard::GELU_LAYER_CLASS));
    assert_eq!(
        crate::builtins::deep_learning::scalar_text(
            gelu.property("Approximation").unwrap(),
            "test"
        )
        .unwrap(),
        "tanh"
    );
    let prediction = block_on(
        reader.scope(super::super::predict_deep_learning_object_in_runtime(
            Some(&reader),
            Some(1),
            gelu_network.clone(),
            Value::Tensor(Tensor::new(vec![0., -1., -1., 1.], vec![2, 2]).unwrap()),
            builtin_arguments(vec![]),
        )),
    )
    .unwrap();
    let [Value::Tensor(y)] = prediction.as_slice() else {
        panic!("numeric GELU prediction")
    };
    for (actual, expected) in y
        .as_f64_slice()
        .unwrap()
        .iter()
        .zip([-0.04540230591222494, 1.954597694087775])
    {
        assert!((actual - expected).abs() < 1e-13);
    }

    let mut invalid_gelu = gelu.clone();
    invalid_gelu
        .replace_dl_property("Approximation", Value::string("fast"))
        .unwrap();
    assert!(
        crate::builtins::deep_learning::layers::reconcile_serialized_layer(
            &mut invalid_gelu,
            runmat_builtins::DeepLearningLayerKind::Gelu,
            Some(&reader),
        )
        .is_err()
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn dlnetwork_initializes_both_branch_widths_and_restores_mat_prediction() {
    use crate::builtins::{
        deep_learning::{
            graph::{addition_layer, layer_graph_from_layers},
            layers::{
                feature_input_layer_builtin, fully_connected_layer_builtin,
                fully_connected_object_with_bias,
            },
            model::{
                execution::host::network::AdditionAccumulator,
                parameters::{self, ParameterRole},
                topology::connection_rows,
            },
        },
        io::mat::matfile::{matfile_builtin, matfile_subsasgn},
    };
    use crate::{
        call_builtin_sequence_async_with_outputs_in_context as call_sequence,
        context::RuntimeContext, dispatcher::call_builtin_async_with_outputs_in_context as call,
        execution::RuntimeExecutionService,
        object::indexing::standard_substruct_fixture_from_parts,
    };
    use runmat_builtins::DeepLearningLayerOption as OptionKey;
    use std::collections::BTreeMap;
    let runtime = || RuntimeContext::new(std::rc::Rc::new(RuntimeExecutionService::new()));
    let predict = |runtime: &RuntimeContext, net: &Value| {
        let x = Value::Tensor(Tensor::new(vec![2., 3., 4.], vec![1, 3]).unwrap());
        let result = block_on(call_sequence(runtime, "predict", &[net.clone(), x], 1)).unwrap();
        let [Value::Tensor(out)] = result.as_slice() else {
            panic!(
                "expected one numeric branch prediction, got {:?}",
                result.as_slice()
            );
        };
        assert_eq!(out.shape(), [1, 2]);
        assert_eq!(out.as_f64_slice(), Some(&[19.0, 19.0][..]));
    };
    let assert_initialized = |net: &Value| {
        let Value::Object(net) = net else {
            panic!("dlnetwork value")
        };
        assert!(net.class_name().is(DLNETWORK_CLASS));
        assert_eq!(net.property("Initialized"), Some(&Value::Bool(true)));
        assert!(
            matches!(net.property("OutputNames"), Some(Value::Cell(names))
            if crate::builtins::deep_learning::scalar_text(&names.data()[0], "test").ok().as_deref() == Some("sum/out"))
        );
        let Some(Value::ObjectArray(layers)) = net.property("Layers") else {
            panic!("typed Layers column")
        };
        assert_eq!(layers.shape(), [4, 1]);
        for &index in &[1, 2] {
            let Value::Object(dense) = &layers.data()[index] else {
                panic!("learned branch")
            };
            let Some(Value::Tensor(weights)) = dense.property("Weights") else {
                panic!("branch Weights")
            };
            // Each branch consumes x's three features, including the right
            // branch whose neighbor in the physical array emits only two.
            assert_eq!(weights.shape(), [2, 3]);
            assert_eq!(weights.as_f64_slice().unwrap(), &[1.; 6]);
        }
        let parameters = parameters::view(net, "test").unwrap();
        assert_eq!(parameters.len(), 3);
        let bias_layers = parameters
            .iter()
            .filter(|entry| entry.key.role == ParameterRole::Bias)
            .map(|entry| entry.key.layer_name.as_str())
            .collect::<Vec<_>>();
        assert_eq!(bias_layers, ["left"]);
        let Some(Value::Object(table)) = net.property("Connections") else {
            panic!("Connections table")
        };
        assert_eq!(
            super::super::table_rows::text(table, "Connections", "Destination", "test").unwrap(),
            ["sum/in2", "right/in", "sum/in1", "left"]
        );
    };

    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    let file = Value::string(
        directory
            .path()
            .join("branch-dl.mat")
            .to_string_lossy()
            .into_owned(),
    );
    {
        let writer = runtime();
        let graph = block_on(writer.scope(async {
            let x = feature_input_layer_builtin(
                Value::Num(3.0),
                builtin_arguments(vec![Value::string("Name"), Value::string("x")]),
            )
            .await
            .unwrap();
            let left = fully_connected_layer_builtin(
                Some(writer.clone()),
                Value::Num(2.0),
                builtin_arguments(vec![
                    Value::string("Name"),
                    Value::string("left"),
                    Value::string("WeightsInitializer"),
                    Value::string("ones"),
                    Value::string("Bias"),
                    Value::Tensor(Tensor::new(vec![1.0; 2], vec![2, 1]).unwrap()),
                ]),
            )
            .await
            .unwrap();
            let right = fully_connected_object_with_bias(
                2,
                BTreeMap::from([
                    (OptionKey::Name, Value::string("right")),
                    (OptionKey::WeightsInitializer, Value::string("ones")),
                ]),
                false,
                "test",
            )
            .unwrap();
            let sum = addition_layer(2, "sum", AdditionAccumulator::FirstInput, "test").unwrap();
            let objects = vec![x, left, right, sum];
            let edges = connection_rows(
                ["right", "x", "left/out", "x/out"]
                    .map(str::to_owned)
                    .to_vec(),
                ["sum/in2", "right/in", "sum/in1", "left"]
                    .map(str::to_owned)
                    .to_vec(),
                "test",
            )
            .unwrap();
            let graph =
                layer_graph_from_layers(Some(&writer), &objects, Some(&edges), "test").unwrap();
            RootedValue::in_optional_context(graph, Some(&writer)).unwrap()
        }));
        let deferred = block_on(call(
            &writer,
            "dlnetwork",
            &[
                graph.value().clone(),
                Value::string("Initialize"),
                Value::Bool(false),
            ],
            1,
        ))
        .unwrap();
        let Value::Object(net) = deferred.value() else {
            panic!("deferred dlnetwork")
        };
        assert_eq!(net.property("Initialized"), Some(&Value::Bool(false)));
        assert!(!super::super::parameters::all_filled(net, "test").unwrap());
        let initialized = block_on(call(
            &writer,
            "dlnetwork",
            &[
                graph.value().clone(),
                Value::string("OutputNames"),
                Value::string("sum/out"),
            ],
            1,
        ))
        .unwrap();
        assert_initialized(initialized.value());
        predict(&writer, initialized.value());
        block_on(writer.scope(async {
            let handle = matfile_builtin(
                Some(writer.clone()),
                file.clone(),
                builtin_arguments(vec![Value::string("Writable"), Value::Bool(true)]),
            )
            .await
            .unwrap();
            let member = standard_substruct_fixture_from_parts(".", Value::string("net")).unwrap();
            matfile_subsasgn(
                Some(writer.clone()),
                handle.value().clone(),
                member,
                initialized.value().clone(),
            )
            .await
            .unwrap();
        }));
    }
    let reader = runtime();
    let loaded = block_on(call(&reader, "load", &[file], 1)).unwrap();
    let Value::Struct(vars) = loaded.value() else {
        panic!("MAT variables")
    };
    let net = vars.fields.get("net").unwrap();
    assert_initialized(net);
    predict(&reader, net);
}
