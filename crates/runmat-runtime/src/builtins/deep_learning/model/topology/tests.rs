use super::*;
use crate::builtins::deep_learning::arguments::DeepLearningObjectEdit as _;
use crate::builtins::deep_learning::{layers, training};
use futures::executor::block_on;
use runmat_accelerate_api::{test_support::TestAllocationOwner, NumericElementType};

fn input() -> Value {
    block_on(layers::feature_input_layer_builtin(
        Value::Num(2.0),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .unwrap()
}

fn transform() -> Value {
    block_on(layers::relu_layer_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .unwrap()
}

fn collection(layers: Vec<Value>) -> Value {
    let count = layers.len();
    Value::Cell(CellArray::new(layers, count, 1).unwrap())
}

#[test]
fn every_canonical_layer_is_recognized_without_claiming_executable_forms() {
    for kind in runmat_builtins::DeepLearningLayerKind::ALL {
        let layer = object_with_identity(kind.class(), Vec::<(String, Value)>::new())
            .expect("fixture object");
        validate_forward_layers(&[layer], "set.State")
            .expect("parameter and state inspection recognize every exposed layer class");
    }
}

#[test]
fn sequence_and_feature_inputs_share_the_single_input_topology_rule() {
    let sequence = || {
        object_with_identity(
            runmat_builtins::DeepLearningLayerKind::SequenceInput.class(),
            Vec::<(String, Value)>::new(),
        )
        .expect("fixture object")
    };
    for layers in [
        vec![input(), sequence()],
        vec![sequence(), input()],
        vec![transform(), sequence()],
    ] {
        let error = validate_sequential_topology(&layers, "dlnetwork").unwrap_err();
        assert!(error.to_string().contains("first and only input layer"));
    }
}

#[test]
fn constructor_and_resident_forward_reject_invalid_order_before_provider_access() {
    let output = block_on(layers::regression_layer_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .unwrap();
    for layers in [
        vec![input(), input(), transform()],
        vec![input(), output, transform()],
        vec![transform(), input()],
    ] {
        let invalid = collection(layers);
        let error = block_on(dlnetwork_builtin(vec![invalid.clone()])).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:deepLearning:InvalidInput"));

        let network_owner = block_on(dlnetwork_builtin(vec![collection(vec![
            input(),
            transform(),
        ])]))
        .unwrap();
        let mut network = network_owner.value().clone();
        let Value::Object(object) = &mut network else {
            panic!("network expected")
        };
        object
            .replace_dl_property("Layers", invalid)
            .expect("fixture property");
        let allocation = TestAllocationOwner::new()
            .allocate_zeroed(vec![1, 2], NumericElementType::F64, GpuTensorStorage::Real)
            .unwrap();
        let resident = block_on(training::dlarray_builtin(
            Value::GpuTensor(allocation.handle.clone()),
            crate::builtins::common::test_support::builtin_arguments(vec![]),
        ))
        .unwrap();
        let error = block_on(forward_builtin(
            network,
            resident,
            crate::builtins::common::test_support::builtin_arguments(vec![]),
        ))
        .unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:deepLearning:InvalidInput"));
        assert_eq!(allocation.probe.retirements(), 0);
        drop(allocation.handle);
        assert_eq!(allocation.probe.retirements(), 1);
    }
}

#[test]
fn connected_graphs_are_not_silently_converted_to_sequential_networks() {
    let mut connections = runmat_value::UnboundedStructValueBuilder::new();
    connections.insert("Source", Value::String("first".into()));
    connections.insert("Destination", Value::String("second".into()));
    let graph = object_with_identity(
        super::super::LAYER_GRAPH_CLASS,
        vec![
            ("Layers", collection(vec![input(), transform()])),
            ("Connections", Value::Struct(connections.finish())),
        ],
    )
    .expect("fixture object");
    assert!(layers_from_network_ref(&graph, "dlnetwork").is_err());
    assert!(layers_from_network_value(graph.clone(), "dlnetwork").is_err());
    let error = block_on(dlnetwork_builtin(vec![graph])).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:deepLearning:Unsupported"));
    assert!(error.to_string().contains("Connections"));
}

fn connection_table(sources: &[&str], destinations: &[&str]) -> Value {
    let column = |names: &[&str]| {
        string_array(
            names.iter().map(|&name| name.to_owned()).collect(),
            vec![names.len(), 1],
            "test",
        )
        .unwrap()
    };
    crate::builtins::table::table_from_columns(
        vec!["Source".into(), "Destination".into()],
        vec![column(sources), column(destinations)],
    )
    .unwrap()
}

fn named_predictor_fixture() -> ([Value; 4], Value, runmat_value::StringArray) {
    use runmat_builtins::DeepLearningLayerKind as K;
    use runmat_value::{CharArray, StringArray};

    let input = |name| {
        object_with_identity(
            K::FeatureInput.class(),
            [("Name", name), ("InputSize", Value::Num(2.))],
        )
        .unwrap()
    };
    let layers = [
        input(Value::CharArray(CharArray::new_row("attention_mask"))),
        input(Value::CharArray(CharArray::new_row("入力🧪"))),
        input(Value::string("seg_ids")),
        object_with_identity(
            K::Addition.class(),
            vec![
                ("Name", Value::string("result")),
                ("NumInputs", Value::Num(3.)),
            ],
        )
        .unwrap(),
    ];
    let edges = connection_table(
        &["seg_ids/out", "attention_mask", "入力🧪/out"],
        &["result/in2", "result/in3", "result/in1"],
    );
    let names = StringArray::new(
        vec!["入力🧪".into(), "attention_mask".into(), "seg_ids".into()],
        vec![1, 3],
    )
    .unwrap();
    (layers, edges, names)
}

#[test]
fn declared_predictor_order_is_independent_of_layers_and_connection_rows() {
    use super::super::ports::named_predictors::NamedPredictors;
    use crate::call::FunctionArgumentView;

    let (layers, edges, names) = named_predictor_fixture();
    // Topology still owns destination port order, not the order an importer
    // happened to supply external predictors or Connection-table rows.
    let graph = Topology::inspect(&layers, Some(&edges), "test").unwrap();
    let source = |layer| Some(DataPort { layer, port: 0 });
    assert_eq!(
        graph.data_sources.as_ref().unwrap()[3],
        [source(1), source(2), source(0)]
    );
    let bindings = NamedPredictors::admit(&layers, &names, None, "test").unwrap();
    let source_values = [
        Value::Num(4.),
        Value::Bool(true),
        Value::Int(runmat_value::IntValue::U8(2)),
    ];
    let inputs = bindings
        .bind_named(&[
            ("seg_ids", &source_values[2]),
            ("入力🧪", &source_values[0]),
            ("attention_mask", &source_values[1]),
        ])
        .unwrap();
    let ordered = bindings
        .bind_positional(FunctionArgumentView::from_slice(&source_values))
        .unwrap();
    for bound in [inputs, ordered] {
        for ((input, layer_index), expected) in bound.ordered().zip([1, 0, 2]).zip(&source_values) {
            assert_eq!(input.layer_index, layer_index);
            assert!(
                std::ptr::eq(input.value, expected),
                "values remain borrowed under the caller's roots"
            );
        }
    }
    let error = Topology::for_dlnetwork(&layers, Some(&edges), "test")
        .err()
        .expect("second typed input remains outside the host inference profile");
    assert!(error
        .to_string()
        .contains("layer is not supported by the host DAG inference profile"));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn named_predictor_metadata_roundtrips_exact_order_without_enabling_execution() {
    use super::super::persistence::{fresh_mat_roundtrip, reconcile_serialized_layer_collection};

    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    let (layers, edges, names) = named_predictor_fixture();
    let names = Value::StringArray(names);
    let construct = |edges, initialize| {
        network_object_from_layer_graph(
            DLNETWORK_CLASS,
            CellArray::new(layers.to_vec(), layers.len(), 1).unwrap(),
            Some(edges),
            std::collections::BTreeMap::from([
                ("InputNames".into(), names.clone()),
                ("Initialize".into(), Value::Bool(initialize)),
            ]),
            "test",
        )
    };
    assert!(construct(edges.clone(), true).is_err());
    let unbound = connection_table(
        &["seg_ids", "attention_mask"],
        &["result/in2", "result/in3"],
    );
    let error = construct(unbound, false).unwrap_err();
    assert!(error
        .message()
        .contains("requires every data port to be bound"));
    let network = construct(edges, false).expect("typed named network metadata");
    let Value::Object(source) = &network else {
        panic!("expected dlnetwork");
    };
    assert_eq!(source.property("InputNames"), Some(&public_names(&names)));
    assert_eq!(source.property("Initialized"), Some(&Value::Bool(false)));
    let (reader, loaded) = fresh_mat_roundtrip(
        &network,
        &directory.path().join("named-predictor-network.mat"),
    );
    let loaded = loaded.expect("fresh-session MAT load of named predictor metadata");
    let Value::Struct(workspace) = loaded.value() else {
        panic!("expected named MAT members");
    };
    let Some(Value::Object(restored)) = workspace.fields.get("network") else {
        panic!("expected restored dlnetwork");
    };
    assert!(restored.class_name().is(DLNETWORK_CLASS));
    assert_eq!(restored.property("InputNames"), Some(&public_names(&names)));
    assert_eq!(restored.property("Initialized"), Some(&Value::Bool(false)));
    let layers = super::super::layer_collection::stored_layers(restored, "test").unwrap();
    let graph = Topology::inspect(layers, restored.property("Connections"), "test").unwrap();
    let source = |layer| Some(DataPort { layer, port: 0 });
    assert_eq!(
        graph.data_sources.as_ref().unwrap()[3],
        [source(1), source(2), source(0)]
    );
    let error = block_on(
        reader.scope(super::super::predict_deep_learning_object_in_runtime(
            Some(&reader),
            Some(1),
            restored.clone(),
            Value::Num(1.),
            crate::builtins::common::test_support::builtin_arguments(vec![]),
        )),
    )
    .unwrap_err();
    assert!(error
        .message()
        .contains("multiple named predictors is not supported"));

    for (field, value) in [
        ("Initialized", Value::Bool(true)),
        (
            "InputNames",
            string_array(
                vec!["入力🧪".into(), "seg_ids".into(), "seg_ids".into()],
                vec![1, 3],
                "test",
            )
            .unwrap(),
        ),
    ] {
        let mut invalid = restored.clone();
        invalid.replace_dl_property(field, value).unwrap();
        assert!(reconcile_serialized_layer_collection(&mut invalid, Some(&reader)).is_err());
    }
}

#[test]
fn layer_graph_retains_fan_out_and_ordered_merge_ports_without_executing_a_chain() {
    use crate::builtins::common::test_support::builtin_arguments as args;
    use crate::builtins::deep_learning::graph::layer_graph_builtin;
    use runmat_builtins::DeepLearningLayerKind as K;

    let named = |kind: K, name| {
        object_with_identity(kind.class(), vec![("Name", Value::string(name))]).unwrap()
    };
    let merge = object_with_identity(
        K::Addition.class(),
        vec![
            ("Name", Value::string("merge")),
            ("NumInputs", Value::Num(2.0)),
            (
                "InputNames",
                string_array(vec!["in1".into(), "in2".into()], vec![1, 2], "test").unwrap(),
            ),
        ],
    )
    .unwrap();
    let layers = collection(vec![
        named(K::FeatureInput, "x"),
        named(K::Relu, "left"),
        named(K::Relu, "right"),
        merge,
    ]);
    let graph = |connections| {
        object_with_identity(
            LAYER_GRAPH_CLASS,
            vec![("Layers", layers.clone()), ("Connections", connections)],
        )
        .unwrap()
    };
    let connections = connection_table(
        &["x/out", "left", "x", "right/out"],
        &["right/in", "merge/in2", "left", "merge/in1"],
    );
    let copied = block_on(layer_graph_builtin(args(vec![graph(connections.clone())]))).unwrap();
    let Value::Object(object) = &copied else {
        panic!("canonical graph copy")
    };
    let Some(Value::ObjectArray(typed)) = object.property("Layers") else {
        panic!("typed LayerGraph column")
    };
    assert_eq!(typed.shape(), [4, 1]);
    assert!(typed.class_name().is(runmat_types::standard::LAYER_CLASS));
    assert_eq!(object.property("Connections"), Some(&connections));
    let layer_data = super::super::layer_collection::stored_layers(object, "test").unwrap();
    let ordered = Topology::inspect(layer_data, object.property("Connections"), "test")
        .unwrap()
        .data_sources
        .unwrap();
    let source = |layer| Some(DataPort { layer, port: 0 });
    assert_eq!(
        ordered,
        [
            vec![],
            vec![source(0)],
            vec![source(0)],
            vec![source(2), source(1)]
        ]
    );
    let chain = block_on(layer_graph_builtin(args(vec![Value::ObjectArray(
        typed.clone(),
    )])))
    .unwrap();
    let Value::Object(chain) = chain else {
        panic!("graph from typed layer vector")
    };
    let Some(Value::Object(chain_connections)) = chain.property("Connections") else {
        panic!("sequential Connections table")
    };
    assert_eq!(
        table_rows::text(chain_connections, "Connections", "Destination", "test").unwrap(),
        ["left", "right", "merge/in1"]
    );
    // Metadata inspection may keep a vacant numbered port. An executable
    // dlnetwork must prove every producer before running initializers.
    let error = block_on(dlnetwork_builtin(vec![Value::Object(chain)])).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:deepLearning:Unsupported"));
    assert!(error
        .to_string()
        .contains("requires every data input port to be bound"));
    assert!(layers_from_network_ref(&copied, "trainnet").is_err());

    for (edges, diagnostic) in [
        (
            connection_table(&["left", "right"], &["merge/in2", "merge/in2"]),
            "duplicate data destination",
        ),
        (
            connection_table(&["left"], &["merge/in03"]),
            "invalid destination",
        ),
        (
            connection_table(&["left", "right"], &["right", "left"]),
            "connection cycle",
        ),
    ] {
        let error = block_on(layer_graph_builtin(args(vec![graph(edges)]))).unwrap_err();
        assert!(error.to_string().contains(diagnostic));
    }
}

#[test]
fn managed_numbered_graph_declines_before_reading_connection_rows() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeContext,
        RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
    };
    use std::rc::Rc;

    struct Managed(ManagedHostEffectLedger);
    impl RuntimeParallelService for Managed {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..RuntimeParallelResources::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }
    let input = input();
    let relu = transform();
    let add = crate::builtins::deep_learning::graph::addition_layer(
        2,
        "sum",
        super::super::execution::host::network::AdditionAccumulator::FirstInput,
        "test",
    )
    .unwrap();
    let (named_layers, named_edges, names) = named_predictor_fixture();
    let ledger = ManagedHostEffectLedger::new(0);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Managed(ledger.clone()))),
        );
    let entry = runtime.enter();
    // Invalid Connections is intentional: a finite invocation declines the
    // scratch route before inspecting, copying or decoding any table rows.
    let error = Topology::for_dlnetwork(&[input, relu, add], Some(&Value::Num(0.0)), "dlnetwork")
        .err()
        .expect("managed graph analysis must decline");
    assert_eq!(error.identifier(), Some("RunMat:deepLearning:Unsupported"));
    assert!(error.message().contains("managed host budget"));
    drop(entry);

    // The named approach takes a selected runtime. An unrelated ambient
    // runtime cannot lend it more scratch or constrain an unbounded call.
    let unbounded = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let entry = unbounded.enter();
    let error = Topology::for_named_predictors(
        &named_layers,
        Some(&Value::Num(0.0)),
        &names,
        Some(&runtime),
        "dlnetwork",
    )
    .err()
    .expect("selected managed context must decline before inspecting rows");
    assert!(error.message().contains("managed host budget"));
    drop(entry);
    let _entry = runtime.enter();
    assert!(Topology::for_named_predictors(
        &named_layers,
        Some(&named_edges),
        &names,
        Some(&unbounded),
        "dlnetwork",
    )
    .is_ok());
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn initialized_legacy_dag_routes_branch_parameters_and_executes_addition() {
    use crate::builtins::common::test_support::builtin_arguments as args;
    use crate::builtins::deep_learning::{autodiff, tests::fully_connected_layer_builtin};
    use runmat_builtins::DeepLearningLayerKind as K;

    let input = block_on(layers::feature_input_layer_builtin(
        Value::Num(3.0),
        args(vec![Value::string("Name"), Value::string("x")]),
    ))
    .unwrap();
    let dense = |name, data| {
        block_on(fully_connected_layer_builtin(
            None,
            Value::Num(2.0),
            vec![
                Value::string("Name"),
                Value::string(name),
                Value::string("Weights"),
                Value::Tensor(Tensor::from_f32(data, vec![2, 3]).unwrap()),
                Value::string("Bias"),
                Value::Tensor(Tensor::from_f32(vec![0.; 2], vec![2, 1]).unwrap()),
            ],
        ))
        .unwrap()
    };
    let add = object_with_identity(
        K::Addition.class(),
        vec![
            ("Name", Value::string("sum")),
            ("NumInputs", Value::Num(2.0)),
        ],
    )
    .unwrap();
    let connections = connection_table(
        &["right", "x", "left/out", "x/out"],
        &["sum/in2", "right/in", "sum/in1", "left"],
    );
    let layers = CellArray::new(
        vec![
            input,
            dense("left", vec![1., 0., 0., 2., 0., 0.]),
            dense("right", vec![3., 0., 0., -1., 0., 0.]),
            add,
        ],
        4,
        1,
    )
    .unwrap();
    let network = network_object_from_layer_graph(
        DAG_NETWORK_CLASS,
        layers,
        Some(connections),
        Default::default(),
        "test",
    )
    .unwrap();
    let Value::Object(network) = network else {
        panic!("canonical DAG network")
    };
    assert_eq!(network.property("Initialized"), Some(&Value::Bool(true)));
    let x = Value::Tensor(Tensor::from_f32(vec![2., 3., 4.], vec![1, 3]).unwrap());
    let predict = |input| block_on(predict_deep_learning_object(network.clone(), input, vec![]));
    let output = predict(x.clone()).unwrap();
    let [Value::Tensor(scores)] = output.as_slice() else {
        panic!("DAG prediction")
    };
    assert_eq!(scores.shape(), [1, 2]);
    assert_eq!(scores.as_f32_slice(), Some(&[8., 3.][..]));

    let allocation = TestAllocationOwner::new()
        .allocate_zeroed(vec![1, 3], NumericElementType::F32, GpuTensorStorage::Real)
        .unwrap();
    let resident = predict(Value::GpuTensor(allocation.handle.clone())).unwrap_err();
    assert_eq!(
        resident.identifier(),
        Some("RunMat:deepLearning:Unsupported")
    );
    assert!(resident.message().contains("host predictors"));
    assert_eq!(allocation.probe.retirements(), 0);

    // DAG networks execute on the tape: the traced result equals the
    // untraced one.
    autodiff::with_test_tape(|| {
        let traced = predict(x).unwrap();
        assert!(format!("{traced:?}").contains("[8.0, 3.0]"), "{traced:?}");
    });
}

#[test]
fn connected_gru_hidden_edge_survives_construction_and_accumulates_its_adjoint() {
    use crate::builtins::common::test_support::builtin_arguments as args;
    use crate::builtins::deep_learning::{autodiff, graph::layer_graph_builtin};

    let input = block_on(layers::sequence_input_layer_builtin(
        Value::Num(1.0),
        args(vec![Value::string("Name"), Value::string("x")]),
    ))
    .unwrap();
    let gru = |name, state_in, state_out, mode| {
        let column = |values| Value::Tensor(Tensor::new(values, vec![3, 1]).unwrap());
        block_on(layers::gru_layer_builtin(
            Value::Num(1.0),
            args(vec![
                Value::string("Name"),
                Value::string(name),
                Value::string("HasStateInputs"),
                Value::Bool(state_in),
                Value::string("HasStateOutputs"),
                Value::Bool(state_out),
                Value::string("StateActivationFunction"),
                Value::string("relu"),
                Value::string("OutputMode"),
                Value::string(mode),
                Value::string("InputWeights"),
                column(vec![0.0, 0.0, 1.0]),
                Value::string("RecurrentWeights"),
                column(vec![0.0; 3]),
                Value::string("Bias"),
                column(vec![0.0; 3]),
            ]),
        ))
        .unwrap()
    };
    let connections = connection_table(
        &["x", "first/out", "first/hidden"],
        &["first/in", "second/in", "second/hidden"],
    );
    let graph = object_with_identity(
        LAYER_GRAPH_CLASS,
        vec![
            (
                "Layers",
                collection(vec![
                    input,
                    gru("first", false, true, "sequence"),
                    gru("second", true, false, "last"),
                ]),
            ),
            ("Connections", connections.clone()),
        ],
    )
    .unwrap();
    let graph = block_on(layer_graph_builtin(args(vec![graph]))).unwrap();
    let rooted = block_on(dlnetwork_builtin(vec![graph])).unwrap();
    let net = rooted.value();
    let Value::Object(network) = net else {
        panic!("expected network")
    };
    assert_eq!(network.property("Connections"), Some(&connections));
    let ports =
        super::super::ports::from_layers(layers_from_network_ref(net, "test").unwrap(), "test")
            .unwrap()
            .with_topology(&Topology::from_object(network, "test").unwrap());
    assert_eq!(ports.input_names(), ["x"]);
    assert_eq!(ports.output_names(), ["second"]);
    assert_eq!(state::view(network, "test").unwrap().len(), 1);

    autodiff::with_test_tape(|| {
        let x = block_on(training::dlarray_builtin(
            Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 1, 2]).unwrap()),
            args(vec![Value::string("CBT")]),
        ))
        .unwrap();
        let x = autodiff::annotate_dlarray_value(x).unwrap();
        let outputs = string_array(
            vec!["second".into(), "first/hidden".into()],
            vec![1, 2],
            "test",
        )
        .unwrap();
        let result = block_on(forward_in_runtime(
            None,
            Some(2),
            net.clone(),
            x.clone(),
            args(vec![Value::string("Outputs"), outputs]),
        ))
        .unwrap();
        let Value::OutputList(outputs) = result else {
            panic!("expected port results")
        };
        let outputs = outputs.as_slice();
        let data = |value: &Value| {
            let Value::Tensor(tensor) = admission::forward_data(value) else {
                panic!("numeric dlarray")
            };
            tensor.materialize_f64()
        };
        assert_eq!(data(&outputs[0]), [1.0625]);
        assert_eq!(data(&outputs[1]), [1.25]);
        let loss = autodiff::dlarray_plus_builtin(outputs[0].clone(), outputs[1].clone()).unwrap();
        let dx = block_on(autodiff::dlgradient_direct(loss, args(vec![x]))).unwrap();
        assert_eq!(data(&dx), [0.5625, 0.875]);
    });
}

/// The public InputNames value: a 1-by-N cell array of character vectors.
fn public_names(names: &Value) -> Value {
    let Value::StringArray(names) = names else {
        panic!("declared names are a string row")
    };
    let cells = names
        .data()
        .iter()
        .map(|name| {
            crate::builtins::deep_learning::layer_helpers::character_row(name.as_str().unwrap())
        })
        .collect::<Vec<_>>();
    let count = cells.len();
    Value::Cell(runmat_value::CellArray::new(cells, 1, count).unwrap())
}
