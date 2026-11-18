use super::*;
use crate::builtins::{
    common::test_support::builtin_arguments, deep_learning::model::import_keras_layers_builtin,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::{builtins::deep_learning::model::table_rows, dispatcher::call_builtin_async};
use futures::executor::block_on;
#[cfg(not(target_arch = "wasm32"))]
use runmat_value::Tensor;
use runmat_value::Value;

const ROW: &str = r#"{
  "class_name": "Sequential", "keras_version": "2.2.4", "backend": "tensorflow",
  "config": {"name": "seq", "layers": [
    {"class_name": "Dense", "config": {"name": "dense", "batch_input_shape": [null, 3],
      "dtype": "float32", "units": 2, "activation": "linear", "use_bias": true,
      "kernel_initializer": {"class_name":"Ones","config":{}},
      "bias_initializer": {"class_name":"Zeros","config":{}},
      "kernel_regularizer":null, "bias_regularizer":null, "activity_regularizer":null,
      "kernel_constraint":null, "bias_constraint":null}},
    {"class_name": "Activation", "config": {"name": "clip", "activation": "relu"}}
  ]}
}"#;

const BRANCH: &str = r#"{
  "class_name": "Model", "keras_version": "2.2.4", "backend": "tensorflow",
  "config": {"name":"fork", "layers":[
    {"name":"x","class_name":"InputLayer","inbound_nodes":[],
     "config":{"name":"x","batch_input_shape":[null,3],"dtype":"float32","sparse":false}},
    {"name":"left","class_name":"Dense","inbound_nodes":[[["x",0,0,{}]]],
     "config":{"name":"left","units":2,"kernel_initializer":"ones","bias_initializer":"ones"}},
    {"name":"right","class_name":"Dense","inbound_nodes":[[["x",0,0,{}]]],
     "config":{"name":"right","units":2,"kernel_initializer":"ones","bias_initializer":"zeros"}},
    {"name":"sum","class_name":"Add","inbound_nodes":[[["right",0,0,{}],["left",0,0,{}]]],
     "config":{"name":"sum","dtype":"float32"}}
  ], "input_layers":[["x",0,0]],"output_layers":[["sum",0,0]]}
}"#;

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn imports_legacy_keras_json_into_typed_layers_and_predicts_through_shared_models() {
    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    for (fixture, filename, expected) in [
        (ROW, "sequential.json", [9.0, 9.0]),
        (BRANCH, "model.json", [19.0, 19.0]),
    ] {
        let path = directory.path().join(filename);
        std::fs::write(&path, fixture).unwrap();
        let imported = block_on(import_keras_layers_builtin(
            None,
            Some(1),
            builtin_arguments(vec![Value::string(path.to_string_lossy().into_owned())]),
        ))
        .expect("public layer import from legacy JSON");
        match imported.value() {
            Value::ObjectArray(row) if filename == "sequential.json" => {
                assert_eq!(row.shape(), [1, 3]);
                assert!(row.class_name().is(runmat_types::standard::LAYER_CLASS));
            }
            Value::Object(graph) if graph.class_name().is(runmat_types::standard::LAYER_GRAPH) => {
                assert!(
                    matches!(graph.property("Layers"), Some(Value::ObjectArray(layers))
                    if layers.shape() == [4, 1])
                );
                let Some(Value::Object(edges)) = graph.property("Connections") else {
                    panic!("typed Connections table")
                };
                assert_eq!(
                    table_rows::text(edges, "Connections", "Source", FUNCTION).unwrap(),
                    ["x", "x", "right", "left"]
                );
                assert_eq!(
                    table_rows::text(edges, "Connections", "Destination", FUNCTION).unwrap(),
                    ["left", "right", "sum/in1", "sum/in2"]
                );
            }
            _ => panic!("typed Keras result"),
        }
        let net = block_on(call_builtin_async("dlnetwork", &[imported.value().clone()])).unwrap();
        let Value::Object(network) = net.value() else {
            panic!("initialized model")
        };
        assert_eq!(network.property("Initialized"), Some(&Value::Bool(true)));
        let x = Value::Tensor(Tensor::new(vec![2., 3., 4.], vec![1, 3]).unwrap());
        let output = block_on(call_builtin_async("predict", &[net.value().clone(), x])).unwrap();
        let Value::Tensor(output) = output.value() else {
            panic!("numeric prediction")
        };
        assert_eq!(output.shape(), [1, 2]);
        assert_eq!(output.as_f64_slice(), Some(expected.as_slice()));
    }
}

#[test]
fn keras_json_declines_ambiguous_artifacts_layers_and_tensor_ports() {
    for (bytes, message) in [
        (
            ROW.replace(
                "\"backend\": \"tensorflow\"",
                "\"backend\": \"tensorflow\", \"backend\": \"theano\"",
            ),
            "duplicate member",
        ),
        (ROW.replace("2.2.4", "3.2.0"), "outside legacy"),
        (
            ROW.replace("\"Activation\"", "\"Lambda\""),
            "layer 'Lambda' is unsupported",
        ),
        (
            BRANCH.replace("\"right\",0,0,{}", "\"right\",1,0,{}"),
            "shared calls",
        ),
        (
            BRANCH.replace("\"right\",0,0,{}", "\"other\",0,0,{}"),
            "unknown or forward tensor producer",
        ),
    ] {
        let error = from_json(bytes.as_bytes(), Options::default(), None).unwrap_err();
        assert!(error.message().contains(message), "{error}");
    }
    for (filename, message) in [
        ("not-opened.h5", "HDF5 model files"),
        ("not-opened.keras", "modern .keras archive"),
        ("saved_model.pb", "SavedModel"),
    ] {
        let error = block_on(import_keras_layers_builtin(
            None,
            Some(1),
            builtin_arguments(vec![Value::string(filename)]),
        ))
        .unwrap_err();
        assert!(error.message().contains(message), "{error}");
    }
}

#[test]
fn keras_image_size_fills_only_unknown_geometry_and_real_output_layers_are_typed() {
    const IMAGE: &str = r#"{"class_name":"Sequential","keras_version":"2.2.4","backend":"tensorflow",
      "config":[{"class_name":"InputLayer","config":{"name":"x","batch_input_shape":[null,null,3,1]}},
      {"class_name":"Activation","config":{"name":"relu","activation":"relu"}}]}"#;
    let size = |width| ImageInputSize {
        height: 2,
        width,
        channels: 1,
    };
    let admitted = from_json(
        IMAGE.as_bytes(),
        Options {
            size: Some(size(3)),
            ..Options::default()
        },
        None,
    )
    .unwrap();
    let Value::ObjectArray(layers) = admitted.value() else {
        panic!("image Layer row")
    };
    let Value::Object(image) = &layers.data()[0] else {
        panic!("image layer")
    };
    assert_eq!(
        ImageInputSize::from_layer(image, FUNCTION).unwrap().height,
        2
    );
    assert!(from_json(
        IMAGE.as_bytes(),
        Options {
            size: Some(size(4)),
            ..Options::default()
        },
        None
    )
    .unwrap_err()
    .message()
    .contains("conflicts"));
    let admitted = from_json(
        ROW.as_bytes(),
        Options {
            output: Some(Output::Regression),
            ..Options::default()
        },
        None,
    )
    .unwrap();
    let Value::ObjectArray(layers) = admitted.value() else {
        panic!("regression Layer row")
    };
    assert!(matches!(layers.data().last(), Some(Value::Object(layer))
        if layer.class_name().is(runmat_builtins::REGRESSION_OUTPUT_LAYER_CLASS)));
}

#[cfg(not(target_arch = "wasm32"))]
mod pretrained {
    use super::*;
    use crate::builtins::{
        deep_learning::model::import_keras_network_builtin, table::categorical_observation_labels,
    };
    use crate::dispatcher::call_builtin_async_with_outputs;
    use hdf5::{types::FixedAscii, File, Group, H5Type};

    fn names(group: &Group, attribute: &str, values: &[&str]) {
        let values = values
            .iter()
            .map(|name| FixedAscii::<128>::from_ascii(name).unwrap())
            .collect::<Vec<_>>();
        group
            .new_attr::<FixedAscii<128>>()
            .shape([values.len()])
            .create(attribute)
            .unwrap()
            .write_raw(&values)
            .unwrap();
    }

    fn dense<T: H5Type>(file: &File, name: &str, kernel: &[T], bias: &[T]) {
        let layer = file.create_group(name).unwrap();
        names(
            &layer,
            "weight_names",
            &[&format!("{name}/bias:0"), &format!("{name}/kernel:0")],
        );
        let contents = layer.create_group(name).unwrap();
        contents
            .new_dataset::<T>()
            .shape([3, 2])
            .create("kernel:0")
            .unwrap()
            .write_raw(kernel)
            .unwrap();
        contents
            .new_dataset::<T>()
            .shape([2])
            .create("bias:0")
            .unwrap()
            .write_raw(bias)
            .unwrap();
    }

    #[test]
    fn keras_json_and_local_hdf5_bind_named_native_weights_before_classification() {
        let _provider = runmat_filesystem::provider_override_lock();
        let directory = tempfile::tempdir().unwrap();
        let model = directory.path().join("model.json");
        let weights = directory.path().join("weights.h5");
        let import = || {
            let labels = runmat_value::StringArray::new(
                vec!["red".to_owned(), "green".to_owned()],
                vec![1, 2],
            )
            .unwrap();
            block_on(import_keras_network_builtin(
                None,
                Some(1),
                builtin_arguments(vec![
                    Value::string(model.to_string_lossy().into_owned()),
                    Value::string("WeightFile"),
                    Value::string(weights.to_string_lossy().into_owned()),
                    Value::string("OutputLayerType"),
                    Value::string("classification"),
                    Value::string("Classes"),
                    Value::StringArray(labels),
                ]),
            ))
        };
        std::fs::write(&model, BRANCH).unwrap();
        {
            let file = File::create(&weights).unwrap();
            names(&file, "layer_names", &["right", "left", "x", "sum"]);
            dense(&file, "left", &[1.0_f32, -0.0, 0., 2., 0., 0.], &[1., 0.]);
            dense(&file, "right", &[0.0_f32, 1., 0., 0., 3., 0.], &[-0., 2.]);
            for name in ["x", "sum"] {
                let layer = file.create_group(name).unwrap();
                layer
                    .new_attr::<f64>()
                    .shape([0])
                    .create("weight_names")
                    .unwrap();
            }
        }
        let net = import().expect("pretrained Model import");
        let Value::Object(object) = net.value() else {
            panic!("pretrained object")
        };
        assert!(object.class_name().is(runmat_types::standard::DAG_NETWORK));
        let Some(Value::ObjectArray(layers)) = object.property("Layers") else {
            panic!("typed Layers")
        };
        let Value::Object(left) = &layers.data()[1] else {
            panic!("named left")
        };
        let Some(Value::Tensor(kernel)) = left.property("Weights") else {
            panic!("bound left kernel")
        };
        assert_eq!(kernel.shape(), [2, 3]);
        assert_eq!(
            kernel.as_f32_slice().unwrap()[1].to_bits(),
            (-0.0_f32).to_bits()
        );
        assert_eq!(kernel.as_f32_slice().unwrap(), [1., 0., 0., 2., 0., 0.]);
        let x = Value::Tensor(Tensor::from_f32(vec![2., 3., 4.], vec![1, 3]).unwrap());
        let scores = block_on(call_builtin_async_with_outputs(
            "classify",
            &[net.value().clone(), x],
            2,
        ))
        .unwrap();
        let Value::OutputList(outputs) = scores.value() else {
            panic!("classifications")
        };
        let [Value::Object(labels), Value::Tensor(scores)] = outputs.as_slice() else {
            panic!("labels and scores")
        };
        assert_eq!(
            categorical_observation_labels(labels).unwrap(),
            [Some("red".into())]
        );
        assert_eq!(scores.as_f32_slice().unwrap(), &[15., 10.]);

        {
            let file = File::open_rw(&weights).unwrap();
            let layer = file.group("left").unwrap().group("left").unwrap();
            layer.unlink("bias:0").unwrap();
            layer.link_soft("/right/right/bias:0", "bias:0").unwrap();
        }
        let error = import().unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:deepLearning:Unsupported"));
        assert!(error.message().contains("non-hard HDF5 links"));

        std::fs::write(&model, ROW).unwrap();
        {
            let file = File::create(&weights).unwrap();
            names(&file, "layer_names", &["dense"]);
            dense(&file, "dense", &[1.0_f64, 0., 0., 2., 0., 0.], &[1., -0.]);
        }
        let net = import().expect("pretrained Sequential import");
        let Value::Object(object) = net.value() else {
            panic!("pretrained object")
        };
        assert!(object
            .class_name()
            .is(runmat_types::standard::SERIES_NETWORK));
        let Some(Value::ObjectArray(layers)) = object.property("Layers") else {
            panic!("typed Layers")
        };
        let Value::Object(layer) = &layers.data()[1] else {
            panic!("trained dense")
        };
        let Some(Value::Tensor(bias)) = layer.property("Bias") else {
            panic!("bound bias")
        };
        assert_eq!(bias.shape(), [2, 1]);
        assert_eq!(
            bias.as_f64_slice().unwrap()[1].to_bits(),
            (-0.0_f64).to_bits()
        );
    }
}
