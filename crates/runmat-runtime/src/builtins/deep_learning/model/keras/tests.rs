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

#[cfg(not(target_arch = "wasm32"))]
fn bias_free_row() -> String {
    // A nonzero but unused initializer must not become a Dense bias.
    ROW.replace("\"use_bias\": true", "\"use_bias\": false")
        .replace("\"class_name\":\"Zeros\"", "\"class_name\":\"Ones\"")
}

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

const IMAGE_FLATTEN: &str = r#"{
  "class_name": "Sequential", "keras_version": "2.3.1", "backend": "tensorflow",
  "config": {"name": "image_model", "layers": [
    {"class_name":"InputLayer","config":{"name":"x","batch_input_shape":[null,2,3,2],
      "dtype":"float32","sparse":false}},
    {"class_name":"Flatten","config":{"name":"flatten","trainable":true,
      "data_format":"channels_last"}},
    {"class_name":"Dense","config":{"name":"dense","units":2,"use_bias":false,
      "dtype":"float32","activation":"linear"}}
  ]}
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
        let imported = block_on(call_builtin_async(
            "importKerasLayers",
            &[Value::string(path.to_string_lossy().into_owned())],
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

    let path = directory.path().join("bias_free.json");
    std::fs::write(&path, bias_free_row()).unwrap();
    let imported = block_on(call_builtin_async(
        "importKerasLayers",
        &[Value::string(path.to_string_lossy().into_owned())],
    ))
    .unwrap();
    let net = block_on(call_builtin_async("dlnetwork", &[imported.value().clone()])).unwrap();
    let Value::Object(network) = net.value() else {
        panic!("initialized kernel-only network")
    };
    let slots = super::super::parameters::view(network, FUNCTION).unwrap();
    assert!(matches!(slots.as_slice(), [slot]
        if slot.key.role == super::super::parameters::ParameterRole::Weights));
    let x = Value::Tensor(Tensor::new(vec![2., 3., 4.], vec![1, 3]).unwrap());
    let result = block_on(call_builtin_async("predict", &[net.value().clone(), x])).unwrap();
    assert!(matches!(result.value(), Value::Tensor(y) if y.as_f64_slice() == Some(&[9., 9.][..])));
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
            ROW.replace("\"use_bias\": true", "\"use_bias\": \"false\""),
            "Dense use_bias must be logical",
        ),
        (
            ROW.replace("\"Activation\"", "\"Lambda\""),
            "layer 'Lambda' is unsupported",
        ),
        (
            IMAGE_FLATTEN.replace("channels_last", "channels_first"),
            "Flatten requires channels_last data_format",
        ),
        (
            IMAGE_FLATTEN.replace(",\n      \"data_format\":\"channels_last\"", ""),
            "Flatten requires channels_last data_format",
        ),
        (
            IMAGE_FLATTEN.replace("[null,2,3,2]", "[null,12]"),
            "Flatten requires a 2-D image input",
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
    #[cfg(target_arch = "wasm32")]
    {
        let error = block_on(import_keras_layers_builtin(
            None,
            Some(1),
            builtin_arguments(vec![Value::string("not-opened.h5")]),
        ))
        .unwrap_err();
        assert!(error.message().contains("native HDF5 model files"));
    }
}

#[test]
fn keras_image_size_fills_only_unknown_geometry_and_real_output_layers_are_typed() {
    const IMAGE: &str = r#"{"class_name":"Sequential","keras_version":"2.2.4","backend":"tensorflow",
      "config":[{"class_name":"InputLayer","config":{"name":"x","batch_input_shape":[null,null,3,1]}},
      {"class_name":"Activation","config":{"name":"relu","activation":"relu"}},
      {"class_name":"Flatten","config":{"name":"flatten","data_format":"channels_last"}}]}"#;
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
    assert!(matches!(&layers.data()[2], Value::Object(flatten)
        if flatten.class_name().is(runmat_builtins::DeepLearningLayerKind::KerasFlattenCStyle.class())));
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
    use crate::builtins::table::categorical_observation_labels;
    use crate::dispatcher::call_builtin_async_with_outputs;
    /// Fixture HDF5 files are close-on-exec, like the importer's: a program a
    /// concurrent test starts must not inherit their descriptors and locks.
    fn h5_file<'a>(
        path: &'a std::path::Path,
        open: impl FnOnce(&'a std::path::Path) -> hdf5::Result<hdf5::File>,
    ) -> hdf5::File {
        crate::builtins::io::hdf5::hdf5_descriptors::with_close_on_exec(path, open).unwrap()
    }

    use hdf5::{
        types::{FixedAscii, FixedUnicode, VarLenAscii, VarLenUnicode},
        File, Group, H5Type,
    };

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

    fn unicode_names(group: &Group, attribute: &str, values: &[&str]) {
        let values = values
            .iter()
            .map(|text| text.parse::<FixedUnicode<128>>().unwrap())
            .collect::<Vec<_>>();
        group
            .new_attr::<FixedUnicode<128>>()
            .shape([values.len()])
            .create(attribute)
            .unwrap()
            .write_raw(&values)
            .unwrap();
    }

    fn variable_scalar(group: &Group, attribute: &str, text: &str) {
        group
            .new_attr::<VarLenAscii>()
            .create(attribute)
            .unwrap()
            .write_scalar(&VarLenAscii::from_ascii(text).unwrap())
            .unwrap();
    }

    fn dense<T: H5Type>(group: &Group, name: &str, kernel: &[T], bias: Option<&[T]>) {
        dense_with_names(group, name, kernel, bias, names);
    }

    fn dense_with_names<T: H5Type>(
        group: &Group,
        name: &str,
        kernel: &[T],
        bias: Option<&[T]>,
        names: fn(&Group, &str, &[&str]),
    ) {
        dense_with_shape(group, name, [3, 2], kernel, bias, names);
    }

    fn dense_with_shape<T: H5Type>(
        group: &Group,
        name: &str,
        shape: [usize; 2],
        kernel: &[T],
        bias: Option<&[T]>,
        names: fn(&Group, &str, &[&str]),
    ) {
        let layer = group.create_group(name).unwrap();
        let kernel_name = format!("{name}/kernel:0");
        if bias.is_some() {
            names(
                &layer,
                "weight_names",
                &[&format!("{name}/bias:0"), &kernel_name],
            );
        } else {
            names(&layer, "weight_names", &[&kernel_name]);
        }
        let contents = layer.create_group(name).unwrap();
        contents
            .new_dataset::<T>()
            .shape(shape)
            .create("kernel:0")
            .unwrap()
            .write_raw(kernel)
            .unwrap();
        if let Some(bias) = bias {
            contents
                .new_dataset::<T>()
                .shape([shape[1]])
                .create("bias:0")
                .unwrap()
                .write_raw(bias)
                .unwrap();
        }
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
            block_on(call_builtin_async_with_outputs(
                "importKerasNetwork",
                &[
                    Value::string(model.to_string_lossy().into_owned()),
                    Value::string("WeightFile"),
                    Value::string(weights.to_string_lossy().into_owned()),
                    Value::string("OutputLayerType"),
                    Value::string("classification"),
                    Value::string("Classes"),
                    Value::StringArray(labels),
                ],
                1,
            ))
        };
        let branch = BRANCH.replace(
            "\"name\":\"right\",\"units\":2",
            "\"name\":\"right\",\"units\":2,\"use_bias\":false",
        );
        std::fs::write(&model, branch).unwrap();
        {
            let file = h5_file(&weights, File::create);
            // Legacy save_weights writes these root scalars as Python bytes.
            // Only the actual manifest is needed to bind this JSON model.
            variable_scalar(&file, "keras_version", "2.2.4");
            variable_scalar(&file, "backend", "tensorflow");
            names(&file, "layer_names", &["right", "left", "x", "sum"]);
            dense(
                &file,
                "left",
                &[1.0_f32, -0.0, 0., 2., 0., 0.],
                Some(&[1., 0.]),
            );
            dense(&file, "right", &[0.0_f32, 1., 0., 0., 3., 0.], None);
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
        assert_eq!(scores.as_f32_slice().unwrap(), &[15., 8.]);

        // The architecture route consumes the same split/unsplit manifests
        // and actual checkpoint tensors, without appending a loss to JSON.
        let graph = block_on(call_builtin_async(
            "importKerasLayers",
            &[
                Value::string(model.to_string_lossy().into_owned()),
                Value::string("ImportWeights"),
                Value::Bool(true),
                Value::string("WeightFile"),
                Value::string(weights.to_string_lossy().into_owned()),
            ],
        ))
        .expect("weighted JSON LayerGraph through the public dispatcher");
        assert!(matches!(graph.value(), Value::Object(graph)
            if graph.class_name().is(runmat_types::standard::LAYER_GRAPH)));
        let assembled =
            block_on(call_builtin_async("dlnetwork", &[graph.value().clone()])).unwrap();
        let x = Value::Tensor(Tensor::from_f32(vec![2., 3., 4.], vec![1, 3]).unwrap());
        let y = block_on(call_builtin_async(
            "predict",
            &[assembled.value().clone(), x],
        ))
        .unwrap();
        assert!(matches!(y.value(), Value::Tensor(y) if y.as_f32_slice() == Some(&[15.,8.][..])));

        {
            let file = h5_file(&weights, File::open_rw);
            let layer = file.group("left").unwrap().group("left").unwrap();
            layer.unlink("bias:0").unwrap();
            layer.link_soft("/right/right/bias:0", "bias:0").unwrap();
        }
        let error = import().unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:deepLearning:Unsupported"));
        assert!(error.message().contains("non-hard HDF5 links"));

        std::fs::write(&model, ROW).unwrap();
        {
            let file = h5_file(&weights, File::create);
            names(&file, "layer_names", &["dense"]);
            dense(
                &file,
                "dense",
                &[1.0_f64, 0., 0., 2., 0., 0.],
                Some(&[1., -0.]),
            );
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

        // h5py versions that infer an unsplit bytes list as VLEN produce an
        // unsupported manifest, even when the named weights are otherwise valid.
        {
            let file = h5_file(&weights, File::create);
            file.new_attr::<VarLenAscii>()
                .shape([1])
                .create("layer_names")
                .unwrap()
                .write_raw(&[VarLenAscii::from_ascii("dense").unwrap()])
                .unwrap();
            dense(
                &file,
                "dense",
                &[1.0_f64, 0., 0., 2., 0., 0.],
                Some(&[1., -0.]),
            );
        }
        let errors = [
            import().unwrap_err(),
            block_on(call_builtin_async(
                "importKerasLayers",
                &[
                    Value::string(model.to_string_lossy().into_owned()),
                    Value::string("ImportWeights"),
                    Value::Bool(true),
                    Value::string("WeightFile"),
                    Value::string(weights.to_string_lossy().into_owned()),
                ],
            ))
            .unwrap_err(),
        ];
        for error in errors {
            assert_eq!(error.identifier(), Some("RunMat:deepLearning:Unsupported"));
            assert!(error.message().contains("variable-length HDF5 names"));
        }
    }

    fn scalar<const N: usize>(group: &Group, name: &str, text: &str) {
        group
            .new_attr::<FixedAscii<N>>()
            .create(name)
            .unwrap()
            .write_scalar(&FixedAscii::<N>::from_ascii(text).unwrap())
            .unwrap();
    }

    fn unicode_scalar<const N: usize>(group: &Group, name: &str, text: &str) {
        group
            .new_attr::<FixedUnicode<N>>()
            .create(name)
            .unwrap()
            .write_scalar(&text.parse::<FixedUnicode<N>>().unwrap())
            .unwrap();
    }

    #[test]
    fn keras_image_flatten_binds_dense_width_and_preserves_hwc_model_predictions() {
        use runmat_builtins::DeepLearningLayerKind as K;

        let _provider = runmat_filesystem::provider_override_lock();
        let directory = tempfile::tempdir().unwrap();
        let model = directory.path().join("image.h5");
        let mut document: serde_json::Value = serde_json::from_str(IMAGE_FLATTEN).unwrap();
        let metadata = document.as_object_mut().unwrap();
        metadata.remove("keras_version");
        metadata.remove("backend");
        {
            let file = h5_file(&model, File::create);
            scalar::<2048>(
                &file,
                "model_config",
                &serde_json::to_string(&document).unwrap(),
            );
            scalar::<16>(&file, "keras_version", "2.3.1");
            scalar::<16>(&file, "backend", "tensorflow");
            let weights = file.create_group("model_weights").unwrap();
            names(&weights, "layer_names", &["flatten", "dense"]);
            weights
                .create_group("flatten")
                .unwrap()
                .new_attr::<f64>()
                .shape([0])
                .create("weight_names")
                .unwrap();
            let mut kernel = [0.0_f32; 24];
            kernel[2] = 1.; // Output 1 reads HWC feature 2 (channel 2).
            kernel[4] = 2.; // Output 1 also reads feature 3 (next column).
            kernel[17] = 1.; // Output 2 reads feature 9 (next row).
            dense_with_shape(&weights, "dense", [12, 2], &kernel, None, names);
        }
        let path = Value::string(model.to_string_lossy().into_owned());
        let images = Value::Tensor(
            Tensor::from_f32(
                vec![
                    1., 2., 3., 4., 5., 6., 10., 20., 30., 40., 50., 60., 101., 102., 103., 104.,
                    105., 106., -110., -120., -130., -140., -150., -160.,
                ],
                vec![2, 3, 2, 2],
            )
            .unwrap(),
        );
        let imported = block_on(call_builtin_async(
            "importKerasLayers",
            &[
                path.clone(),
                Value::string("ImportWeights"),
                Value::Bool(true),
            ],
        ))
        .unwrap();
        let Value::ObjectArray(layers) = imported.value() else {
            panic!("typed Keras Layer row");
        };
        let [Value::Object(_), Value::Object(flatten), Value::Object(dense)] = layers.data() else {
            panic!("typed image input, flatten and Dense sequence");
        };
        assert!(flatten.class_name().is(K::KerasFlattenCStyle.class()));
        assert!(
            matches!(dense.property("Weights"), Some(Value::Tensor(weights))
            if weights.shape() == [2, 12] && weights.as_f32_slice().is_some())
        );
        let dl = block_on(call_builtin_async("dlnetwork", &[imported.value().clone()])).unwrap();
        let response = block_on(call_builtin_async(
            "predict",
            &[dl.value().clone(), images.clone()],
        ))
        .unwrap();
        assert!(matches!(response.value(), Value::Tensor(y)
            if y.shape() == [2, 2] && y.as_f32_slice() == Some(&[16., 4., 96., 104.][..])));

        let network = block_on(call_builtin_async(
            "importKerasNetwork",
            &[
                path,
                Value::string("OutputLayerType"),
                Value::string("classification"),
            ],
        ))
        .unwrap();
        assert!(matches!(network.value(), Value::Object(net)
            if net.class_name().is(runmat_types::standard::SERIES_NETWORK)));
        let classified = block_on(call_builtin_async_with_outputs(
            "classify",
            &[network.value().clone(), images],
            2,
        ))
        .unwrap();
        let Value::OutputList(results) = classified.value() else {
            panic!("legacy classifier outputs")
        };
        let [Value::Object(labels), Value::Tensor(scores)] = results.as_slice() else {
            panic!("categorical labels and exact single-precision scores")
        };
        assert_eq!(
            categorical_observation_labels(labels).unwrap(),
            [Some("1".to_owned()), Some("2".to_owned())]
        );
        assert_eq!(scores.shape(), [2, 2]);
        assert_eq!(scores.as_f32_slice(), Some(&[16., 96., 4., 104.][..]));
    }

    #[test]
    fn keras_fixed_legacy_model_reads_inline_loss_and_weights_through_both_importers() {
        const TRAINING_CONFIG: &str = r#"{"loss":"categorical_crossentropy",
                "optimizer_config":{"class_name":"SGD","config":{}},"metrics":[],
                "loss_weights":null,"sample_weight_mode":null}"#;
        let _provider = runmat_filesystem::provider_override_lock();
        let directory = tempfile::tempdir().unwrap();
        let model = directory.path().join("inline.h5");
        let file_value = Value::string(model.to_string_lossy().into_owned());
        let mut document: serde_json::Value = serde_json::from_str(&bias_free_row()).unwrap();
        let fields = document.as_object_mut().unwrap();
        fields.remove("keras_version");
        fields.remove("backend");
        // Model labels can carry UTF-8 without changing the physical link
        // grammar used to bind the dense parameters.
        fields.get_mut("config").unwrap()["name"] = serde_json::Value::String("modèle".to_owned());
        let config = serde_json::to_string(&document).unwrap();
        {
            let file = h5_file(&model, File::create);
            unicode_scalar::<2048>(&file, "model_config", &config);
            scalar::<16>(&file, "keras_version", "2.2.4");
            scalar::<16>(&file, "backend", "tensorflow");
            unicode_scalar::<512>(&file, "training_config", TRAINING_CONFIG);
            let weights = file.create_group("model_weights").unwrap();
            names(&weights, "layer_names0", &["clip"]);
            unicode_names(&weights, "layer_names1", &["dense"]);
            weights
                .create_group("clip")
                .unwrap()
                .new_attr::<f64>()
                .shape([0])
                .create("weight_names")
                .unwrap();
            dense_with_names(
                &weights,
                "dense",
                &[1.0_f64, -0., 0., 2., 0., 0.],
                None,
                unicode_names,
            );
            // The native importer never opens this group's contents.
            file.create_group("optimizer_weights").unwrap();
        }
        for args in [
            vec![file_value.clone()],
            vec![
                file_value.clone(),
                Value::string("OutputLayerType"),
                Value::string("regression"),
            ],
        ] {
            let model = block_on(call_builtin_async("importKerasNetwork", &args)).unwrap();
            assert!(matches!(model.value(), Value::Object(net)
                if net.class_name().is(runmat_types::standard::SERIES_NETWORK)));
            let x = Value::Tensor(Tensor::from_f32(vec![2., 3., 4.], vec![1, 3]).unwrap());
            let label =
                block_on(call_builtin_async("classify", &[model.value().clone(), x])).unwrap();
            assert!(matches!(label.value(), Value::Object(labels)
                if categorical_observation_labels(labels).unwrap() == [Some("2".to_owned())]));
            let x = Value::Tensor(Tensor::new(vec![2., 3., 4.], vec![1, 3]).unwrap());
            let y = block_on(call_builtin_async("predict", &[model.value().clone(), x])).unwrap();
            assert!(
                matches!(y.value(), Value::Tensor(y) if y.as_f64_slice() == Some(&[2., 6.][..]))
            );
        }
        for (options, weighted) in [
            (vec![file_value.clone()], false),
            (
                vec![
                    file_value,
                    Value::string("ImportWeights"),
                    Value::Bool(true),
                ],
                true,
            ),
        ] {
            let result = block_on(call_builtin_async("importKerasLayers", &options)).unwrap();
            let Value::ObjectArray(layers) = result.value() else {
                panic!("typed Layer row")
            };
            let Value::Object(dense) = &layers.data()[1] else {
                panic!("typed Dense")
            };
            let Some(Value::Tensor(weights)) = dense.property("Weights") else {
                panic!("Weights")
            };
            assert!(matches!(dense.property("Bias"), Some(Value::Tensor(bias)) if bias.is_empty()));
            if weighted {
                assert_eq!(weights.shape(), [2, 3]);
                let words = weights.as_f64_slice().unwrap();
                assert_eq!(words, &[1., -0., 0., 2., 0., 0.]);
                assert_eq!(words[1].to_bits(), (-0.0f64).to_bits());
            } else {
                assert_eq!(weights.len(), 0);
            }
            assert!(matches!(layers.data().last(), Some(Value::Object(output))
                if output.class_name().is(runmat_builtins::CLASSIFICATION_OUTPUT_LAYER_CLASS)));
        }

        // A kernel-only manifest must also have a kernel-only physical group.
        {
            let file = h5_file(&model, File::open_rw);
            file.group("model_weights/dense/dense")
                .unwrap()
                .new_dataset::<f64>()
                .shape([2])
                .create("bias:0")
                .unwrap()
                .write_raw(&[100., 100.])
                .unwrap();
        }
        let error = block_on(call_builtin_async(
            "importKerasNetwork",
            &[Value::string(model.to_string_lossy().into_owned())],
        ))
        .unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:deepLearning:InvalidInput"));
        assert!(error
            .message()
            .contains("archive members do not match their names"));

        for unicode in [false, true] {
            let vlen = directory.path().join(if unicode {
                "vlen-utf8.h5"
            } else {
                "vlen-ascii.h5"
            });
            {
                let file = h5_file(&vlen, File::create);
                if unicode {
                    file.new_attr::<VarLenUnicode>()
                        .create("model_config")
                        .unwrap()
                        .write_scalar(&config.parse::<VarLenUnicode>().unwrap())
                        .unwrap();
                } else {
                    variable_scalar(&file, "model_config", &config.replace("modèle", "model"));
                }
                variable_scalar(&file, "keras_version", "2.2.4");
                variable_scalar(&file, "backend", "tensorflow");
                variable_scalar(&file, "training_config", TRAINING_CONFIG);
                let weights = file.create_group("model_weights").unwrap();
                names(&weights, "layer_names", &["dense"]);
                dense(&weights, "dense", &[1.0_f64, 0., 0., 2., 0., 0.], None);
            }
            let path = Value::string(vlen.to_string_lossy().into_owned());
            for (function, args) in [
                (NETWORK, vec![path.clone()]),
                (FUNCTION, vec![path.clone()]),
                (
                    FUNCTION,
                    vec![path, Value::string("ImportWeights"), Value::Bool(true)],
                ),
            ] {
                let error = block_on(call_builtin_async(function, &args)).unwrap_err();
                assert_eq!(error.identifier(), Some("RunMat:deepLearning:Unsupported"));
                assert!(error
                    .message()
                    .contains("variable-length HDF5 metadata has no bounded read route"));
            }
        }
    }

    #[test]
    fn keras_native_archive_open_rechecks_workspace_after_initial_admission() {
        use crate::context::{
            host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
            RuntimeParallelService, RuntimeServicePorts,
        };
        use std::{cell::Cell, rc::Rc};

        struct SwitchableBudget {
            finite: Rc<Cell<bool>>,
            ledger: ManagedHostEffectLedger,
        }

        impl RuntimeParallelService for SwitchableBudget {
            fn supports(&self, _: ParallelCapability) -> bool {
                false
            }

            fn placement_resources(&self) -> RuntimeParallelResources {
                let snapshot = self.ledger.snapshot();
                RuntimeParallelResources {
                    memory_available_bytes: self.finite.get().then(|| snapshot.free_bytes()),
                    epoch: snapshot.epoch,
                    ..Default::default()
                }
            }

            fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
                Some(self.ledger.clone())
            }
        }

        let finite = Rc::new(Cell::new(false));
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(RuntimeServicePorts::default().with_parallel(Rc::new(
                    SwitchableBudget {
                        finite: finite.clone(),
                        ledger: ManagedHostEffectLedger::new(16 * 1024 * 1024),
                    },
                )));
        let _provider = runmat_filesystem::provider_override_lock();
        let directory = tempfile::tempdir().unwrap();
        let model = directory.path().join("archive.h5");
        drop(h5_file(&model, File::create));
        let path = model.to_str().unwrap();
        for function in [FUNCTION, NETWORK] {
            finite.set(false);
            admit_invocation(Some(&runtime), Some(1), function).unwrap();
            finite.set(true);
            let error = network::open_archive(path, Some(&runtime), function)
                .err()
                .expect("a finite budget must refuse native archive open");
            assert_eq!(error.identifier(), Some("RunMat:deepLearning:Unsupported"));
            assert!(error.message().contains("managed host budget"));
        }
    }
}
