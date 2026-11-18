use super::*;
use crate::builtins::deep_learning::model::{dlnetwork_builtin, predict_deep_learning_object};
use futures::executor::block_on;
use runmat_builtins::DeepLearningLayerKind as K;
use runmat_value::{Tensor, Value};

const IMAGE_CHAIN: &str = r#"
    layer { name: "images" type: "Input" top: "data"
      input_param { shape { dim: [7, 1, 2, 3] } } }
    layer { name: "train-only" type: "Data" top: "unused"
      include { phase: TRAIN } transform_param { mean_file: "unused" } }
    layer { name: "clamp" type: "ReLU" bottom: "data" top: "data" }
    layer { name: "drop" type: "Dropout" bottom: "data" top: "out"
      dropout_param { dropout_ratio: .25 } }
"#;

fn check_layer<'a>(value: &'a Value, kind: K, name: &str) -> &'a runmat_value::ObjectInstance {
    let Value::Object(layer) = value else {
        panic!("canonical layer object");
    };
    assert!(layer.class_name().is(kind.class()));
    assert_eq!(
        scalar_text(layer.property("Name").unwrap(), FUNCTION).unwrap(),
        name
    );
    layer
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn caffe_layer_import_reads_local_file_and_executes_the_typed_row() {
    use crate::builtins::{
        common::test_support::builtin_arguments, deep_learning::model::import_caffe_layers_builtin,
    };

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("image.prototxt");
    std::fs::write(&path, IMAGE_CHAIN).unwrap();
    let file = Value::string(path.to_string_lossy().into_owned());
    let loaded = block_on(import_caffe_layers_builtin(
        None,
        Some(1),
        builtin_arguments(vec![Value::CharArray(runmat_value::CharArray::new_row(
            &path.to_string_lossy(),
        ))]),
    ))
    .unwrap();
    let Value::ObjectArray(row) = loaded.value() else {
        panic!("a typed Layer array");
    };
    assert!(row.class_name().is(runmat_types::standard::LAYER_CLASS));
    assert_eq!(row.shape(), [1, 3]);
    let image = check_layer(&row.data()[0], K::ImageInput, "images");
    assert_eq!(image.property("InputSize"), Some(&size(vec![2., 3., 1.])));
    assert_eq!(
        scalar_text(image.property("Normalization").unwrap(), FUNCTION).unwrap(),
        "none"
    );
    check_layer(&row.data()[1], K::Relu, "clamp");
    let dropout = check_layer(&row.data()[2], K::Dropout, "drop");
    assert_eq!(dropout.property("Probability"), Some(&Value::Num(0.25)));
    predict_image(loaded.value(), vec![0., 2., 0., 4., 0., 6.]);

    // Same graph without the source shape; explicit H/W supplies C=1.
    let deferred = IMAGE_CHAIN.replace("input_param { shape { dim: [7, 1, 2, 3] } }", "");
    std::fs::write(&path, deferred).unwrap();
    let error = block_on(import_caffe_layers_builtin(
        None,
        Some(1),
        builtin_arguments(vec![file.clone()]),
    ))
    .unwrap_err();
    assert!(error.message().contains("specify InputSize"));
    let supplied = size(vec![2., 3.]);
    let loaded = block_on(import_caffe_layers_builtin(
        None,
        Some(1),
        builtin_arguments(vec![file, Value::string("InputSize"), supplied.clone()]),
    ))
    .unwrap();
    let Value::ObjectArray(row) = loaded.value() else {
        panic!("a typed Layer array");
    };
    assert_eq!(
        check_layer(&row.data()[0], K::ImageInput, "images").property("InputSize"),
        Some(&supplied)
    );
    predict_image(loaded.value(), vec![0., 2., 0., 4., 0., 6.]);
}

fn size(extents: Vec<f64>) -> Value {
    let width = extents.len();
    Value::Tensor(Tensor::new(extents, vec![1, width]).unwrap())
}

fn predict_image(layers: &Value, expected: Vec<f32>) {
    let net = block_on(dlnetwork_builtin(vec![layers.clone()])).unwrap();
    let Value::Object(net) = net.value() else {
        panic!("canonical dlnetwork");
    };
    let input =
        Value::Tensor(Tensor::from_f32(vec![-1., 2., -3., 4., -5., 6.], vec![2, 3, 1, 1]).unwrap());
    let output = block_on(predict_deep_learning_object(net.clone(), input, vec![])).unwrap();
    let [Value::Tensor(output)] = output.as_slice() else {
        panic!("single numeric output");
    };
    assert_eq!(output.as_f32_slice(), Some(expected.as_slice()));
}

#[test]
fn caffe_layer_import_admits_only_real_sequential_layer_mappings() {
    const SOFTMAX: &str = r#"layer { name:"probs" type:"Softmax" bottom:"out" top:"probs"
      softmax_param { axis:-3 } }"#;
    let document = format!("{IMAGE_CHAIN}{SOFTMAX}");
    let imported = from_bytes(document.as_bytes(), None, None).unwrap();
    let Value::ObjectArray(row) = imported.value() else {
        panic!("typed Layer array");
    };
    check_layer(&row.data()[3], K::Softmax, "probs");
    predict_image(imported.value(), vec![1.; 6]);

    let branch = SOFTMAX.replace("bottom:\"out\"", "bottom:\"data\"");
    let bad_axis = SOFTMAX.replace("axis:-3", "axis:-1");
    let conv = r#"layer { name:"conv" type:"Convolution" bottom:"out" top:"conv"
      convolution_param { num_output:5 kernel_size:3 } }"#;
    let bias_free = format!(
        "{IMAGE_CHAIN}{}",
        conv.replace("kernel_size:3", "kernel_size:1 bias_term:false")
    );
    let imported = from_bytes(bias_free.as_bytes(), None, None).unwrap();
    let Value::ObjectArray(row) = imported.value() else {
        panic!("typed bias-free Layer array");
    };
    let convolution = check_layer(&row.data()[3], K::Convolution2D, "conv");
    assert_eq!(
        convolution.property(
            runmat_builtins::DeepLearningLayerStructuralProperty::ConvolutionHasBias
                .canonical_name()
        ),
        Some(&Value::Bool(false))
    );
    for property in ["Weights", "Bias"] {
        assert!(
            matches!(convolution.property(property), Some(Value::Tensor(value)) if value.len() == 0)
        );
    }
    for (source, expected) in [
        (
            format!("{IMAGE_CHAIN}{branch}"),
            "not a single image-input chain",
        ),
        (format!("{IMAGE_CHAIN}{bad_axis}"), "Softmax with axis=-1"),
        (
            format!("{IMAGE_CHAIN}{conv}"),
            "Convolution kernel exceeds the padded input",
        ),
        (
            IMAGE_CHAIN.replace("7, 1, 2, 3", "7, 3, 2, 3"),
            "an RGB deployment requires a Convolution or InnerProduct",
        ),
        (
            IMAGE_CHAIN.replace("7, 1, 2, 3", "7, 2, 2, 3"),
            "one grayscale or three RGB input channels",
        ),
    ] {
        let error = from_bytes(source.as_bytes(), None, None).unwrap_err();
        assert_eq!(
            error.identifier.as_deref(),
            Some("RunMat:deepLearning:Unsupported")
        );
        assert!(error.message().contains(expected), "{error}");
    }
    let conflicting = layers::InputSize::supplied(&size(vec![2., 4., 1.]), FUNCTION).unwrap();
    assert!(from_bytes(IMAGE_CHAIN.as_bytes(), Some(conflicting), None)
        .unwrap_err()
        .message()
        .contains("cannot override"));
}

#[test]
fn caffe_layer_import_leaves_inner_product_learnables_empty_until_initialization() {
    let dense = r#"layer { name:"dense" type:"InnerProduct" bottom:"out" top:"scores"
       inner_product_param { num_output: 2 } }"#;
    let softmax = r#"layer { name:"probs" type:"Softmax" bottom:"scores" top:"probs"
       softmax_param { axis: -1 } }"#;
    let document = format!("{IMAGE_CHAIN}{dense}{softmax}");
    let imported = from_bytes(document.as_bytes(), None, None).unwrap();
    let Value::ObjectArray(row) = imported.value() else {
        panic!("typed Layer array");
    };
    let before = check_layer(&row.data()[3], K::FullyConnected, "dense");
    assert_eq!(before.property("OutputSize"), Some(&Value::Num(2.)));
    for name in ["Weights", "Bias"] {
        assert!(matches!(before.property(name), Some(Value::Tensor(t)) if t.is_empty()));
    }

    let net = block_on(dlnetwork_builtin(vec![imported.value().clone()])).unwrap();
    let Value::Object(net) = net.value() else {
        panic!("canonical dlnetwork");
    };
    let layers =
        crate::builtins::deep_learning::model::layer_collection::stored_layers(net, FUNCTION)
            .unwrap();
    let after = check_layer(&layers[3], K::FullyConnected, "dense");
    assert!(matches!(after.property("Weights"), Some(Value::Tensor(t)) if t.shape() == [2, 6]));
    assert!(matches!(before.property("Weights"), Some(Value::Tensor(t)) if t.is_empty()));
    let x = Value::Tensor(Tensor::from_f32(vec![0.; 12], vec![2, 3, 1, 2]).unwrap());
    let output = block_on(predict_deep_learning_object(net.clone(), x, vec![])).unwrap();
    let [Value::Tensor(output)] = output.as_slice() else {
        panic!("numeric prediction");
    };
    assert_eq!(output.shape(), [2, 2]);
    assert_eq!(output.as_f32_slice().unwrap(), &[0.5; 4]);

    for wrong in [
        document.replace("num_output: 2", "num_output: 2 bias_term:false"),
        document.replace("num_output: 2", "num_output: 2 transpose:true"),
        document.replace("axis: -1", "axis: -3"), // Rank is 2 after InnerProduct.
    ] {
        assert_eq!(
            from_bytes(wrong.as_bytes(), None, None)
                .unwrap_err()
                .identifier
                .as_deref(),
            Some("RunMat:deepLearning:Unsupported"),
        );
    }
}

#[test]
fn caffe_layer_import_pooling_preserves_negative_maxima_and_global_windows() {
    for (settings, kind, expected) in [
        (
            "pool:MAX kernel_h:1 kernel_w:3 stride_h:1 stride_w:2 pad_h:0 pad_w:1",
            K::MaxPooling2D,
            vec![-2., -4., -16.],
        ),
        (
            "pool:AVE global_pooling:true",
            K::AveragePooling2D,
            vec![-7.5],
        ),
    ] {
        let document = format!(
            r#"
            input:"x" input_dim:[1,1,1,4]
            layer {{name:"pool" type:"Pooling" bottom:"x" top:"out" pooling_param {{ {settings} }} }}
        "#
        );
        let layers = from_bytes(document.as_bytes(), None, None).unwrap();
        let Value::ObjectArray(row) = layers.value() else {
            panic!("typed layer row")
        };
        let layer = check_layer(&row.data()[1], kind, "pool");
        if kind == K::MaxPooling2D {
            assert_eq!(
                layer.property("HasUnpoolingOutputs"),
                Some(&Value::Bool(false))
            );
        }
        let net = block_on(dlnetwork_builtin(vec![layers.value().clone()])).unwrap();
        let Value::Object(net) = net.value() else {
            panic!("typed network")
        };
        let input = Value::Tensor(Tensor::new(vec![-2., -4., -8., -16.], vec![1, 4]).unwrap());
        let output = block_on(predict_deep_learning_object(net.clone(), input, vec![])).unwrap();
        let [Value::Tensor(output)] = output.as_slice() else {
            panic!("numeric pooled image")
        };
        assert_eq!(output.shape(), [1, expected.len()]);
        assert_eq!(output.as_f64_slice(), Some(expected.as_slice()));
        if kind == K::MaxPooling2D {
            // The Caffe 1.0 maximum starts from -FLT_MAX even for f64 input.
            let low = Value::Tensor(Tensor::new(vec![-1e50; 4], vec![1, 4]).unwrap());
            let output = block_on(predict_deep_learning_object(net.clone(), low, vec![])).unwrap();
            let [Value::Tensor(output)] = output.as_slice() else {
                panic!("numeric pooled image")
            };
            assert_eq!(output.as_f64_slice().unwrap(), [-f64::from(f32::MAX); 3]);
        }
    }
}
