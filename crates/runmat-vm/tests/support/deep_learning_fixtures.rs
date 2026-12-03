//! Model files for the R2026a deep-learning doc examples, authored in Rust.
//!
//! The doc pages use example files that ship only with MATLAB. These files
//! follow the documented structure (layer list, names and sizes) with
//! deterministic weights of our own. The native VM suite and the browser
//! suite write them before running the doc-example scripts.

fn varint(mut value: u64, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push((value as u8 & 0x7f) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn bytes(tag: u64, content: &[u8], out: &mut Vec<u8>) {
    varint((tag << 3) | 2, out);
    varint(content.len() as u64, out);
    out.extend_from_slice(content);
}

/// One Caffe BlobProto with a BlobShape and packed single-precision data.
fn caffe_blob(shape: &[u64], numbers: &[f32]) -> Vec<u8> {
    let mut packed_dims = Vec::new();
    for &extent in shape {
        varint(extent, &mut packed_dims);
    }
    let mut blob_shape = Vec::new();
    bytes(1, &packed_dims, &mut blob_shape);
    let words = numbers
        .iter()
        .flat_map(|number| number.to_le_bytes())
        .collect::<Vec<_>>();
    let mut blob = Vec::new();
    bytes(7, &blob_shape, &mut blob);
    bytes(5, &words, &mut blob);
    blob
}

/// One NetParameter `layer` record (field 100) with its learned blobs.
fn caffe_layer(name: &[u8], kind: &[u8], blobs: &[Vec<u8>]) -> Vec<u8> {
    let mut layer = Vec::new();
    bytes(1, name, &mut layer);
    bytes(2, kind, &mut layer);
    for blob in blobs {
        bytes(7, blob, &mut layer);
    }
    let mut net = Vec::new();
    bytes(100, &layer, &mut net);
    net
}

/// Deterministic weights: a short repeating ramp.
pub fn ramp(count: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|index| ((index % 13) as f32 - 6.0) * scale)
        .collect()
}

/// `digitsnet.prototxt` of the importCaffeLayers/importCaffeNetwork pages:
/// testdata (28×28×1 input), conv1 (20 5×5), relu1, pool1 (2×2 max, stride
/// 2), ip1 (10 outputs), loss (softmax).
pub const DIGITSNET_PROTOTXT: &str = r#"name: "digitsnet"
layer { name: "testdata" type: "Input" top: "data"
  input_param { shape { dim: 1 dim: 1 dim: 28 dim: 28 } } }
layer { name: "conv1" type: "Convolution" bottom: "data" top: "conv1"
  convolution_param { num_output: 20 kernel_size: 5 stride: 1 } }
layer { name: "relu1" type: "ReLU" bottom: "conv1" top: "conv1" }
layer { name: "pool1" type: "Pooling" bottom: "conv1" top: "pool1"
  pooling_param { pool: MAX kernel_size: 2 stride: 2 } }
layer { name: "ip1" type: "InnerProduct" bottom: "pool1" top: "ip1"
  inner_product_param { num_output: 10 } }
layer { name: "loss" type: "Softmax" bottom: "ip1" top: "loss" }
"#;

/// `digits_iter_10000.caffemodel`: the learned conv1 and ip1 blobs.
pub fn digitsnet_caffemodel() -> Vec<u8> {
    let conv = caffe_layer(
        b"conv1",
        b"Convolution",
        &[
            caffe_blob(&[20, 1, 5, 5], &ramp(500, 0.01)),
            caffe_blob(&[20], &ramp(20, 0.001)),
        ],
    );
    let dense = caffe_layer(
        b"ip1",
        b"InnerProduct",
        &[
            caffe_blob(&[10, 2880], &ramp(28_800, 0.001)),
            caffe_blob(&[10], &ramp(10, 0.01)),
        ],
    );
    [conv, dense].concat()
}

/// (file name, contents) of every doc-example model file.
pub fn doc_example_files() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("digitsnet.prototxt", DIGITSNET_PROTOTXT.as_bytes().to_vec()),
        ("digits_iter_10000.caffemodel", digitsnet_caffemodel()),
        ("simplenet.onnx", simplenet_onnx()),
        ("lstmNet.onnx", lstm_net_onnx()),
        ("digitsMIMO.onnx", digits_mimo_onnx()),
        ("digitsDAGnet.h5", digits_dag_net_h5()),
        (
            "digitsDAGnet.json",
            DIGITS_DAG_NET_CONFIG.as_bytes().to_vec(),
        ),
        ("digitsDAGnet.weights.h5", digits_dag_net_weights_h5()),
        ("digitsDAGnetwithPReLU.h5", digits_dag_net_prelu_h5()),
        ("digitsDAGnet.zip", digits_dag_net_saved_model_zip()),
        (
            "digitsDAGnetwithnoise.zip",
            digits_dag_net_with_noise_saved_model_zip(),
        ),
    ]
}

#[path = "saved_model_writer.rs"]
pub mod saved_model;

/// `digitsDAGnet.zip` of the importTensorFlowNetwork page: the digitsDAGnet
/// branches traced by Keras into a TensorFlow 2 SavedModel folder
/// (`digitsDAGnet/saved_model.pb` and `digitsDAGnet/variables/`). Each
/// operator lives in its Keras layer scope (`model_1/conv2d_1/Conv2D`), and
/// the weights are frozen constants of our own.
pub fn digits_dag_net_saved_model_zip() -> Vec<u8> {
    let model = digits_dag_net_saved_model();
    saved_model::stored_zip(&[
        ("digitsDAGnet/", &[]),
        ("digitsDAGnet/saved_model.pb", &model),
        ("digitsDAGnet/variables/", &[]),
    ])
}

/// `digitsDAGnetwithnoise.zip` of importTensorFlowNetwork example 3: the
/// digitsDAGnet branches with a Keras GaussianNoise layer after each branch
/// activation. GaussianNoise acts only while training, so the serving graph
/// is the digitsDAGnet graph; `keras_metadata.pb` names the noise layers.
pub fn digits_dag_net_with_noise_saved_model_zip() -> Vec<u8> {
    let model = digits_dag_net_saved_model();
    let metadata = digits_dag_net_with_noise_keras_metadata();
    saved_model::stored_zip(&[
        ("digitsDAGnetwithnoise/", &[]),
        ("digitsDAGnetwithnoise/saved_model.pb", &model),
        ("digitsDAGnetwithnoise/keras_metadata.pb", &metadata),
        ("digitsDAGnetwithnoise/variables/", &[]),
    ])
}

/// `keras_metadata.pb`: a SavedMetadata message whose `root` SavedObject
/// (node_path 3, identifier 4, metadata 5) holds the functional model
/// configuration as JSON.
pub fn digits_dag_net_with_noise_keras_metadata() -> Vec<u8> {
    let layer = |class: &str, name: &str, inbound: &[&str], extra: &str| {
        let edges = inbound
            .iter()
            .map(|source| format!("[\"{source}\", 0, 0, {{}}]"))
            .collect::<Vec<_>>()
            .join(", ");
        let nodes = if inbound.is_empty() {
            "[]".to_string()
        } else {
            format!("[[{edges}]]")
        };
        format!(
            "{{\"class_name\": \"{class}\", \"config\": {{\"name\": \"{name}\"{extra}}}, \"name\": \"{name}\", \"inbound_nodes\": {nodes}}}"
        )
    };
    let layers = [
        layer("InputLayer", "input_1", &[], ""),
        layer("Conv2D", "conv2d_1", &["input_1"], ""),
        layer("Conv2D", "conv2d_2", &["input_1"], ""),
        layer("Activation", "activation_2", &["conv2d_1"], ""),
        layer("Activation", "activation_3", &["conv2d_2"], ""),
        layer(
            "GaussianNoise",
            "gaussian_noise_1",
            &["activation_2"],
            ", \"stddev\": 0.1",
        ),
        layer(
            "GaussianNoise",
            "gaussian_noise_2",
            &["activation_3"],
            ", \"stddev\": 0.1",
        ),
        layer("MaxPooling2D", "max_pooling2d_1", &["gaussian_noise_1"], ""),
        layer("MaxPooling2D", "max_pooling2d_2", &["gaussian_noise_2"], ""),
        layer("Flatten", "flatten_1", &["max_pooling2d_1"], ""),
        layer("Flatten", "flatten_2", &["max_pooling2d_2"], ""),
        layer(
            "Concatenate",
            "concatenate_1",
            &["flatten_1", "flatten_2"],
            ", \"axis\": -1",
        ),
        layer("Dense", "dense_1", &["concatenate_1"], ""),
        layer("Activation", "activation_1", &["dense_1"], ""),
    ];
    let json = format!(
        "{{\"class_name\": \"Functional\", \"config\": {{\"name\": \"model_1\", \"layers\": [{}]}}}}",
        layers.join(", ")
    );
    let mut record = Vec::new();
    varint(2 << 3, &mut record);
    varint(0, &mut record);
    bytes(3, b"root", &mut record);
    bytes(4, b"_tf_keras_network", &mut record);
    bytes(5, json.as_bytes(), &mut record);
    let mut out = Vec::new();
    bytes(1, &record, &mut out);
    out
}

/// `digitsDAGnet/saved_model.pb` of `digits_dag_net_saved_model_zip`.
pub fn digits_dag_net_saved_model() -> Vec<u8> {
    use saved_model::*;
    let flow = |name: &str, port: &str| format!("model_1/{name}:{port}:0");
    let mut nodes = Vec::new();
    let mut flattened = Vec::new();
    for (conv, activation, pool, flatten, size) in [
        (
            "conv2d_1",
            "activation_2",
            "max_pooling2d_1",
            "flatten_1",
            7i64,
        ),
        (
            "conv2d_2",
            "activation_3",
            "max_pooling2d_2",
            "flatten_2",
            3,
        ),
    ] {
        let kernel = format!("model_1/{conv}/Conv2D/ReadVariableOp");
        let bias = format!("model_1/{conv}/BiasAdd/ReadVariableOp");
        let count = (size * size * 20) as usize;
        nodes.push(constant(&kernel, &[size, size, 1, 20], &ramp(count, 0.01)));
        nodes.push(conv2d(
            &format!("model_1/{conv}/Conv2D"),
            "input_1",
            &format!("{kernel}:output:0"),
            "SAME",
        ));
        nodes.push(constant(&bias, &[20], &ramp(20, 0.001)));
        nodes.push(bias_add(
            &format!("model_1/{conv}/BiasAdd"),
            &flow(&format!("{conv}/Conv2D"), "output"),
            &format!("{bias}:output:0"),
        ));
        nodes.push(op(
            &format!("model_1/{activation}/Relu"),
            "Relu",
            &[&flow(&format!("{conv}/BiasAdd"), "output")],
        ));
        nodes.push(max_pool(
            &format!("model_1/{pool}/MaxPool"),
            &flow(&format!("{activation}/Relu"), "activations"),
            2,
            "SAME",
        ));
        let target = format!("model_1/{flatten}/Const");
        nodes.push(int_constant(&target, &[2], &[-1, 14 * 14 * 20]));
        nodes.push(reshape(
            &format!("model_1/{flatten}/Reshape"),
            &flow(&format!("{pool}/MaxPool"), "output"),
            &format!("{target}:output:0"),
        ));
        flattened.push(flow(&format!("{flatten}/Reshape"), "output"));
    }
    nodes.push(int_constant(
        "model_1/concatenate_1/concat/axis",
        &[],
        &[-1],
    ));
    let operands = flattened.iter().map(String::as_str).collect::<Vec<_>>();
    nodes.push(concat(
        "model_1/concatenate_1/concat",
        &operands,
        "model_1/concatenate_1/concat/axis:output:0",
    ));
    nodes.push(constant(
        "model_1/dense_1/MatMul/ReadVariableOp",
        &[7840, 10],
        &ramp(78_400, 0.001),
    ));
    nodes.push(op(
        "model_1/dense_1/MatMul",
        "MatMul",
        &[
            &flow("concatenate_1/concat", "output"),
            "model_1/dense_1/MatMul/ReadVariableOp:output:0",
        ],
    ));
    nodes.push(constant(
        "model_1/dense_1/BiasAdd/ReadVariableOp",
        &[10],
        &ramp(10, 0.01),
    ));
    nodes.push(bias_add(
        "model_1/dense_1/BiasAdd",
        &flow("dense_1/MatMul", "product"),
        "model_1/dense_1/BiasAdd/ReadVariableOp:output:0",
    ));
    nodes.push(op(
        "model_1/activation_1/Softmax",
        "Softmax",
        &[&flow("dense_1/BiasAdd", "output")],
    ));
    saved_model(
        "input_1",
        &[-1, 28, 28, 1],
        "activation_1",
        10,
        &nodes,
        &flow("activation_1/Softmax", "softmax"),
    )
}

#[path = "hdf5_writer.rs"]
pub mod hdf5;

/// `digitsDAGnet` of the importKerasLayers/importKerasNetwork pages: a Keras
/// 2.2.4 functional model with two branches from a 28×28×1 input
/// (Conv2D 20 7×7 'same' and Conv2D 20 3×3 'same', each followed by ReLU,
/// 2×2 max pooling and Flatten), Concatenate, Dense(10) and a softmax
/// Activation: 13 MATLAB layers with the appended classification output.
pub const DIGITS_DAG_NET_CONFIG: &str = concat!(
    r#"{"class_name": "Model", "config": {"name": "model_1", "layers": ["#,
    r#"{"name": "input_1", "class_name": "InputLayer", "config": {"batch_input_shape": [null, 28, 28, 1], "dtype": "float32", "sparse": false, "name": "input_1"}, "inbound_nodes": []}, "#,
    r#"{"name": "conv2d_1", "class_name": "Conv2D", "config": {"name": "conv2d_1", "trainable": true, "filters": 20, "kernel_size": [7, 7], "strides": [1, 1], "padding": "same", "data_format": "channels_last", "dilation_rate": [1, 1], "activation": "linear", "use_bias": true, "kernel_initializer": {"class_name": "VarianceScaling", "config": {"scale": 1.0, "mode": "fan_avg", "distribution": "uniform", "seed": null}}, "bias_initializer": {"class_name": "Zeros", "config": {}}, "kernel_regularizer": null, "bias_regularizer": null, "activity_regularizer": null, "kernel_constraint": null, "bias_constraint": null}, "inbound_nodes": [[["input_1", 0, 0, {}]]]}, "#,
    r#"{"name": "conv2d_2", "class_name": "Conv2D", "config": {"name": "conv2d_2", "trainable": true, "filters": 20, "kernel_size": [3, 3], "strides": [1, 1], "padding": "same", "data_format": "channels_last", "dilation_rate": [1, 1], "activation": "linear", "use_bias": true, "kernel_initializer": {"class_name": "VarianceScaling", "config": {"scale": 1.0, "mode": "fan_avg", "distribution": "uniform", "seed": null}}, "bias_initializer": {"class_name": "Zeros", "config": {}}, "kernel_regularizer": null, "bias_regularizer": null, "activity_regularizer": null, "kernel_constraint": null, "bias_constraint": null}, "inbound_nodes": [[["input_1", 0, 0, {}]]]}, "#,
    r#"{"name": "activation_2", "class_name": "Activation", "config": {"name": "activation_2", "trainable": true, "activation": "relu"}, "inbound_nodes": [[["conv2d_1", 0, 0, {}]]]}, "#,
    r#"{"name": "activation_3", "class_name": "Activation", "config": {"name": "activation_3", "trainable": true, "activation": "relu"}, "inbound_nodes": [[["conv2d_2", 0, 0, {}]]]}, "#,
    r#"{"name": "max_pooling2d_1", "class_name": "MaxPooling2D", "config": {"name": "max_pooling2d_1", "trainable": true, "pool_size": [2, 2], "padding": "same", "strides": [2, 2], "data_format": "channels_last"}, "inbound_nodes": [[["activation_2", 0, 0, {}]]]}, "#,
    r#"{"name": "max_pooling2d_2", "class_name": "MaxPooling2D", "config": {"name": "max_pooling2d_2", "trainable": true, "pool_size": [2, 2], "padding": "same", "strides": [2, 2], "data_format": "channels_last"}, "inbound_nodes": [[["activation_3", 0, 0, {}]]]}, "#,
    r#"{"name": "flatten_1", "class_name": "Flatten", "config": {"name": "flatten_1", "trainable": true, "data_format": "channels_last"}, "inbound_nodes": [[["max_pooling2d_1", 0, 0, {}]]]}, "#,
    r#"{"name": "flatten_2", "class_name": "Flatten", "config": {"name": "flatten_2", "trainable": true, "data_format": "channels_last"}, "inbound_nodes": [[["max_pooling2d_2", 0, 0, {}]]]}, "#,
    r#"{"name": "concatenate_1", "class_name": "Concatenate", "config": {"name": "concatenate_1", "trainable": true, "axis": -1}, "inbound_nodes": [[["flatten_1", 0, 0, {}], ["flatten_2", 0, 0, {}]]]}, "#,
    r#"{"name": "dense_1", "class_name": "Dense", "config": {"name": "dense_1", "trainable": true, "units": 10, "activation": "linear", "use_bias": true, "kernel_initializer": {"class_name": "VarianceScaling", "config": {"scale": 1.0, "mode": "fan_avg", "distribution": "uniform", "seed": null}}, "bias_initializer": {"class_name": "Zeros", "config": {}}, "kernel_regularizer": null, "bias_regularizer": null, "activity_regularizer": null, "kernel_constraint": null, "bias_constraint": null}, "inbound_nodes": [[["concatenate_1", 0, 0, {}]]]}, "#,
    r#"{"name": "activation_1", "class_name": "Activation", "config": {"name": "activation_1", "trainable": true, "activation": "softmax"}, "inbound_nodes": [[["dense_1", 0, 0, {}]]]}"#,
    r#"], "input_layers": [["input_1", 0, 0]], "output_layers": [["activation_1", 0, 0]]}, "keras_version": "2.2.4", "backend": "tensorflow"}"#,
);

const DIGITS_DAG_NET_TRAINING: &str = r#"{"optimizer_config": {"class_name": "SGD", "config": {"lr": 0.01, "momentum": 0.0, "decay": 0.0, "nesterov": false}}, "loss": "categorical_crossentropy", "metrics": ["accuracy"], "sample_weight_mode": null, "loss_weights": null}"#;

const DIGITS_DAG_NET_LAYERS: &[&str] = &[
    "input_1",
    "conv2d_1",
    "conv2d_2",
    "activation_2",
    "activation_3",
    "max_pooling2d_1",
    "max_pooling2d_2",
    "flatten_1",
    "flatten_2",
    "concatenate_1",
    "dense_1",
    "activation_1",
];

/// One weight slot: (name, Keras extents, ramp scale).
type KerasSlot<'a> = (&'a str, &'a [u64], f32);

/// The Keras weight groups: layer_names, then one group per layer with a
/// `weight_names` list and a same-named child holding its slots
/// (`kernel:0`/`bias:0`, `alpha:0`).
fn keras_weight_groups(layers: &[&str], learnable: &[(&str, &[KerasSlot<'_>])]) -> hdf5::Group {
    use hdf5::{Attr, Group, Node};
    let names = |items: &[String]| Attr::Names(items.to_vec());
    let layer_names: Vec<String> = layers.iter().map(|s| s.to_string()).collect();
    let mut group = Group::default()
        .attr("layer_names", names(&layer_names))
        .attr("backend", Attr::Text("tensorflow".into()))
        .attr("keras_version", Attr::Text("2.2.4".into()));
    for layer in layers {
        let mut entry = Group::default();
        if let Some((_, slots)) = learnable.iter().find(|(name, _)| name == layer) {
            let weight_names: Vec<String> = slots
                .iter()
                .map(|(slot, ..)| format!("{layer}/{slot}"))
                .collect();
            let mut child = Group::default();
            for (slot, shape, scale) in slots.iter() {
                let count = shape.iter().product::<u64>() as usize;
                child = child.child(
                    slot,
                    Node::Dataset {
                        shape: shape.to_vec(),
                        data: ramp(count, *scale),
                    },
                );
            }
            entry = entry
                .attr("weight_names", names(&weight_names))
                .child(layer, Node::Group(child));
        } else {
            entry = entry.attr("weight_names", names(&[]));
        }
        group = group.child(layer, Node::Group(entry));
    }
    group
}

fn digits_dag_net_weights() -> hdf5::Group {
    keras_weight_groups(
        DIGITS_DAG_NET_LAYERS,
        &[
            (
                "conv2d_1",
                &[("kernel:0", &[7, 7, 1, 20], 0.01), ("bias:0", &[20], 0.001)],
            ),
            (
                "conv2d_2",
                &[("kernel:0", &[3, 3, 1, 20], 0.01), ("bias:0", &[20], 0.001)],
            ),
            (
                "dense_1",
                &[("kernel:0", &[7840, 10], 0.01), ("bias:0", &[10], 0.001)],
            ),
        ],
    )
}

/// `digitsDAGnetwithPReLU.h5` of the importKerasLayers PReLU example: the
/// digitsDAGnet branches with Keras PReLU layers (alpha shared across the
/// spatial axes, one value per channel) in place of the ReLU activations.
pub fn digits_dag_net_prelu_h5() -> Vec<u8> {
    use hdf5::{Attr, Group, Node};
    let prelu = |name: &str, inbound: &str| {
        format!(
            r#"{{"name": "{name}", "class_name": "PReLU", "config": {{"name": "{name}", "trainable": true, "alpha_initializer": {{"class_name": "Zeros", "config": {{}}}}, "alpha_regularizer": null, "alpha_constraint": null, "shared_axes": [1, 2]}}, "inbound_nodes": [[["{inbound}", 0, 0, {{}}]]]}}"#
        )
    };
    let config = DIGITS_DAG_NET_CONFIG
        .trim_end_matches(r#", "keras_version": "2.2.4", "backend": "tensorflow"}"#)
        .to_owned()
        + "}";
    let relu = |name: &str, inbound: &str| {
        format!(
            r#"{{"name": "{name}", "class_name": "Activation", "config": {{"name": "{name}", "trainable": true, "activation": "relu"}}, "inbound_nodes": [[["{inbound}", 0, 0, {{}}]]]}}"#
        )
    };
    let config = config
        .replace(
            &relu("activation_2", "conv2d_1"),
            &prelu("p_re_lu_1", "conv2d_1"),
        )
        .replace(
            &relu("activation_3", "conv2d_2"),
            &prelu("p_re_lu_2", "conv2d_2"),
        )
        .replace(
            r#"[["activation_2", 0, 0, {}]]"#,
            r#"[["p_re_lu_1", 0, 0, {}]]"#,
        )
        .replace(
            r#"[["activation_3", 0, 0, {}]]"#,
            r#"[["p_re_lu_2", 0, 0, {}]]"#,
        );
    assert!(config.contains("p_re_lu_2") && !config.contains("activation_2"));
    let layers: Vec<&str> = DIGITS_DAG_NET_LAYERS
        .iter()
        .map(|name| match *name {
            "activation_2" => "p_re_lu_1",
            "activation_3" => "p_re_lu_2",
            other => other,
        })
        .collect();
    let weights = keras_weight_groups(
        &layers,
        &[
            (
                "conv2d_1",
                &[("kernel:0", &[7, 7, 1, 20], 0.01), ("bias:0", &[20], 0.001)],
            ),
            (
                "conv2d_2",
                &[("kernel:0", &[3, 3, 1, 20], 0.01), ("bias:0", &[20], 0.001)],
            ),
            ("p_re_lu_1", &[("alpha:0", &[1, 1, 20], 0.001)]),
            ("p_re_lu_2", &[("alpha:0", &[1, 1, 20], 0.002)]),
            (
                "dense_1",
                &[("kernel:0", &[7840, 10], 0.01), ("bias:0", &[10], 0.001)],
            ),
        ],
    );
    hdf5::write(
        &Group::default()
            .attr("keras_version", Attr::Text("2.2.4".into()))
            .attr("backend", Attr::Text("tensorflow".into()))
            .attr("model_config", Attr::Text(config))
            .attr(
                "training_config",
                Attr::Text(DIGITS_DAG_NET_TRAINING.into()),
            )
            .child("model_weights", Node::Group(weights)),
    )
}

/// `digitsDAGnet.h5`: architecture, training configuration and weights.
pub fn digits_dag_net_h5() -> Vec<u8> {
    use hdf5::{Attr, Group, Node};
    let config = DIGITS_DAG_NET_CONFIG
        .trim_end_matches(r#", "keras_version": "2.2.4", "backend": "tensorflow"}"#)
        .to_owned()
        + "}";
    hdf5::write(
        &Group::default()
            .attr("keras_version", Attr::Text("2.2.4".into()))
            .attr("backend", Attr::Text("tensorflow".into()))
            .attr("model_config", Attr::Text(config))
            .attr(
                "training_config",
                Attr::Text(DIGITS_DAG_NET_TRAINING.into()),
            )
            .child("model_weights", Node::Group(digits_dag_net_weights())),
    )
}

/// `digitsDAGnet.weights.h5`: the separate weight file of the JSON example.
pub fn digits_dag_net_weights_h5() -> Vec<u8> {
    hdf5::write(&digits_dag_net_weights())
}

fn number(tag: u64, value: u64, out: &mut Vec<u8>) {
    varint(tag << 3, out);
    varint(value, out);
}

fn onnx_ints(key: &str, values: &[u64]) -> Vec<u8> {
    let mut packed = Vec::new();
    for &value in values {
        varint(value, &mut packed);
    }
    let mut attr = Vec::new();
    bytes(1, key.as_bytes(), &mut attr);
    number(20, 7, &mut attr);
    bytes(8, &packed, &mut attr);
    attr
}

fn onnx_int(key: &str, value: u64) -> Vec<u8> {
    let mut attr = Vec::new();
    bytes(1, key.as_bytes(), &mut attr);
    number(20, 2, &mut attr);
    number(3, value, &mut attr);
    attr
}

fn onnx_node(op: &str, name: &str, inputs: &[&str], output: &str, attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for input in inputs {
        bytes(1, input.as_bytes(), &mut out);
    }
    bytes(2, output.as_bytes(), &mut out);
    bytes(3, name.as_bytes(), &mut out);
    bytes(4, op.as_bytes(), &mut out);
    for attr in attrs {
        bytes(5, attr, &mut out);
    }
    out
}

/// A FLOAT TensorProto initializer with raw little-endian data.
fn onnx_tensor(name: &str, dims: &[u64], values: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for &dim in dims {
        number(1, dim, &mut out);
    }
    number(2, 1, &mut out);
    bytes(8, name.as_bytes(), &mut out);
    let raw = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    bytes(9, &raw, &mut out);
    out
}

/// A FLOAT ValueInfoProto with a symbolic batch dimension.
fn onnx_info(name: &str, extents: &[u64]) -> Vec<u8> {
    let mut shape = Vec::new();
    let mut batch = Vec::new();
    bytes(2, b"batch", &mut batch);
    bytes(1, &batch, &mut shape);
    for &extent in extents {
        let mut dim = Vec::new();
        number(1, extent, &mut dim);
        bytes(1, &dim, &mut shape);
    }
    let mut tensor = Vec::new();
    number(1, 1, &mut tensor);
    bytes(2, &shape, &mut tensor);
    let mut kind = Vec::new();
    bytes(1, &tensor, &mut kind);
    let mut out = Vec::new();
    bytes(1, name.as_bytes(), &mut out);
    bytes(2, &kind, &mut out);
    out
}

/// `simplenet.onnx` of the importONNXNetwork/importONNXLayers pages: a
/// 9-layer image classifier, input 'imageinput' (28×28×1), graph output
/// 'softmax1002'. Layers after import: imageinput, conv, batchnorm, relu,
/// maxpool, flatten, fc, softmax and ClassificationLayer_softmax1002.
pub fn simplenet_onnx() -> Vec<u8> {
    let mut graph = Vec::new();
    bytes(2, b"simplenet", &mut graph);
    let nodes = [
        onnx_node(
            "Conv",
            "conv",
            &["imageinput", "conv_W", "conv_B"],
            "conv_out",
            &[
                onnx_ints("kernel_shape", &[3, 3]),
                onnx_ints("pads", &[1, 1, 1, 1]),
            ],
        ),
        onnx_node(
            "BatchNormalization",
            "batchnorm",
            &["conv_out", "bn_scale", "bn_B", "bn_mean", "bn_var"],
            "bn_out",
            &[],
        ),
        onnx_node("Relu", "relu", &["bn_out"], "relu_out", &[]),
        onnx_node(
            "MaxPool",
            "maxpool",
            &["relu_out"],
            "pool_out",
            &[
                onnx_ints("kernel_shape", &[2, 2]),
                onnx_ints("strides", &[2, 2]),
            ],
        ),
        onnx_node("Flatten", "flatten", &["pool_out"], "flat", &[]),
        onnx_node(
            "Gemm",
            "fc",
            &["flat", "fc_W", "fc_B"],
            "fc_out",
            &[onnx_int("transB", 1)],
        ),
        onnx_node("Softmax", "softmax", &["fc_out"], "softmax1002", &[]),
    ];
    for node in &nodes {
        bytes(1, node, &mut graph);
    }
    let features = 8 * 14 * 14;
    for initializer in [
        onnx_tensor("conv_W", &[8, 1, 3, 3], &ramp(72, 0.05)),
        onnx_tensor("conv_B", &[8], &ramp(8, 0.01)),
        onnx_tensor(
            "bn_scale",
            &[8],
            &[1.0, 0.5, 2.0, 1.5, 1.0, 0.75, 1.25, 1.0],
        ),
        onnx_tensor("bn_B", &[8], &ramp(8, 0.02)),
        onnx_tensor("bn_mean", &[8], &ramp(8, 0.03)),
        onnx_tensor("bn_var", &[8], &[1.0, 2.0, 0.5, 1.5, 1.0, 3.0, 0.25, 1.0]),
        onnx_tensor("fc_W", &[10, features as u64], &ramp(10 * features, 0.001)),
        onnx_tensor("fc_B", &[10], &ramp(10, 0.01)),
    ] {
        bytes(5, &initializer, &mut graph);
    }
    bytes(11, &onnx_info("imageinput", &[1, 28, 28]), &mut graph);
    bytes(12, &onnx_info("softmax1002", &[10]), &mut graph);
    let mut model = Vec::new();
    number(1, 8, &mut model); // IR version 8.
    bytes(7, &graph, &mut model);
    let mut opset = Vec::new();
    number(2, 13, &mut opset);
    bytes(8, &opset, &mut model);
    model
}

/// `digitsMIMO.onnx` of the importONNXNetwork page ("Import ONNX Network
/// with Multiple Outputs"): input 'input' (28×28×1); conv_1 (16 5×5),
/// BN_1, relu_1; conv_2 (32 3×3 stride 2), BN_2, relu_2, conv_3 (32 3×3),
/// BN_3; skip branch skipConv (32 1×1 stride 2), skipBN; Add 'addition',
/// relu_4, Flatten; then two heads: Gemm 'fc_1' (1 angle) to the graph
/// output 'fc_1_Flatten', and Gemm 'fc_2' (10 classes) with Softmax to the
/// graph output 'sm_1'. Graph outputs are listed sm_1 first. Importing
/// gives 19 layers and 19 connections, ending in ClassificationLayer_sm_1
/// and RegressionLayer_fc_1_Flatten. Weights are our own ramps.
pub fn digits_mimo_onnx() -> Vec<u8> {
    let mut graph = Vec::new();
    bytes(2, b"digitsMIMO", &mut graph);
    let conv = |name: &str, input: &str, output: &str, kernel: u64, stride: u64| {
        let pad = kernel / 2;
        onnx_node(
            "Conv",
            name,
            &[input, &format!("{name}_W"), &format!("{name}_B")],
            output,
            &[
                onnx_ints("kernel_shape", &[kernel, kernel]),
                onnx_ints("pads", &[pad, pad, pad, pad]),
                onnx_ints("strides", &[stride, stride]),
            ],
        )
    };
    let bn = |name: &str, input: &str, output: &str| {
        onnx_node(
            "BatchNormalization",
            name,
            &[
                input,
                &format!("{name}_scale"),
                &format!("{name}_B"),
                &format!("{name}_mean"),
                &format!("{name}_var"),
            ],
            output,
            &[],
        )
    };
    let nodes = [
        conv("conv_1", "input", "c1", 5, 1),
        bn("BN_1", "c1", "b1"),
        onnx_node("Relu", "relu_1", &["b1"], "r1", &[]),
        conv("conv_2", "r1", "c2", 3, 2),
        bn("BN_2", "c2", "b2"),
        onnx_node("Relu", "relu_2", &["b2"], "r2", &[]),
        conv("conv_3", "r2", "c3", 3, 1),
        bn("BN_3", "c3", "b3"),
        conv("skipConv", "r1", "cs", 1, 2),
        bn("skipBN", "cs", "bs"),
        onnx_node("Add", "addition", &["b3", "bs"], "sum", &[]),
        onnx_node("Relu", "relu_4", &["sum"], "r4", &[]),
        onnx_node("Flatten", "flatten", &["r4"], "flat", &[]),
        onnx_node(
            "Gemm",
            "fc_1",
            &["flat", "fc_1_W", "fc_1_B"],
            "fc_1_Flatten",
            &[onnx_int("transB", 1)],
        ),
        onnx_node(
            "Gemm",
            "fc_2",
            &["flat", "fc_2_W", "fc_2_B"],
            "fc_2_out",
            &[onnx_int("transB", 1)],
        ),
        onnx_node("Softmax", "sm", &["fc_2_out"], "sm_1", &[]),
    ];
    for node in &nodes {
        bytes(1, node, &mut graph);
    }
    let features = 32 * 14 * 14;
    let mut initializers = vec![
        onnx_tensor("conv_1_W", &[16, 1, 5, 5], &ramp(400, 0.02)),
        onnx_tensor("conv_1_B", &[16], &ramp(16, 0.01)),
        onnx_tensor("conv_2_W", &[32, 16, 3, 3], &ramp(4608, 0.005)),
        onnx_tensor("conv_2_B", &[32], &ramp(32, 0.01)),
        onnx_tensor("conv_3_W", &[32, 32, 3, 3], &ramp(9216, 0.003)),
        onnx_tensor("conv_3_B", &[32], &ramp(32, 0.01)),
        onnx_tensor("skipConv_W", &[32, 16, 1, 1], &ramp(512, 0.02)),
        onnx_tensor("skipConv_B", &[32], &ramp(32, 0.01)),
        onnx_tensor("fc_1_W", &[1, features as u64], &ramp(features, 0.0005)),
        onnx_tensor("fc_1_B", &[1], &[0.5]),
        onnx_tensor(
            "fc_2_W",
            &[10, features as u64],
            &ramp(10 * features, 0.0005),
        ),
        onnx_tensor("fc_2_B", &[10], &ramp(10, 0.01)),
    ];
    for (name, channels) in [("BN_1", 16), ("BN_2", 32), ("BN_3", 32), ("skipBN", 32)] {
        initializers.push(onnx_tensor(
            &format!("{name}_scale"),
            &[channels],
            &vec![1.0; channels as usize],
        ));
        initializers.push(onnx_tensor(
            &format!("{name}_B"),
            &[channels],
            &ramp(channels as usize, 0.02),
        ));
        initializers.push(onnx_tensor(
            &format!("{name}_mean"),
            &[channels],
            &ramp(channels as usize, 0.01),
        ));
        initializers.push(onnx_tensor(
            &format!("{name}_var"),
            &[channels],
            &vec![1.0; channels as usize],
        ));
    }
    for initializer in &initializers {
        bytes(5, initializer, &mut graph);
    }
    bytes(11, &onnx_info("input", &[1, 28, 28]), &mut graph);
    bytes(12, &onnx_info("sm_1", &[10]), &mut graph);
    bytes(12, &onnx_info("fc_1_Flatten", &[1]), &mut graph);
    let mut model = Vec::new();
    number(1, 8, &mut model); // IR version 8.
    bytes(7, &graph, &mut model);
    let mut opset = Vec::new();
    number(2, 13, &mut opset);
    bytes(8, &opset, &mut model);
    model
}

/// A FLOAT ValueInfoProto whose `None` extents are symbolic dimensions.
fn onnx_info_dims(name: &str, extents: &[Option<u64>]) -> Vec<u8> {
    let mut shape = Vec::new();
    for (index, extent) in extents.iter().enumerate() {
        let mut dim = Vec::new();
        match extent {
            Some(extent) => number(1, *extent, &mut dim),
            None => bytes(2, format!("d{index}").as_bytes(), &mut dim),
        }
        bytes(1, &dim, &mut shape);
    }
    let mut tensor = Vec::new();
    number(1, 1, &mut tensor);
    bytes(2, &shape, &mut tensor);
    let mut kind = Vec::new();
    bytes(1, &tensor, &mut kind);
    let mut out = Vec::new();
    bytes(1, name.as_bytes(), &mut out);
    bytes(2, &kind, &mut out);
    out
}

/// `lstmNet.onnx` of the importONNXLayers page ("Import ONNX Model as Layer
/// Graph with Placeholder Layers"): sequence input 'sequenceinput' of 12
/// channels (`[T N 12]`), LSTM 'lstm1000' with 100 hidden units whose last
/// hidden state feeds MatMul 'fc_MatMul' and Add 'fc_Add' to 9 channels,
/// then Flatten and Softmax to the graph output 'softmax1001'. Weights are
/// our own ramps.
pub fn lstm_net_onnx() -> Vec<u8> {
    let hidden = 100;
    let channels = 12;
    let mut graph = Vec::new();
    bytes(2, b"lstmNet", &mut graph);
    let mut lstm = Vec::new();
    for input in ["sequenceinput", "lstm_W", "lstm_R", "lstm_B"] {
        bytes(1, input.as_bytes(), &mut lstm);
    }
    bytes(2, b"", &mut lstm);
    bytes(2, b"lstm_h", &mut lstm);
    bytes(3, b"lstm1000", &mut lstm);
    bytes(4, b"LSTM", &mut lstm);
    bytes(5, &onnx_int("hidden_size", hidden), &mut lstm);
    let nodes = [
        lstm,
        onnx_node("MatMul", "fc_MatMul", &["lstm_h", "fc_W"], "fc_mm", &[]),
        onnx_node("Add", "fc_Add", &["fc_mm", "fc_B"], "fc_out", &[]),
        onnx_node("Flatten", "Flatten", &["fc_out"], "flat", &[]),
        onnx_node("Softmax", "softmax1001", &["flat"], "softmax1001", &[]),
    ];
    for node in &nodes {
        bytes(1, node, &mut graph);
    }
    for initializer in [
        onnx_tensor(
            "lstm_W",
            &[1, 4 * hidden, channels],
            &ramp((4 * hidden * channels) as usize, 0.01),
        ),
        onnx_tensor(
            "lstm_R",
            &[1, 4 * hidden, hidden],
            &ramp((4 * hidden * hidden) as usize, 0.001),
        ),
        onnx_tensor(
            "lstm_B",
            &[1, 8 * hidden],
            &ramp((8 * hidden) as usize, 0.01),
        ),
        onnx_tensor("fc_W", &[hidden, 9], &ramp(hidden as usize * 9, 0.01)),
        onnx_tensor("fc_B", &[9], &ramp(9, 0.1)),
    ] {
        bytes(5, &initializer, &mut graph);
    }
    bytes(
        11,
        &onnx_info_dims("sequenceinput", &[None, None, Some(channels)]),
        &mut graph,
    );
    bytes(12, &onnx_info("softmax1001", &[9]), &mut graph);
    let mut model = Vec::new();
    number(1, 8, &mut model); // IR version 8.
    bytes(7, &graph, &mut model);
    let mut opset = Vec::new();
    number(2, 13, &mut opset);
    bytes(8, &opset, &mut model);
    model
}

/// Published byte lengths that `squeezenet` checks before it reads the
/// installed files (`runmat models install squeezenet`).
const SQUEEZENET_PROTOTXT_BYTES: usize = 9_678;
const SQUEEZENET_CAFFEMODEL_BYTES: usize = 4_950_080;
const SQUEEZENET_SYNSET_BYTES: usize = 31_675;

/// The SqueezeNet v1.1 topology (paper: Iandola et al., 2016; v1.1 moves the
/// pools after conv1, fire3 and fire5 and uses a 3x3 conv1) with the Caffe
/// layer names, narrowed to two conv1 filters, one squeeze filter and one
/// filter per expand path. conv10 keeps the 1000 ImageNet classes.
fn squeezenet_fixture_prototxt() -> String {
    let mut text = String::from(
        "name: \"squeezenet_fixture\"\n\
         layer { name: \"data\" type: \"Input\" top: \"data\"\n  input_param { shape { dim: 10 dim: 3 dim: 227 dim: 227 } } }\n\
         layer { name: \"conv1\" type: \"Convolution\" bottom: \"data\" top: \"conv1\"\n  convolution_param { num_output: 2 kernel_size: 3 stride: 2 } }\n\
         layer { name: \"relu_conv1\" type: \"ReLU\" bottom: \"conv1\" top: \"conv1\" }\n\
         layer { name: \"pool1\" type: \"Pooling\" bottom: \"conv1\" top: \"pool1\"\n  pooling_param { pool: MAX kernel_size: 3 stride: 2 } }\n",
    );
    let mut bottom = "pool1".to_string();
    for fire in 2..=9 {
        let f = format!("fire{fire}");
        text.push_str(&format!(
            "layer {{ name: \"{f}/squeeze1x1\" type: \"Convolution\" bottom: \"{bottom}\" top: \"{f}/squeeze1x1\"\n  convolution_param {{ num_output: 1 kernel_size: 1 }} }}\n\
             layer {{ name: \"{f}/relu_squeeze1x1\" type: \"ReLU\" bottom: \"{f}/squeeze1x1\" top: \"{f}/squeeze1x1\" }}\n\
             layer {{ name: \"{f}/expand1x1\" type: \"Convolution\" bottom: \"{f}/squeeze1x1\" top: \"{f}/expand1x1\"\n  convolution_param {{ num_output: 1 kernel_size: 1 }} }}\n\
             layer {{ name: \"{f}/relu_expand1x1\" type: \"ReLU\" bottom: \"{f}/expand1x1\" top: \"{f}/expand1x1\" }}\n\
             layer {{ name: \"{f}/expand3x3\" type: \"Convolution\" bottom: \"{f}/squeeze1x1\" top: \"{f}/expand3x3\"\n  convolution_param {{ num_output: 1 pad: 1 kernel_size: 3 }} }}\n\
             layer {{ name: \"{f}/relu_expand3x3\" type: \"ReLU\" bottom: \"{f}/expand3x3\" top: \"{f}/expand3x3\" }}\n\
             layer {{ name: \"{f}/concat\" type: \"Concat\" bottom: \"{f}/expand1x1\" bottom: \"{f}/expand3x3\" top: \"{f}/concat\" }}\n"
        ));
        bottom = format!("{f}/concat");
        if fire == 3 || fire == 5 {
            let pool = format!("pool{fire}");
            text.push_str(&format!(
                "layer {{ name: \"{pool}\" type: \"Pooling\" bottom: \"{bottom}\" top: \"{pool}\"\n  pooling_param {{ pool: MAX kernel_size: 3 stride: 2 }} }}\n"
            ));
            bottom = pool;
        }
    }
    text.push_str(
        "layer { name: \"drop9\" type: \"Dropout\" bottom: \"fire9/concat\" top: \"fire9/concat\"\n  dropout_param { dropout_ratio: 0.5 } }\n\
         layer { name: \"conv10\" type: \"Convolution\" bottom: \"fire9/concat\" top: \"conv10\"\n  convolution_param { num_output: 1000 kernel_size: 1 } }\n\
         layer { name: \"relu_conv10\" type: \"ReLU\" bottom: \"conv10\" top: \"conv10\" }\n\
         layer { name: \"pool10\" type: \"Pooling\" bottom: \"conv10\" top: \"pool10\"\n  pooling_param { pool: AVE global_pooling: true } }\n\
         layer { name: \"prob\" type: \"Softmax\" bottom: \"pool10\" top: \"prob\" }\n# ",
    );
    assert!(text.len() < SQUEEZENET_PROTOTXT_BYTES);
    text.push_str(&"x".repeat(SQUEEZENET_PROTOTXT_BYTES - text.len() - 1));
    text.push('\n');
    text
}

/// Weights for the fixture: every path passes positive activations, and
/// conv10's bias makes class 945 ("bell pepper") the top class.
fn squeezenet_fixture_caffemodel() -> Vec<u8> {
    let conv = |name: &str, shape: [u64; 4], weights: Vec<f32>, bias: Vec<f32>| {
        caffe_layer(
            name.as_bytes(),
            b"Convolution",
            &[caffe_blob(&shape, &weights), caffe_blob(&shape[..1], &bias)],
        )
    };
    let mut layers = vec![conv("conv1", [2, 3, 3, 3], vec![0.01; 54], vec![0.1, 0.2])];
    let mut channels = 2;
    for fire in 2..=9 {
        let f = format!("fire{fire}");
        layers.push(conv(
            &format!("{f}/squeeze1x1"),
            [1, channels, 1, 1],
            vec![0.5; channels as usize],
            vec![0.1],
        ));
        layers.push(conv(
            &format!("{f}/expand1x1"),
            [1, 1, 1, 1],
            vec![1.0],
            vec![0.0],
        ));
        layers.push(conv(
            &format!("{f}/expand3x3"),
            [1, 1, 3, 3],
            vec![0.1; 9],
            vec![0.0],
        ));
        channels = 2;
    }
    let mut bias = vec![0.0f32; 1000];
    bias[945] = 4.0;
    layers.push(conv("conv10", [1000, 2, 1, 1], ramp(2000, 0.001), bias));
    let body = layers.concat();
    let mut name_length = SQUEEZENET_CAFFEMODEL_BYTES - body.len() - 5;
    let mut header = Vec::new();
    loop {
        header.clear();
        bytes(1, &vec![b'x'; name_length], &mut header);
        if header.len() + body.len() == SQUEEZENET_CAFFEMODEL_BYTES {
            break;
        }
        name_length = SQUEEZENET_CAFFEMODEL_BYTES - body.len() - (header.len() - name_length);
    }
    [header, body].concat()
}

/// 1000 synsets in ImageNet score order; line 946 is `n07720875 bell pepper`.
fn squeezenet_fixture_synset() -> String {
    let mut text = (0..1000)
        .map(|index| {
            if index == 945 {
                "n07720875 bell pepper\n".to_string()
            } else {
                format!("n{:08} class {index}\n", 10_000_000 + index)
            }
        })
        .collect::<String>();
    text.pop();
    text.push_str(", ");
    text.push_str(&"x".repeat(SQUEEZENET_SYNSET_BYTES - text.len() - 1));
    text.push('\n');
    text
}

/// The installed SqueezeNet files under a model folder, with the published
/// file names and byte lengths, for the squeezenet doc examples.
#[allow(dead_code)]
pub fn squeezenet_model_files() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        (
            "squeezenet/deploy.prototxt",
            squeezenet_fixture_prototxt().into_bytes(),
        ),
        (
            "squeezenet/squeezenet_v1.1.caffemodel",
            squeezenet_fixture_caffemodel(),
        ),
        (
            "squeezenet/synset.txt",
            squeezenet_fixture_synset().into_bytes(),
        ),
    ]
}
