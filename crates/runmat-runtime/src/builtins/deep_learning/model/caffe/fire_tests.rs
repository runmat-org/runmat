//! A SqueezeNet-style fire module: Caffe Concat on the channel axis becomes
//! a DepthConcatenationLayer, Dropout and Softmax after global pooling stay
//! inside the DAG, and `/` in Caffe layer names becomes `-`.
use crate::builtins::deep_learning::model::{table_rows, DAG_NETWORK_CLASS};
use crate::builtins::table::categorical_observation_labels;
use crate::dispatcher::{call_builtin_async, call_builtin_async_with_outputs};
use futures::executor::block_on;
use runmat_builtins::DeepLearningLayerKind as K;
use runmat_value::{Tensor, Value};

const FIRE: &str = r#"
    name: "fire"
    layer {name:"data" type:"Input" top:"data" input_param { shape { dim:[1,1,4,4] } }}
    layer {name:"conv1" type:"Convolution" bottom:"data" top:"conv1"
        convolution_param { num_output:2 kernel_size:1 }}
    layer {name:"relu_conv1" type:"ReLU" bottom:"conv1" top:"conv1"}
    layer {name:"fire2/squeeze1x1" type:"Convolution" bottom:"conv1" top:"fire2/squeeze1x1"
        convolution_param { num_output:1 kernel_size:1 }}
    layer {name:"fire2/relu_squeeze1x1" type:"ReLU" bottom:"fire2/squeeze1x1" top:"fire2/squeeze1x1"}
    layer {name:"fire2/expand1x1" type:"Convolution" bottom:"fire2/squeeze1x1" top:"fire2/expand1x1"
        convolution_param { num_output:1 kernel_size:1 }}
    layer {name:"fire2/relu_expand1x1" type:"ReLU" bottom:"fire2/expand1x1" top:"fire2/expand1x1"}
    layer {name:"fire2/expand3x3" type:"Convolution" bottom:"fire2/squeeze1x1" top:"fire2/expand3x3"
        convolution_param { num_output:1 pad:1 kernel_size:3 }}
    layer {name:"fire2/relu_expand3x3" type:"ReLU" bottom:"fire2/expand3x3" top:"fire2/expand3x3"}
    layer {name:"fire2/concat" type:"Concat" bottom:"fire2/expand1x1" bottom:"fire2/expand3x3"
        top:"fire2/concat"}
    layer {name:"drop9" type:"Dropout" bottom:"fire2/concat" top:"fire2/concat"
        dropout_param { dropout_ratio:0.5 }}
    layer {name:"conv10" type:"Convolution" bottom:"fire2/concat" top:"conv10"
        convolution_param { num_output:3 kernel_size:1 }}
    layer {name:"pool10" type:"Pooling" bottom:"conv10" top:"pool10"
        pooling_param { pool:AVE global_pooling:true }}
    layer {name:"prob" type:"Softmax" bottom:"pool10" top:"prob"}
"#;

fn varint(mut value: u64, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push((value as u8 & 0x7f) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn field(tag: u64, content: &[u8], out: &mut Vec<u8>) {
    varint((tag << 3) | 2, out);
    varint(content.len() as u64, out);
    out.extend_from_slice(content);
}

fn blob(shape: &[u64], numbers: &[f32]) -> Vec<u8> {
    let mut dims = Vec::new();
    shape.iter().for_each(|&extent| varint(extent, &mut dims));
    let mut blob_shape = Vec::new();
    field(1, &dims, &mut blob_shape);
    let mut out = Vec::new();
    field(7, &blob_shape, &mut out);
    let words = numbers
        .iter()
        .flat_map(|n| n.to_le_bytes())
        .collect::<Vec<_>>();
    field(5, &words, &mut out);
    out
}

/// A Caffe V2 Convolution record with Weights [out,in,k,k] and Bias [out].
fn conv(name: &str, shape: [u64; 4], weights: &[f32], bias: &[f32]) -> Vec<u8> {
    let mut layer = Vec::new();
    field(1, name.as_bytes(), &mut layer);
    field(2, b"Convolution", &mut layer);
    field(7, &blob(&shape, weights), &mut layer);
    field(7, &blob(&shape[..1], bias), &mut layer);
    let mut net = Vec::new();
    field(100, &layer, &mut net);
    net
}

fn checkpoint() -> Vec<u8> {
    let mut center = [0f32; 9];
    center[4] = 1.0;
    [
        // conv1 keeps x and -x; ReLU leaves x and 0.
        conv("conv1", [2, 1, 1, 1], &[1., -1.], &[0., 0.]),
        conv("fire2/squeeze1x1", [1, 2, 1, 1], &[1., 1.], &[0.]),
        conv("fire2/expand1x1", [1, 1, 1, 1], &[2.], &[0.]),
        conv("fire2/expand3x3", [1, 1, 3, 3], &center, &[0.]),
        // conv10 = [2x, x, 1] from the concatenated [2x, x].
        conv(
            "conv10",
            [3, 2, 1, 1],
            &[1., 0., 0., 1., 0., 0.],
            &[0., 0., 1.],
        ),
    ]
    .concat()
}

fn texts(value: &Value, column: &'static str) -> Vec<String> {
    let Value::Object(table) = value else {
        panic!("connection table")
    };
    table_rows::text(table, "Connections", column, "test").unwrap()
}

#[test]
fn caffe_fire_module_imports_depth_concatenation_and_classifies() {
    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    let prototxt = directory.path().join("fire.prototxt");
    let caffemodel = directory.path().join("fire.caffemodel");
    std::fs::write(&prototxt, FIRE).unwrap();
    std::fs::write(&caffemodel, checkpoint()).unwrap();
    let files = [
        Value::string(prototxt.to_string_lossy().into_owned()),
        Value::string(caffemodel.to_string_lossy().into_owned()),
    ];
    let network = block_on(call_builtin_async("importCaffeNetwork", &files)).unwrap();
    let Value::Object(net) = network.value() else {
        panic!("network object")
    };
    assert!(net.class_name().is(DAG_NETWORK_CLASS));
    let Some(Value::ObjectArray(layers)) = net.property("Layers") else {
        panic!("typed layers")
    };
    assert_eq!(layers.shape(), [15, 1]);
    let names = layers
        .data()
        .iter()
        .map(|layer| match layer {
            Value::Object(layer) => String::try_from(layer.property("Name").unwrap()).unwrap(),
            _ => panic!("layer object"),
        })
        .collect::<Vec<_>>();
    assert_eq!(names[3], "fire2-squeeze1x1");
    assert_eq!(names[9], "fire2-concat");
    assert_eq!(names[10], "drop9");
    let Value::Object(concat) = &layers.data()[9] else {
        panic!("concatenation layer")
    };
    assert!(concat.class_name().is(K::DepthConcatenation.class()));
    assert_eq!(concat.property("NumInputs"), Some(&Value::Num(2.0)));
    let connections = net.property("Connections").unwrap();
    let destinations = texts(connections, "Destination");
    let sources = texts(connections, "Source");
    let edge = |source: &str, destination: &str| {
        sources
            .iter()
            .zip(&destinations)
            .any(|(s, d)| s == source && d == destination)
    };
    assert!(edge("fire2-relu_expand1x1", "fire2-concat/in1"));
    assert!(edge("fire2-relu_expand3x3", "fire2-concat/in2"));
    assert!(edge("fire2-concat", "drop9"));
    assert!(edge("prob", "ClassificationOutput"));

    let image = Value::Tensor(Tensor::new(vec![1.0; 16], vec![4, 4]).unwrap());
    let prediction = block_on(call_builtin_async_with_outputs(
        "classify",
        &[network.value().clone(), image],
        2,
    ))
    .unwrap();
    let Value::OutputList(outputs) = prediction.value() else {
        panic!("classification outputs")
    };
    let [Value::Object(labels), Value::Tensor(scores)] = outputs.as_slice() else {
        panic!("labels and scores")
    };
    assert_eq!(
        categorical_observation_labels(labels).unwrap(),
        [Some("1".into())]
    );
    // softmax([2 1 1]) after the global average of [2x, x, 1] with x = 1.
    let e = std::f32::consts::E;
    let expected = [e * e, e, e].map(|v| v / (e * e + 2.0 * e));
    for (got, want) in scores.as_f32_slice().unwrap().iter().zip(expected) {
        assert!((got - want).abs() < 1e-5, "{got} vs {want}");
    }

    // Layer-only import publishes the same graph without learnables.
    let graph = block_on(call_builtin_async("importCaffeLayers", &files[..1])).unwrap();
    let Value::Object(graph) = graph.value() else {
        panic!("layer graph")
    };
    let Some(Value::ObjectArray(graph_layers)) = graph.property("Layers") else {
        panic!("graph layers")
    };
    assert_eq!(graph_layers.shape(), [14, 1]);
}
