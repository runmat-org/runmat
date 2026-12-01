//! Build a tiny ONNX image model without requiring the ONNX exporter to
//! support spatial layers or an external runtime to generate the fixture.

use futures::executor::block_on;
use runmat_builtins::DeepLearningLayerKind as K;
use runmat_value::{
    CellArray, CharArray, NumericDType, NumericStorage, ObjectInstance, StringArray, Tensor, Value,
};

use crate::dispatcher::{call_builtin_async, call_builtin_async_with_outputs};

use super::super::{
    encode::{encode_initializer, put_varint},
    types::Initializer,
    ONNX_DOUBLE,
};

fn number(out: &mut Vec<u8>, field: u64, value: u64) {
    put_varint(out, field << 3);
    put_varint(out, value);
}

fn bytes(out: &mut Vec<u8>, field: u64, value: &[u8]) {
    put_varint(out, (field << 3) | 2);
    put_varint(out, value.len() as u64);
    out.extend_from_slice(value);
}

fn ints(key: &str, values: &[u64]) -> Vec<u8> {
    let mut packed = Vec::new();
    for &value in values {
        put_varint(&mut packed, value);
    }
    attribute(key, 7, |attr| bytes(attr, 8, &packed))
}

fn attribute(key: &str, kind: u64, payload: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
    let mut attr = Vec::new();
    bytes(&mut attr, 1, key.as_bytes());
    number(&mut attr, 20, kind);
    payload(&mut attr);
    attr
}

fn node(op: &str, inputs: &[&str], output: &str, attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for input in inputs {
        bytes(&mut out, 1, input.as_bytes());
    }
    bytes(&mut out, 2, output.as_bytes());
    bytes(&mut out, 4, op.as_bytes());
    for attr in attrs {
        bytes(&mut out, 5, attr);
    }
    out
}

fn info(name: &str, extents: &[Option<u64>]) -> Vec<u8> {
    let mut shape = Vec::new();
    bytes(&mut shape, 1, b"\x12\x05batch");
    for &extent in extents {
        let mut dim = Vec::new();
        if let Some(extent) = extent {
            number(&mut dim, 1, extent);
        }
        bytes(&mut shape, 1, &dim);
    }
    let mut tensor = Vec::new();
    number(&mut tensor, 1, ONNX_DOUBLE as u64);
    bytes(&mut tensor, 2, &shape);
    let mut kind = Vec::new();
    bytes(&mut kind, 1, &tensor);
    let mut out = Vec::new();
    bytes(&mut out, 1, name.as_bytes());
    bytes(&mut out, 2, &kind);
    out
}

const IMAGE: [Option<u64>; 3] = [Some(3), Some(2), Some(3)];

fn model(input: [Option<u64>; 3], output_width: u64, count_pad: bool, left_pad: u64) -> Vec<u8> {
    let mut graph = Vec::new();
    bytes(&mut graph, 2, b"SpatialWitness");
    for op in [
        node(
            "Conv",
            &["x", "w"],
            "map",
            &[
                attribute("group", 2, |attr| number(attr, 3, 3)),
                attribute("auto_pad", 3, |attr| bytes(attr, 4, b"SAME_UPPER")),
            ],
        ),
        node(
            "AveragePool",
            &["map"],
            "average",
            &[
                ints("kernel_shape", &[1, 2]),
                ints("pads", &[0, left_pad, 0, 0]),
                attribute("count_include_pad", 2, |attr| {
                    number(attr, 3, u64::from(count_pad))
                }),
            ],
        ),
        node(
            "MaxPool",
            &["average"],
            "y",
            &[ints("kernel_shape", &[2, 1])],
        ),
    ] {
        bytes(&mut graph, 1, &op);
    }
    bytes(
        &mut graph,
        5,
        &encode_initializer(
            &Initializer {
                name: "w".into(),
                dims: vec![3, 1, 2, 2],
                data: NumericStorage::F64(vec![1., 2., 3., 4., 0., 1., 0., -1., 1., 0., 0., 0.]),
            },
            NumericDType::F64,
        ),
    );
    bytes(&mut graph, 11, &info("x", &input));
    bytes(
        &mut graph,
        12,
        &info("y", &[Some(3), Some(1), Some(output_width)]),
    );
    encode_model(graph)
}

fn encode_model(graph: Vec<u8>) -> Vec<u8> {
    let mut model = Vec::new();
    number(&mut model, 1, 10);
    bytes(&mut model, 7, &graph);
    bytes(&mut model, 8, b"\x10\x11"); // Standard opset 17.
    model
}

fn feature_model(op: &str) -> Vec<u8> {
    let mut graph = Vec::new();
    bytes(&mut graph, 2, b"OutputContractWitness");
    bytes(&mut graph, 1, &node(op, &["x"], "y", &[]));
    bytes(&mut graph, 11, &info("x", &[Some(3)]));
    bytes(&mut graph, 12, &info("y", &[Some(3)]));
    encode_model(graph)
}

fn last_layer(graph: &Value) -> &ObjectInstance {
    let Value::Object(graph) = graph else {
        panic!("typed import")
    };
    let layers = match graph.property("Layers") {
        Some(Value::ObjectArray(layers)) => layers.data(),
        _ => panic!("imported Layers"),
    };
    let Some(Value::Object(layer)) = layers.last() else {
        panic!("terminal layer")
    };
    layer
}

#[test]
fn imports_onnx_legacy_output_options_and_preserves_class_order() {
    use crate::{
        builtins::table::{categorical_from_args, categorical_observation_labels},
        call::FunctionArgumentView,
    };

    const LAYERS: &str = "importONNXLayers";
    const NETWORK: &str = "importONNXNetwork";
    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("output.onnx");
    std::fs::write(&path, feature_model("Identity")).unwrap();
    let file = Value::string(path.to_string_lossy().into_owned());
    let format = [
        file.clone(),
        Value::string("OutputDataFormats"),
        Value::string("BC"),
    ];
    let graph = block_on(call_builtin_async(LAYERS, &format)).unwrap();
    let layer = last_layer(graph.value());
    assert!(layer.class_name().is(K::ClassificationOutput.class()));
    assert_eq!(layer.property("Classes"), Some(&Value::string("auto")));

    let image = Value::Tensor(Tensor::new(vec![4., 0., 1., 1., 0., 3.], vec![2, 3]).unwrap());
    let classify = |network: &Value| {
        let labels = block_on(call_builtin_async_with_outputs(
            "classify",
            &[network.clone(), image.clone()],
            1,
        ))
        .unwrap();
        let Value::Object(labels) = labels.value() else {
            panic!("categorical prediction")
        };
        categorical_observation_labels(labels).unwrap()
    };
    let auto = block_on(call_builtin_async(NETWORK, &format)).unwrap();
    assert!(last_layer(auto.value())
        .class_name()
        .is(K::ClassificationOutput.class()));
    assert_eq!(classify(auto.value()), [Some("1".into()), Some("3".into())]);

    let strings = |labels: &[&str]| {
        Value::StringArray(
            StringArray::new(
                labels.iter().map(|label| (*label).into()).collect(),
                vec![1, labels.len()],
            )
            .unwrap(),
        )
    };
    let names = strings(&["zebra", "cat", "ant"]);
    let category_args = [
        names.clone(),
        strings(&["ant", "zebra", "cat"]),
        Value::string("Ordinal"),
        Value::Bool(true),
    ];
    let categorical =
        categorical_from_args(FunctionArgumentView::from_slice(&category_args)).unwrap();
    let chars = |text| Value::CharArray(CharArray::new_row(text));
    let cells = Value::Cell(
        CellArray::new(vec![chars("zebra"), chars("cat"), chars("ant")], 3, 1).unwrap(),
    );
    for classes in [names, cells, categorical.clone(), strings(&["auto"])] {
        let auto = matches!(&classes, Value::StringArray(array) if array.data().len() == 1);
        let args = [
            file.clone(),
            Value::string("OutputLayerType"),
            Value::string("classification"),
            Value::string("Classes"),
            classes.clone(),
        ];
        let result = block_on(call_builtin_async(NETWORK, &args)).unwrap();
        let class = last_layer(result.value()).property("Classes").unwrap();
        if classes == categorical {
            assert_eq!(
                class, &categorical,
                "retain the supplied dictionary, codes, and ordinal flag"
            );
        }
        let expected = if auto { ["1", "3"] } else { ["zebra", "ant"] };
        assert_eq!(
            classify(result.value()),
            expected.map(|value| Some(value.to_owned()))
        );
    }
    let wrong_count = [
        file.clone(),
        Value::string("Classes"),
        strings(&["zebra", "cat"]),
    ];
    let error = block_on(call_builtin_async(NETWORK, &wrong_count)).unwrap_err();
    assert!(error.message().contains("number of output score channels"));
    let error = block_on(call_builtin_async(LAYERS, &wrong_count)).unwrap_err();
    assert!(error
        .message()
        .contains("Classes is an importONNXNetwork option"));

    let ignored = [
        file.clone(),
        Value::string("Classes"),
        Value::Num(42.),
        Value::string("OutputLayerType"),
        Value::string("pixelclassification"),
        Value::string("TargetNetwork"),
        Value::string("dlnetwork"),
    ];
    let result = block_on(call_builtin_async(NETWORK, &ignored)).unwrap();
    assert!(last_layer(result.value())
        .class_name()
        .is(K::FeatureInput.class()));

    let mut graph_ignored = vec![file.clone()];
    graph_ignored.extend_from_slice(&ignored[3..]);
    let result = block_on(call_builtin_async(LAYERS, &graph_ignored)).unwrap();
    assert!(last_layer(result.value())
        .class_name()
        .is(K::FeatureInput.class()));

    std::fs::write(&path, feature_model("Softmax")).unwrap();
    let regression = [
        file,
        Value::string("OutputDataFormats"),
        Value::string("BC"),
        Value::string("OutputLayerType"),
        Value::string("regression"),
    ];
    for builtin in [LAYERS, NETWORK] {
        let result = block_on(call_builtin_async(builtin, &regression)).unwrap();
        let layer = last_layer(result.value());
        assert!(layer.class_name().is(K::RegressionOutput.class()));
        assert!(layer.property("Classes").is_none());
    }
    let mut reg_with_classes = regression.to_vec();
    reg_with_classes.extend([Value::string("Classes"), categorical]);
    let error = block_on(call_builtin_async(NETWORK, &reg_with_classes)).unwrap_err();
    assert!(error
        .message()
        .contains("Classes requires a classification output"));
}

fn flatten_model(axis: i64, with_head: bool) -> Vec<u8> {
    let mut graph = Vec::new();
    bytes(&mut graph, 2, b"FlattenWitness");
    let output = if with_head { "features" } else { "y" };
    bytes(
        &mut graph,
        1,
        &node(
            "Flatten",
            &["x"],
            output,
            &[attribute("axis", 2, |attr| number(attr, 3, axis as u64))],
        ),
    );
    let features = if with_head {
        bytes(
            &mut graph,
            1,
            &node("Gemm", &["features", "w"], "scores", &[]),
        );
        bytes(&mut graph, 1, &node("Softmax", &["scores"], "y", &[]));
        let data = (0..12usize)
            .flat_map(|index| {
                [
                    if matches!(index, 1 | 8) { 1. } else { 0. },
                    if matches!(index, 3 | 9) { 1. } else { 0. },
                ]
            })
            .collect();
        bytes(
            &mut graph,
            5,
            &encode_initializer(
                &Initializer {
                    name: "w".into(),
                    dims: vec![12, 2],
                    data: NumericStorage::F64(data),
                },
                NumericDType::F64,
            ),
        );
        2
    } else {
        12
    };
    bytes(&mut graph, 11, &info("x", &[Some(2), Some(2), Some(3)]));
    bytes(&mut graph, 12, &info("y", &[Some(features)]));
    encode_model(graph)
}

#[test]
fn imports_onnx_flatten_in_chw_order_and_feeds_a_legacy_dense_classifier() {
    use crate::builtins::table::categorical_observation_labels;

    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("flatten.onnx");
    let file = Value::string(path.to_string_lossy().into_owned());
    let args = [
        file.clone(),
        Value::string("TargetNetwork"),
        Value::string("dlnetwork"),
        Value::string("InputDataFormats"),
        Value::string("BCSS"),
        Value::string("OutputDataFormats"),
        Value::string("BC"),
    ];
    std::fs::write(&path, flatten_model(2, false)).unwrap();
    let error = block_on(call_builtin_async("importONNXNetwork", &args)).unwrap_err();
    assert!(error.message().contains("Flatten along the batch boundary"));
    std::fs::write(&path, flatten_model(1, false)).unwrap();
    let layers = block_on(call_builtin_async("importONNXLayers", &args)).unwrap();
    let network = block_on(call_builtin_async("dlnetwork", &[layers.value().clone()])).unwrap();
    let Value::Object(network) = network.value() else {
        panic!("typed dlnetwork")
    };
    let Some(Value::ObjectArray(layers)) = network.property("Layers") else {
        panic!("typed layer column")
    };
    assert!(matches!(&layers.data()[1], Value::Object(layer)
        if layer.class_name().is(K::OnnxFlatten.class())));
    let first = [1., 4., 2., 5., 3., 6., 101., 104., 102., 105., 103., 106.];
    let data = first
        .into_iter()
        .chain(first.into_iter().map(|number| -number))
        .collect();
    let image = Value::Tensor(Tensor::new(data, vec![2, 3, 2, 2]).unwrap());
    let prediction = block_on(
        crate::builtins::deep_learning::model::predict_deep_learning_object(
            network.clone(),
            image.clone(),
            vec![],
        ),
    )
    .unwrap();
    let [Value::Tensor(flat)] = prediction.as_slice() else {
        panic!("flattened features")
    };
    let first = [1., 2., 3., 4., 5., 6., 101., 102., 103., 104., 105., 106.];
    let expected = first
        .into_iter()
        .chain(first.into_iter().map(|number| -number))
        .collect::<Vec<_>>();
    assert_eq!(flat.shape(), [12, 2]);
    assert_eq!(flat.as_f64_slice().unwrap(), expected);

    // -3 is the same boundary for a rank-four tensor in opset 17.
    std::fs::write(&path, flatten_model(-3, true)).unwrap();
    let dag = block_on(call_builtin_async("importONNXNetwork", &[file])).unwrap();
    assert!(matches!(dag.value(), Value::Object(network)
        if network.class_name().is(runmat_types::standard::DAG_NETWORK)));
    let prediction = block_on(call_builtin_async_with_outputs(
        "classify",
        &[dag.value().clone(), image],
        2,
    ))
    .unwrap();
    let Value::OutputList(outputs) = prediction.value() else {
        panic!("classification outputs")
    };
    let [Value::Object(labels), Value::Tensor(scores)] = outputs.as_slice() else {
        panic!("categorical labels and native scores")
    };
    assert_eq!(
        categorical_observation_labels(labels).unwrap(),
        [Some("2".into()), Some("1".into())]
    );
    assert_eq!(scores.shape(), [2, 2]);
    // The C/H/W sequence feeds paired dense weights with logits [105,108]
    // in the first sample and their negatives in the second sample.
    for (&actual, expected) in scores.as_f32_slice().unwrap().iter().zip([
        0.047_425_87,
        0.952_574_13,
        0.952_574_13,
        0.047_425_87,
    ]) {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }
}

#[test]
fn imports_bcss_convolution_and_pooling_through_both_onnx_apis() {
    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("spatial.onnx");
    let file = Value::string(path.to_string_lossy().into_owned());
    let args = [
        file.clone(),
        Value::string("TargetNetwork"),
        Value::string("dlnetwork"),
        Value::string("InputDataFormats"),
        Value::string("BCSS"),
        Value::string("OutputDataFormats"),
        Value::string("BCSS"),
    ];
    std::fs::write(&path, model(IMAGE, 2, false, 1)).unwrap();
    let error = block_on(call_builtin_async("importONNXNetwork", &args)).unwrap_err();
    assert!(error.message().contains("terminal tensor and dimensions"));
    std::fs::write(&path, model(IMAGE, 3, false, 1)).unwrap();
    let error = block_on(call_builtin_async("importONNXNetwork", &[file])).unwrap_err();
    assert!(error.message().contains("legacy pixel output layers"));
    let mut wrong_format = args.clone();
    wrong_format[4] = Value::string("BC");
    let error = block_on(call_builtin_async("importONNXLayers", &wrong_format)).unwrap_err();
    assert!(error.message().contains("InputDataFormats differs"));

    let graph = block_on(call_builtin_async("importONNXLayers", &args)).unwrap();
    let assembled = block_on(call_builtin_async("dlnetwork", &[graph.value().clone()])).unwrap();
    let network = block_on(call_builtin_async("importONNXNetwork", &args)).unwrap();
    let verify = |net: &Value, expected: &[f64], count_pad: bool| {
        let Value::Object(net) = net else {
            panic!("canonical network")
        };
        let Some(Value::ObjectArray(layers)) = net.property("Layers") else {
            panic!("typed layer column")
        };
        let [Value::Object(input), Value::Object(conv), Value::Object(avg), Value::Object(max)] =
            layers.data()
        else {
            panic!("four typed spatial layers")
        };
        assert!(input.class_name().is(K::ImageInput.class()));
        assert!(conv.class_name().is(K::GroupedConvolution2D.class()));
        assert!(avg.class_name().is(K::AveragePooling2D.class()));
        assert!(max.class_name().is(K::MaxPooling2D.class()));
        let padding = if count_pad {
            Value::Num(0.0)
        } else {
            Value::CharArray(CharArray::new_row("mean"))
        };
        assert_eq!(avg.property("PaddingValue"), Some(&padding));
        assert!(avg.property("_WindowPolicy").is_none());
        let Some(Value::Tensor(weights)) = conv.property("Weights") else {
            panic!("bound weights")
        };
        assert_eq!(weights.shape(), [2, 2, 1, 1, 3]);
        assert_eq!(
            weights.as_f64_slice().unwrap(),
            [1., 3., 2., 4., 0., 0., 1., -1., 1., 0., 0., 0.]
        );
        assert!(matches!(conv.property("Bias"), Some(Value::Tensor(tensor)) if tensor.is_empty()));
        let image = Value::Tensor(
            Tensor::new(
                vec![
                    1., 4., 2., 5., 3., 6., 10., 40., 20., 50., 30., 60., 100., 400., 200., 500.,
                    300., 600.,
                ],
                vec![2, 3, 3],
            )
            .unwrap(),
        );
        let predicted = block_on(
            crate::builtins::deep_learning::model::predict_deep_learning_object(
                net.clone(),
                image,
                vec![],
            ),
        )
        .unwrap();
        let [Value::Tensor(output)] = predicted.as_slice() else {
            panic!("spatial prediction")
        };
        assert_eq!(output.shape(), [1, 3, 3]);
        assert_eq!(output.as_f64_slice().unwrap(), expected);
    };
    // SAME_UPPER puts the odd convolution padding at bottom/right. The
    // left average window sees one real number; the final max is per column.
    // Distinct first and third channel results detect an RGB/BGR swap.
    for net in [assembled.value(), network.value()] {
        verify(
            net,
            &[37., 42., 34., 50., 55., 30., 400., 450., 550.],
            false,
        );
    }
    std::fs::write(&path, model(IMAGE, 3, true, 1)).unwrap();
    let network = block_on(call_builtin_async("importONNXNetwork", &args)).unwrap();
    verify(
        network.value(),
        &[18.5, 42., 34., 25., 55., 30., 200., 450., 550.],
        true,
    );

    // A two-column leading pad would create a window with no contributors.
    // Refuse it during geometry admission, before a zero divisor can occur.
    std::fs::write(&path, model(IMAGE, 4, false, 2)).unwrap();
    let error = block_on(call_builtin_async("importONNXNetwork", &args)).unwrap_err();
    assert!(error.message().contains("padding smaller than kernel"));

    let missing = [Some(3), Some(2), None];
    std::fs::write(&path, model(missing, 3, false, 1)).unwrap();
    let error = block_on(call_builtin_async("importONNXLayers", &args)).unwrap_err();
    assert!(error.message().contains("specify ImageInputSize"));
    let mut supplied = args.to_vec();
    supplied.extend([
        Value::string("ImageInputSize"),
        Value::Tensor(Tensor::new(vec![10., 3., 8.], vec![3, 1]).unwrap()),
    ]);
    // Only width comes from the option. The model still owns height and channels.
    let graph = block_on(call_builtin_async("importONNXLayers", &supplied)).unwrap();
    let assembled = block_on(call_builtin_async("dlnetwork", &[graph.value().clone()])).unwrap();
    verify(
        assembled.value(),
        &[37., 42., 34., 50., 55., 30., 400., 450., 550.],
        false,
    );

    std::fs::write(&path, model([None; 3], 3, false, 1)).unwrap();
    *supplied.last_mut().unwrap() =
        Value::Tensor(Tensor::new(vec![2., 3., 3.], vec![1, 3]).unwrap());
    let network = block_on(call_builtin_async("importONNXNetwork", &supplied)).unwrap();
    verify(
        network.value(),
        &[37., 42., 34., 50., 55., 30., 400., 450., 550.],
        false,
    );
}

/// A fire-module shaped graph (as in squeezenet): one tensor feeds two 1x1
/// convolutions whose outputs are concatenated along channels, then
/// Dropout, global average pooling, Flatten and an Add of two branches.
fn branch_model() -> Vec<u8> {
    let mut graph = Vec::new();
    bytes(&mut graph, 2, b"FireWitness");
    for op in [
        node("Relu", &["x"], "squeeze", &[]),
        node("Conv", &["squeeze", "w1"], "expand1", &[]),
        node("Conv", &["squeeze", "w2"], "expand2", &[]),
        node(
            "Concat",
            &["expand1", "expand2"],
            "fire",
            &[attribute("axis", 2, |attr| number(attr, 3, 1))],
        ),
        node("Dropout", &["fire"], "dropped", &[]),
        node("GlobalAveragePool", &["dropped"], "pooled", &[]),
        node("Flatten", &["pooled"], "features", &[]),
        node("Relu", &["features"], "rectified", &[]),
        node("Add", &["features", "rectified"], "y", &[]),
    ] {
        bytes(&mut graph, 1, &op);
    }
    for (name, dims, data) in [
        ("w1", vec![2, 2, 1, 1], vec![1., 0., 0., 1.]),
        ("w2", vec![1, 2, 1, 1], vec![1., 1.]),
    ] {
        bytes(
            &mut graph,
            5,
            &encode_initializer(
                &Initializer {
                    name: name.into(),
                    dims,
                    data: NumericStorage::F64(data),
                },
                NumericDType::F64,
            ),
        );
    }
    bytes(&mut graph, 11, &info("x", &[Some(2), Some(2), Some(2)]));
    bytes(&mut graph, 12, &info("y", &[Some(3)]));
    encode_model(graph)
}

#[test]
fn imports_branching_onnx_graphs_with_concat_add_and_dropout() {
    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("fire.onnx");
    std::fs::write(&path, branch_model()).unwrap();
    let file = Value::string(path.to_string_lossy().into_owned());
    let options = [
        Value::string("TargetNetwork"),
        Value::string("dlnetwork"),
        Value::string("InputDataFormats"),
        Value::string("BCSS"),
        Value::string("OutputDataFormats"),
        Value::string("BC"),
    ];
    let args = std::iter::once(file.clone())
        .chain(options.iter().cloned())
        .collect::<Vec<_>>();
    let graph = block_on(call_builtin_async("importONNXLayers", &args)).unwrap();
    let Value::Object(graph) = graph.value() else {
        panic!("typed layer graph")
    };
    let Some(Value::ObjectArray(layers)) = graph.property("Layers") else {
        panic!("imported Layers")
    };
    let kinds = layers
        .data()
        .iter()
        .map(|layer| match layer {
            Value::Object(layer) => K::from_identity(layer.class_name()),
            _ => None,
        })
        .collect::<Vec<_>>();
    for kind in [K::DepthConcatenation, K::Addition, K::Dropout] {
        assert!(kinds.contains(&Some(kind)), "{kinds:?}");
    }
    let network = block_on(call_builtin_async("importONNXNetwork", &args)).unwrap();
    let Value::Object(network) = network.value() else {
        panic!("typed dlnetwork")
    };
    // Channel 1 holds 1..4 and channel 2 holds 10: the pooled features are
    // [2.5, 10, 12.5] and the Add of the two branches doubles them.
    let mut data = vec![1., 2., 3., 4.];
    data.extend([10.; 4]);
    let image = Value::Tensor(Tensor::new(data, vec![2, 2, 2, 1]).unwrap());
    let prediction = block_on(
        crate::builtins::deep_learning::model::predict_deep_learning_object(
            network.clone(),
            image,
            vec![],
        ),
    )
    .unwrap();
    let [Value::Tensor(scores)] = prediction.as_slice() else {
        panic!("branch output")
    };
    assert_eq!(scores.shape(), [3, 1]);
    let values = scores
        .as_f64_slice()
        .map(<[f64]>::to_vec)
        .or_else(|| {
            scores
                .as_f32_slice()
                .map(|values| values.iter().map(|&v| f64::from(v)).collect())
        })
        .unwrap();
    for (actual, expected) in values.iter().zip([5., 20., 25.]) {
        assert!((actual - expected).abs() < 1e-5, "{values:?}");
    }

    // A branch that feeds neither a layer nor the output is refused.
    let mut graph = Vec::new();
    bytes(&mut graph, 2, b"DanglingWitness");
    bytes(&mut graph, 1, &node("Relu", &["x"], "unused", &[]));
    bytes(&mut graph, 1, &node("Elu", &["x"], "y", &[]));
    bytes(&mut graph, 11, &info("x", &[Some(3)]));
    bytes(&mut graph, 12, &info("y", &[Some(3)]));
    std::fs::write(&path, encode_model(graph)).unwrap();
    let error = block_on(call_builtin_async("importONNXLayers", &[file])).unwrap_err();
    assert!(
        error.message().contains("feeds neither another layer"),
        "{}",
        error.message()
    );
}
