//! Build a tiny ONNX image model without requiring the ONNX exporter to
//! support spatial layers or an external runtime to generate the fixture.

use futures::executor::block_on;
use runmat_builtins::DeepLearningLayerKind as K;
use runmat_value::{NumericDType, NumericStorage, Tensor, Value};

use crate::dispatcher::call_builtin_async;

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
    let mut model = Vec::new();
    number(&mut model, 1, 10);
    bytes(&mut model, 7, &graph);
    bytes(&mut model, 8, b"\x10\x11"); // Standard opset 17.
    model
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
    let verify = |net: &Value, expected: &[f64]| {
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
        verify(net, &[37., 42., 34., 50., 55., 30., 400., 450., 550.]);
    }
    std::fs::write(&path, model(IMAGE, 3, true, 1)).unwrap();
    let network = block_on(call_builtin_async("importONNXNetwork", &args)).unwrap();
    verify(
        network.value(),
        &[18.5, 42., 34., 25., 55., 30., 200., 450., 550.],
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
    );

    std::fs::write(&path, model([None; 3], 3, false, 1)).unwrap();
    *supplied.last_mut().unwrap() =
        Value::Tensor(Tensor::new(vec![2., 3., 3.], vec![1, 3]).unwrap());
    let network = block_on(call_builtin_async("importONNXNetwork", &supplied)).unwrap();
    verify(
        network.value(),
        &[37., 42., 34., 50., 55., 30., 400., 450., 550.],
    );
}
