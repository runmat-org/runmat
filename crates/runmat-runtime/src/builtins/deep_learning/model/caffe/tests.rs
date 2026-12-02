use super::*;

use crate::builtins::deep_learning::model::caffe::{deployment, layers};
#[cfg(not(target_arch = "wasm32"))]
use crate::builtins::deep_learning::model::persistence::fresh_mat_roundtrip;
use runmat_value::{Tensor, Value};

const NETWORK: &str = "importCaffeNetwork";
const MODEL: &[u8] = br#"
    layer { name:"source" type:"Input" top:"x" input_param { shape { dim:[1,1,2,3] } } }
    layer { name:"flattened" type:"InnerProduct" bottom:"x" top:"hidden"
      inner_product_param { num_output:2 } }
    layer { name:"vector" type:"InnerProduct" bottom:"hidden" top:"y"
      inner_product_param { num_output:1 axis:-1 } }
"#;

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

fn blob_field(shape: &[u64], data_tag: u64, words: &[u8]) -> Vec<u8> {
    let mut packed_dims = Vec::new();
    for &extent in shape {
        varint(extent, &mut packed_dims);
    }
    let mut blob_shape = Vec::new();
    bytes(1, &packed_dims, &mut blob_shape);
    let mut blob = Vec::new();
    bytes(7, &blob_shape, &mut blob);
    bytes(data_tag, words, &mut blob);
    blob
}

fn layer_record(name: &[u8], kind: &[u8], blobs: &[Vec<u8>]) -> Vec<u8> {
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

fn packed_single(shape: &[u64], numbers: &[f32]) -> Vec<u8> {
    let data = numbers
        .iter()
        .flat_map(|number| number.to_le_bytes())
        .collect::<Vec<_>>();
    blob_field(shape, 5, &data)
}

#[cfg(not(target_arch = "wasm32"))]
fn packed_double(shape: &[u64], numbers: &[f64]) -> Vec<u8> {
    let data = numbers
        .iter()
        .flat_map(|number| number.to_le_bytes())
        .collect::<Vec<_>>();
    blob_field(shape, 8, &data)
}

fn single_layer(name: &[u8], inputs: u64, outputs: u64, weights: &[f32], bias: &[f32]) -> Vec<u8> {
    layer_record(
        name,
        b"InnerProduct",
        &[
            packed_single(&[outputs, inputs], weights),
            packed_single(&[outputs], bias),
        ],
    )
}

#[test]
fn caffe_checkpoint_binding_preserves_named_image_and_vector_weights_for_prediction() {
    use crate::builtins::deep_learning::model::{
        network_object, predict_deep_learning_object, SERIES_NETWORK_CLASS,
    };
    use futures::executor::block_on;

    let graph = deployment::deploy(MODEL).unwrap();
    let plan = layers::admit(&graph, None, NETWORK).unwrap();
    let weights = (1..=12).map(|number| number as f32).collect::<Vec<_>>();
    // Checkpoint order is intentionally reversed relative to prototxt.
    let bytes = [
        single_layer(b"vector", 2, 1, &[0.5, -0.25], &[1.0]),
        layer_record(b"ignored_blobless_training_record", b"Data", &[]),
        single_layer(b"flattened", 6, 2, &weights, &[0.5, -2.0]),
    ]
    .concat();
    let source = checkpoint(&bytes).unwrap();
    let objects = layers::materialize_weighted(plan, &source, NETWORK).unwrap();
    let Value::Object(first) = &objects[1] else {
        panic!("first dense layer");
    };
    let Some(Value::Tensor(w)) = first.property("Weights") else {
        panic!("trained weights");
    };
    assert_eq!(w.shape(), &[2, 6]);
    assert_eq!(
        w.as_f32_slice().unwrap(),
        &[1., 7., 4., 10., 2., 8., 5., 11., 3., 9., 6., 12.]
    );
    let Value::Object(net) =
        network_object(SERIES_NETWORK_CLASS, objects, BTreeMap::new(), NETWORK).unwrap()
    else {
        panic!("canonical network");
    };
    assert_eq!(net.property("Initialized"), Some(&Value::Bool(true)));
    let x = Value::Tensor(Tensor::from_f32(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]).unwrap());
    let out = block_on(predict_deep_learning_object(net, x, vec![])).unwrap();
    let [Value::Tensor(out)] = out.as_slice() else {
        panic!("native numeric prediction");
    };
    // Caffe's row-major input is [1,3,5,2,4,6], giving [86.5,210].
    assert_eq!(out.as_f32_slice().unwrap(), &[-8.25]);
}

#[test]
fn caffe_checkpoint_binding_rejects_inconsistent_models_before_publication() {
    let graph = deployment::deploy(MODEL).unwrap();
    let valid = single_layer(b"flattened", 6, 2, &[1.; 12], &[0.; 2]);
    let tail = single_layer(b"vector", 2, 1, &[1.; 2], &[0.]);
    for (bytes, message) in [
        (valid.clone(), "missing trained parameters"),
        (
            [valid.clone(), layer_record(b"vector", b"Convolution", &[])].concat(),
            "expected type InnerProduct",
        ),
        (
            [
                single_layer(b"flattened", 2, 6, &[1.; 12], &[0.; 6]),
                tail.clone(),
            ]
            .concat(),
            "expected Weights [2, 6]",
        ),
        (
            [
                valid.clone(),
                layer_record(
                    b"vector",
                    b"InnerProduct",
                    &[
                        packed_single(&[1, 2], &[1., 1.]),
                        blob_field(&[1], 8, &1f64.to_le_bytes()),
                    ],
                ),
            ]
            .concat(),
            "same precision",
        ),
        (
            [
                valid.clone(),
                tail.clone(),
                single_layer(b"unknown", 1, 1, &[1.], &[0.]),
            ]
            .concat(),
            "no matching selected deployment layer",
        ),
        (
            [
                valid.clone(),
                tail,
                layer_record(b"source", b"Input", &[packed_single(&[1], &[1.])]),
            ]
            .concat(),
            "expected no parameter blobs",
        ),
    ] {
        let source = checkpoint(&bytes).unwrap();
        let plan = layers::admit(&graph, None, NETWORK).unwrap();
        let error = bind(&plan, &source, NETWORK)
            .err()
            .expect("mismatch must fail");
        assert!(error.message().contains(message), "{error}");
    }
}

#[test]
fn caffe_checkpoint_binding_keeps_double_words_without_rounding() {
    let graph = deployment::deploy(br#"
      layer { name:"image" type:"Input" top:"x" input_param { shape { dim:[1,1,1,2] } } }
      layer { name:"ip" type:"InnerProduct" bottom:"x" top:"y" inner_product_param { num_output:1 } }
    "#).unwrap();
    let plan = layers::admit(&graph, None, NETWORK).unwrap();
    let precise = 1.000_000_000_000_000_2_f64;
    let weight = [precise.to_le_bytes(), (-0.0f64).to_le_bytes()].concat();
    let bias = f64::from_bits(0x7ff8_0000_0000_0015).to_le_bytes();
    let bytes = layer_record(
        b"ip",
        b"InnerProduct",
        &[blob_field(&[1, 2], 8, &weight), blob_field(&[1], 8, &bias)],
    );
    let source = checkpoint(&bytes).unwrap();
    let bound = bind(&plan, &source, NETWORK).unwrap();
    let (weight, b) = bound.parameters("ip", NETWORK).unwrap();
    assert_eq!(
        weight.as_f64_slice().unwrap()[0].to_bits(),
        precise.to_bits()
    );
    assert_eq!(
        weight.as_f64_slice().unwrap()[1].to_bits(),
        (-0.0f64).to_bits()
    );
    assert_eq!(b.unwrap().as_f64_slice().unwrap()[0].to_le_bytes(), bias);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn caffe_network_import_classifies_with_trained_weights_and_documented_classes() {
    use crate::builtins::{
        deep_learning::model::SERIES_NETWORK_CLASS, table::categorical_observation_labels,
    };
    use crate::dispatcher::{call_builtin_async, call_builtin_async_with_outputs};
    use futures::executor::block_on;
    use runmat_builtins::DeepLearningLayerKind as K;
    use runmat_value::StringArray;

    let directory = tempfile::tempdir().unwrap();
    let prototxt = directory.path().join("classifier.prototxt");
    let caffemodel = directory.path().join("classifier.caffemodel");
    const DEPLOYMENT: &str = r#"
      layer { name:"images" type:"Input" top:"x" input_param { shape { dim:[1,1,2,3] } } }
      layer { name:"training" type:"Data" top:"ignored" include { phase:TRAIN } }
      layer { name:"dense" type:"InnerProduct" bottom:"x" top:"scores" inner_product_param { num_output:2 } }
      layer { name:"prob" type:"Softmax" bottom:"scores" top:"prob" include { phase:TEST } }
    "#;
    std::fs::write(&prototxt, DEPLOYMENT).unwrap();
    std::fs::write(
        &caffemodel,
        single_layer(
            b"dense",
            6,
            2,
            // Caffe width varies fastest. The two outputs select different
            // off-diagonal coordinates from a non-square input image.
            &[0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 0.],
            &[0., 0.],
        ),
    )
    .unwrap();
    let files = [
        Value::string(prototxt.to_string_lossy().into_owned()),
        Value::string(caffemodel.to_string_lossy().into_owned()),
    ];
    let x = Value::Tensor(Tensor::new(vec![0., 2., 3., 0., 0., 0.], vec![2, 3]).unwrap());
    let infer = |net: &Value, x: &Value, count: usize, label: &str, probability: f32| {
        let Value::Object(net_obj) = net else {
            panic!("canonical network")
        };
        assert!(net_obj.class_name().is(SERIES_NETWORK_CLASS));
        assert_eq!(net_obj.property("Initialized"), Some(&Value::Bool(true)));
        let Some(Value::ObjectArray(layers)) = net_obj.property("Layers") else {
            panic!("typed layers")
        };
        assert_eq!(layers.shape(), [count, 1]);
        assert!(matches!(&layers.data()[count - 1], Value::Object(layer)
            if layer.class_name().is(K::ClassificationOutput.class())));
        let result = block_on(call_builtin_async_with_outputs(
            "classify",
            &[net.clone(), x.clone()],
            2,
        ))
        .unwrap();
        let Value::OutputList(outputs) = result.value() else {
            panic!("classifier outputs")
        };
        let [Value::Object(labels), Value::Tensor(scores)] = outputs.as_slice() else {
            panic!("categorical label and score matrix")
        };
        assert_eq!(
            categorical_observation_labels(labels).unwrap(),
            [Some(label.to_owned())]
        );
        assert_eq!(scores.shape(), [1, 2]);
        assert!((scores.as_f32_slice().unwrap()[0] - probability).abs() <= 1e-6);
    };
    let default = block_on(call_builtin_async(NETWORK, &files)).unwrap();
    infer(default.value(), &x, 4, "2", 0.268_941_43);

    std::fs::write(
        &prototxt,
        DEPLOYMENT.replace("input_param { shape { dim:[1,1,2,3] } }", ""),
    )
    .unwrap();
    let image_size = Value::Tensor(Tensor::new(vec![2., 3.], vec![1, 2]).unwrap());
    let mean = Value::Tensor(Tensor::new(vec![0., 0., 3., 0., 0., 0.], vec![2, 3]).unwrap());
    let names = Value::StringArray(
        StringArray::new(vec!["zebra".into(), "ant".into()], vec![1, 2]).unwrap(),
    );
    let args = [
        files[0].clone(),
        files[1].clone(),
        Value::string("Classes"),
        names,
        Value::string("AverageImage"),
        mean,
        Value::string("InputSize"),
        image_size,
    ];
    let explicit = block_on(call_builtin_async(NETWORK, &args)).unwrap();
    infer(explicit.value(), &x, 4, "zebra", 0.880_797_1);

    let mut bad_shape = args.clone();
    bad_shape[5] = Value::Num(1.);
    assert!(block_on(call_builtin_async(NETWORK, &bad_shape))
        .unwrap_err()
        .message()
        .contains("complete input image shape"));
    std::fs::write(
        &caffemodel,
        single_layer(b"wrong_name", 6, 2, &[1.; 12], &[0.; 2]),
    )
    .unwrap();
    assert!(block_on(call_builtin_async(NETWORK, &args))
        .unwrap_err()
        .message()
        .contains("missing trained parameters"));

    std::fs::write(
        &prototxt,
        r#"
        layer { name:"images" type:"Input" top:"x" input_param { shape { dim:[1,3,1,1] } } }
        layer { name:"projection" type:"InnerProduct" bottom:"x" top:"features"
          inner_product_param { num_output:3 } }
        layer { name:"dense" type:"InnerProduct" bottom:"features" top:"scores"
          inner_product_param { num_output:2 } }
        layer { name:"prob" type:"Softmax" bottom:"scores" top:"prob" }
        "#,
    )
    .unwrap();
    std::fs::write(
        &caffemodel,
        [
            single_layer(
                b"projection",
                3,
                3,
                &[1., 0., 0., 0., 1., 0., 0., 0., 1.],
                &[0.; 3],
            ),
            single_layer(b"dense", 3, 2, &[1., 0., 0., 0., 0., 1.], &[0.; 2]),
        ]
        .concat(),
    )
    .unwrap();
    let rgb = Value::Tensor(Tensor::new(vec![9., 5., 3.], vec![1, 1, 3]).unwrap());
    let rgb_mean = Value::Tensor(Tensor::new(vec![4., 3., 2.], vec![1, 1, 3]).unwrap());
    let network = block_on(call_builtin_async(
        NETWORK,
        &[
            files[0].clone(),
            files[1].clone(),
            Value::string("AverageImage"),
            rgb_mean,
        ],
    ))
    .unwrap();
    // Center in RGB order, map the first projection to BGR [1 2 5], and
    // preserve that learned order through the second projection: [1 5].
    infer(network.value(), &rgb, 5, "2", 0.017_986_21);

    std::fs::write(
        &prototxt,
        r#"
        layer { name:"images" type:"Input" top:"x" }
        layer { name:"conv" type:"Convolution" bottom:"x" top:"map"
          convolution_param { num_output:1 axis:-3 kernel_size:2 } }
        layer { name:"dense" type:"InnerProduct" bottom:"map" top:"scores"
          inner_product_param { num_output:2 } }
        layer { name:"prob" type:"Softmax" bottom:"scores" top:"prob" }
        "#,
    )
    .unwrap();
    let input_size = Value::Tensor(Tensor::new(vec![2., 3., 3.], vec![1, 3]).unwrap());
    let no_weights = block_on(call_builtin_async(
        "importCaffeLayers",
        &[
            files[0].clone(),
            Value::string("InputSize"),
            input_size.clone(),
        ],
    ))
    .unwrap();
    let Value::ObjectArray(untrained) = no_weights.value() else {
        panic!("typed layer row")
    };
    let Value::Object(conv) = &untrained.data()[1] else {
        panic!("typed convolution layer")
    };
    assert!(conv.class_name().is(K::Convolution2D.class()));
    assert!(matches!(conv.property("Weights"), Some(Value::Tensor(weights)) if weights.is_empty()));
    let args = [
        files[0].clone(),
        files[1].clone(),
        Value::string("InputSize"),
        input_size,
    ];
    let packed = |shape: &[u64]| {
        [
            layer_record(
                b"conv",
                b"Convolution",
                &[
                    packed_single(shape, &[0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 2., 0.]),
                    packed_single(&[1], &[0.5]),
                ],
            ),
            single_layer(b"dense", 2, 2, &[0., 1. / 16., 0., 0.], &[0., 3.]),
        ]
        .concat()
    };
    std::fs::write(&caffemodel, packed(&[1, 2, 3, 2])).unwrap();
    assert!(block_on(call_builtin_async(NETWORK, &args))
        .unwrap_err()
        .message()
        .contains("expected Weights [1, 3, 2, 2]"));

    std::fs::write(&caffemodel, packed(&[1, 3, 2, 2])).unwrap();
    let network = block_on(call_builtin_async(NETWORK, &args)).unwrap();
    let image = Value::Tensor(
        Tensor::from_f32(
            vec![
                1., 10., 2., 20., 3., 30., 9., 8., 7., 6., 5., 4., 4., 40., 5., 50., 6., 60.,
            ],
            vec![2, 3, 3],
        )
        .unwrap(),
    );
    // Caffe selects the top-right blue and twice the bottom-left red, then
    // adds bias. The feature row is [25.5, 46.5]; the logits are [46.5/16, 3].
    infer(network.value(), &image, 5, "2", 0.476_579_67);

    use crate::builtins::deep_learning::model::parameters::{self, ParameterRole};

    let biased_proto = std::fs::read_to_string(&prototxt).unwrap();
    let bias_free_proto = biased_proto.replace("kernel_size:2", "kernel_size:2 bias_term:false");
    std::fs::write(&prototxt, &bias_free_proto).unwrap();
    assert!(block_on(call_builtin_async(NETWORK, &args))
        .unwrap_err()
        .message()
        .contains("bias_term:false requires exactly one Weights blob"));

    let no_weights = block_on(call_builtin_async(
        "importCaffeLayers",
        &[files[0].clone(), args[2].clone(), args[3].clone()],
    ))
    .unwrap();
    let Value::ObjectArray(layer_row) = no_weights.value() else {
        panic!("typed bias-free layer row")
    };
    let view = parameters::view_layers(layer_row.data(), "importCaffeLayers").unwrap();
    let mut conv = view.iter().filter(|row| row.key.layer_index == 1);
    let weights = conv.next().expect("untrained Weights slot");
    assert_eq!(weights.key.role, ParameterRole::Weights);
    assert!(matches!(weights.value, Some(Value::Tensor(value)) if value.is_empty()));
    assert!(conv.next().is_none());

    let precise = 1.000_000_000_000_000_2_f64;
    let coeff = [0., precise, 0., 0., 0., 0., 0., 0., 0., 0., 2., 0.];
    std::fs::write(
        &caffemodel,
        [
            layer_record(
                b"conv",
                b"Convolution",
                &[packed_double(&[1, 3, 2, 2], &coeff)],
            ),
            single_layer(b"dense", 2, 2, &[0., 1. / 16., 0., 0.], &[0., 3.]),
        ]
        .concat(),
    )
    .unwrap();
    std::fs::write(&prototxt, &biased_proto).unwrap();
    assert!(block_on(call_builtin_async(NETWORK, &args))
        .unwrap_err()
        .message()
        .contains("expected exactly two blobs in Weights/Bias order"));
    std::fs::write(&prototxt, bias_free_proto).unwrap();
    let bias_free = block_on(call_builtin_async(NETWORK, &args)).unwrap();
    let Value::Object(net) = bias_free.value() else {
        panic!("canonical initialized network")
    };
    let Some(Value::ObjectArray(layers)) = net.property("Layers") else {
        panic!("typed layers")
    };
    let Value::Object(conv) = &layers.data()[1] else {
        panic!("canonical 2-D layer")
    };
    assert!(conv.class_name().is(K::Convolution2D.class()));
    let Some(Value::Tensor(weights)) = conv.property("Weights") else {
        panic!("bound double weights")
    };
    assert_eq!(weights.shape(), [2, 2, 3, 1]);
    // Top-right blue: Caffe channel zero maps to MATLAB channel two.
    assert_eq!(
        weights.as_f64_slice().unwrap()[10].to_bits(),
        precise.to_bits()
    );
    assert!(matches!(conv.property("Bias"), Some(Value::Tensor(value)) if value.is_empty()));
    // The feature row is now [25,46], yielding [46/16,3]. An accidental
    // bias or an uninitialized, unfilled slot must not pass this fixture.
    infer(bias_free.value(), &image, 5, "2", 0.468_790_62);

    std::fs::write(
        &caffemodel,
        single_layer(b"dense", 3, 2, &[0., 0., 1. / 8., 0., 0., 0.], &[0., 1.5]),
    )
    .unwrap();
    for (method, label, first_score) in [("AVE", "2", 0.377_540_68), ("MAX", "1", 0.622_459_35)] {
        std::fs::write(
            &prototxt,
            format!(r#"
                input:"x" input_dim:[1,1,1,4]
                layer {{name:"pool" type:"Pooling" bottom:"x" top:"regions"
                  pooling_param {{pool:{method} kernel_h:1 kernel_w:3 stride_h:1 stride_w:2 pad_h:0 pad_w:1 }} }}
                layer {{name:"dense" type:"InnerProduct" bottom:"regions" top:"scores"
                  inner_product_param {{ num_output:2 }} }}
                layer {{name:"prob" type:"Softmax" bottom:"scores" top:"prob"}}
            "#),
        ).unwrap();
        let input = Value::Tensor(Tensor::from_f32(vec![2., 4., 8., 16.], vec![1, 4]).unwrap());
        let network = block_on(call_builtin_async(NETWORK, &files)).unwrap();
        // The last ceil window contains 16 plus one declared pad zero.
        // AVE divides by two (not three or one); MAX keeps 16.
        infer(network.value(), &input, 5, label, first_score);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn caffe_grouped_convolution_preserves_compact_rgb_and_learned_group_order() {
    use crate::{
        builtins::table::categorical_observation_labels,
        context::RuntimeContext,
        dispatcher::{
            call_builtin_async, call_builtin_async_with_outputs,
            call_builtin_async_with_outputs_in_context,
        },
    };
    use futures::executor::block_on;
    use runmat_builtins::DeepLearningLayerKind as K;

    const DEPLOYMENT: &str = r#"
        input:"rgb" input_dim:[1,3,1,1]
        layer {name:"rgb_groups" type:"Convolution" bottom:"rgb" top:"colors"
            convolution_param { num_output:6 kernel_size:1 group:3 }}
        layer {name:"learned_groups" type:"Convolution" bottom:"colors" top:"features"
            convolution_param { num_output:4 kernel_size:1 group:2 bias_term:false }}
        layer {name:"scores" type:"InnerProduct" bottom:"features" top:"scores"
            inner_product_param { num_output:2 }}
        layer {name:"prob" type:"Softmax" bottom:"scores" top:"prob"}
    "#;
    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    let prototxt = directory.path().join("groups.prototxt");
    let caffemodel = directory.path().join("groups.caffemodel");
    let precise = 1.000_000_000_000_000_2;
    let checkpoint = |first_shape: &[u64]| {
        [
            layer_record(
                b"learned_groups",
                b"Convolution",
                &[packed_single(
                    &[4, 3, 1, 1],
                    &[1., 1., 0., 0., -1., 2., 1., 0., 0., 0., 1., 0.5],
                )],
            ),
            single_layer(
                b"scores",
                4,
                2,
                &[0., 0.5, 0., 0., 0., 0., 0., 1.],
                &[0.; 2],
            ),
            layer_record(
                b"rgb_groups",
                b"Convolution",
                &[
                    packed_double(first_shape, &[precise, -1., 2., 0.5, -1., 3.]),
                    packed_double(&[6], &[-0., 1., -2., 0., 1., -1.]),
                ],
            ),
        ]
        .concat()
    };
    let args = [
        Value::string(prototxt.to_string_lossy().into_owned()),
        Value::string(caffemodel.to_string_lossy().into_owned()),
        Value::string("AverageImage"),
        Value::Tensor(Tensor::new(vec![4., 3., 2.], vec![1, 1, 3]).unwrap()),
    ];
    std::fs::write(
        &prototxt,
        DEPLOYMENT.replace("group:2 bias_term:false", "group:4 bias_term:false"),
    )
    .unwrap();
    let error = block_on(call_builtin_async("importCaffeLayers", &args[..1])).unwrap_err();
    assert!(error
        .message()
        .contains("input channels must be divisible by group"));

    std::fs::write(&prototxt, DEPLOYMENT).unwrap();
    let untrained = block_on(call_builtin_async("importCaffeLayers", &args[..1])).unwrap();
    let Value::ObjectArray(untrained) = untrained.value() else {
        panic!("typed layers from deployment")
    };
    assert!(matches!(&untrained.data()[1], Value::Object(layer)
        if layer.class_name().is(K::GroupedConvolution2D.class())));

    std::fs::write(&caffemodel, checkpoint(&[3, 2, 1, 1])).unwrap();
    let error = block_on(call_builtin_async(NETWORK, &args)).unwrap_err();
    assert!(error.message().contains("expected Weights [6, 1, 1, 1]"));
    std::fs::write(&caffemodel, checkpoint(&[6, 1, 1, 1])).unwrap();
    let network = block_on(call_builtin_async(NETWORK, &args)).unwrap();

    let verify = |runtime: Option<&RuntimeContext>, network: &Value| {
        let Value::Object(object) = network else {
            panic!("typed initialized network");
        };
        assert_eq!(object.property("Initialized"), Some(&Value::Bool(true)));
        let Some(Value::ObjectArray(layers)) = object.property("Layers") else {
            panic!("typed layer column")
        };
        assert_eq!(layers.shape(), [6, 1]);
        let [Value::Object(first), Value::Object(second)] = &layers.data()[1..3] else {
            panic!("typed grouped convolutions")
        };
        for (layer, groups, input_per_group) in [(first, 3., 1.), (second, 2., 3.)] {
            assert!(layer.class_name().is(K::GroupedConvolution2D.class()));
            assert_eq!(layer.property("NumGroups"), Some(&Value::Num(groups)));
            assert_eq!(
                layer.property("NumChannelsPerGroup"),
                Some(&Value::Num(input_per_group))
            );
            assert_eq!(layer.property("NumFiltersPerGroup"), Some(&Value::Num(2.)));
        }
        let (Some(Value::Tensor(weights)), Some(Value::Tensor(bias))) =
            (first.property("Weights"), first.property("Bias"))
        else {
            panic!("exact grouped weights and bias")
        };
        assert_eq!(weights.shape(), [1, 1, 1, 2, 3]);
        assert_eq!(
            weights.as_f64_slice().unwrap()[0].to_bits(),
            precise.to_bits()
        );
        assert_eq!(bias.shape(), [1, 1, 2, 3]);
        assert_eq!(
            bias.as_f64_slice().unwrap()[0].to_bits(),
            (-0.0_f64).to_bits()
        );
        assert!(
            matches!(second.property("Weights"), Some(Value::Tensor(weights))
            if weights.shape() == [1, 1, 3, 2, 2] && weights.as_f32_slice().is_some())
        );
        assert!(matches!(second.property("Bias"), Some(Value::Tensor(bias)) if bias.is_empty()));

        let rgb = Value::Tensor(Tensor::from_f32(vec![9., 5., 3.], vec![1, 1, 3]).unwrap());
        let args = [network.clone(), rgb];
        let predicted = match runtime {
            Some(runtime) => block_on(call_builtin_async_with_outputs_in_context(
                runtime, "classify", &args, 2,
            )),
            None => block_on(call_builtin_async_with_outputs("classify", &args, 2)),
        }
        .unwrap();
        let Value::OutputList(outputs) = predicted.value() else {
            panic!("classifier outputs")
        };
        let [Value::Object(labels), Value::Tensor(scores)] = outputs.as_slice() else {
            panic!("labels and score matrix")
        };
        assert_eq!(
            categorical_observation_labels(labels).unwrap(),
            [Some("2".into())]
        );
        assert_eq!(scores.shape(), [1, 2]);
        scores.as_f32_slice().unwrap().to_vec()
    };
    let before = verify(None, network.value());
    // Center RGB [9,5,3] to [5,2,1]. The first grouped layer reads BGR
    // [1,2,5], then the second uses the learned channels [1,0,2,1,-4,14].
    // Its output [1,4,1,3] gives logits [2,3].
    assert!((before[0] - 0.268_941_43).abs() <= 1e-6);
    let (reader, loaded) =
        fresh_mat_roundtrip(network.value(), &directory.path().join("groups.mat"));
    let loaded = loaded.expect("fresh-session grouped Caffe MAT load");
    let Value::Struct(fields) = loaded.value() else {
        panic!("MAT variables")
    };
    assert_eq!(
        verify(Some(&reader), fields.fields.get("network").unwrap()),
        before
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn caffe_public_dag_import_binds_both_branches_and_classifies_with_ordered_sum() {
    use crate::builtins::{
        deep_learning::model::{table_rows, DAG_NETWORK_CLASS},
        table::categorical_observation_labels,
    };
    use crate::dispatcher::{
        call_builtin_async, call_builtin_async_with_outputs,
        call_builtin_async_with_outputs_in_context,
    };
    use futures::executor::block_on;
    use runmat_builtins::DeepLearningLayerKind as K;

    const SOURCE: &str = r#"
        layer {name:"x" type:"Input" top:"data" input_param { shape { dim:[1,1,1,3] } }}
        layer {name:"left" type:"InnerProduct" bottom:"data" top:"left"
            inner_product_param { num_output:2 }}
        layer {name:"right" type:"InnerProduct" bottom:"data" top:"right"
            inner_product_param { num_output:2 }}
        layer {name:"add" type:"Eltwise" bottom:["right","left"] top:"sum"
            eltwise_param { operation:SUM coeff:[1,1] }}
        layer {name:"prob" type:"Softmax" bottom:"sum" top:"prob"}
    "#;
    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    let prototxt = directory.path().join("branch.prototxt");
    let caffemodel = directory.path().join("branch.caffemodel");
    std::fs::write(&prototxt, SOURCE).unwrap();
    std::fs::write(
        &caffemodel,
        [
            // Source rows are contiguous; record order is independent of the
            // declaration order and of the Addition input port order.
            single_layer(b"right", 3, 2, &[3., 0., 0., 0., -1., 0.], &[0.; 2]),
            single_layer(b"left", 3, 2, &[1., 0., 0., 0., 2., 0.], &[0.; 2]),
        ]
        .concat(),
    )
    .unwrap();
    let files = [
        Value::string(prototxt.to_string_lossy().into_owned()),
        Value::string(caffemodel.to_string_lossy().into_owned()),
    ];
    let import = || block_on(call_builtin_async(NETWORK, &files));
    let result = import().unwrap();
    let Value::Object(net) = result.value() else {
        panic!("canonical legacy network")
    };
    assert!(net.class_name().is(DAG_NETWORK_CLASS));
    assert_eq!(net.property("Initialized"), Some(&Value::Bool(true)));
    let Some(Value::ObjectArray(layers)) = net.property("Layers") else {
        panic!("typed layers")
    };
    assert_eq!(layers.shape(), [6, 1]);
    let Value::Object(add) = &layers.data()[3] else {
        panic!("typed Addition")
    };
    assert!(add.class_name().is(K::Addition.class()));
    assert_eq!(add.property("NumInputs"), Some(&Value::Num(2.0)));
    for (index, expected) in [
        (1, [1., 0., 0., 2., 0., 0.]),
        (2, [3., 0., 0., -1., 0., 0.]),
    ] {
        let Value::Object(dense) = &layers.data()[index] else {
            panic!("learned branch")
        };
        let Some(Value::Tensor(weights)) = dense.property("Weights") else {
            panic!("bound weights")
        };
        assert_eq!(weights.shape(), [2, 3]);
        assert_eq!(weights.as_f32_slice().unwrap(), expected);
    }
    let Some(Value::Object(connections)) = net.property("Connections") else {
        panic!("connection table")
    };
    assert_eq!(
        table_rows::text(connections, "Connections", "Source", NETWORK).unwrap(),
        ["x", "x", "right", "left", "add", "prob"],
    );
    assert_eq!(
        table_rows::text(connections, "Connections", "Destination", NETWORK).unwrap(),
        [
            "left",
            "right",
            "add/in1",
            "add/in2",
            "prob",
            "ClassificationOutput"
        ],
    );
    let input = Value::Tensor(Tensor::from_f32(vec![2., 3., 4.], vec![1, 3]).unwrap());
    let prediction = block_on(call_builtin_async_with_outputs(
        "classify",
        &[result.value().clone(), input.clone()],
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
    assert_eq!(scores.shape(), [1, 2]);
    // right=[6,-3], left=[2,6], sum=[8,3].
    assert!((scores.as_f32_slice().unwrap()[0] - 0.993_307_2).abs() <= 1e-6);

    let (reader, loaded) =
        fresh_mat_roundtrip(result.value(), &directory.path().join("branch.mat"));
    let loaded = loaded.expect("fresh-session branched MAT load");
    let Value::Struct(fields) = loaded.value() else {
        panic!("MAT variables")
    };
    let restored = fields.fields.get("network").expect("network variable");
    let Value::Object(restored_net) = restored else {
        panic!("restored network")
    };
    assert!(restored_net.class_name().is(DAG_NETWORK_CLASS));
    let Some(Value::ObjectArray(restored_layers)) = restored_net.property("Layers") else {
        panic!("restored typed layers")
    };
    assert_eq!(restored_layers.shape(), [6, 1]);
    let Value::Object(restored_add) = &restored_layers.data()[3] else {
        panic!("restored Addition layer")
    };
    assert!(restored_add.class_name().is(K::Addition.class()));
    assert_eq!(restored_add.property("NumInputs"), Some(&Value::Num(2.0)));
    assert_eq!(
        restored_add.property("InputNames"),
        add.property("InputNames")
    );
    assert_eq!(
        restored_add.property("_AccumulatorPolicy"),
        add.property("_AccumulatorPolicy")
    );
    let Some(Value::Object(restored_connections)) = restored_net.property("Connections") else {
        panic!("restored typed Connections")
    };
    for name in ["Source", "Destination"] {
        assert_eq!(
            table_rows::text(restored_connections, "Connections", name, NETWORK).unwrap(),
            table_rows::text(connections, "Connections", name, NETWORK).unwrap()
        );
    }
    let roundtrip = block_on(call_builtin_async_with_outputs_in_context(
        &reader,
        "classify",
        &[restored.clone(), input.clone()],
        2,
    ))
    .expect("classify restored branch");
    let Value::OutputList(outputs) = roundtrip.value() else {
        panic!("restored classification outputs")
    };
    let [Value::Object(restored_labels), Value::Tensor(restored_scores)] = outputs.as_slice()
    else {
        panic!("restored labels and scores")
    };
    assert_eq!(
        categorical_observation_labels(restored_labels).unwrap(),
        categorical_observation_labels(labels).unwrap()
    );
    assert_eq!(
        restored_scores.as_f32_slice().unwrap(),
        scores.as_f32_slice().unwrap()
    );

    let prediction = block_on(call_builtin_async_with_outputs(
        "predict",
        &[result.value().clone(), input.clone()],
        1,
    ))
    .unwrap();
    let restored_prediction = block_on(call_builtin_async_with_outputs_in_context(
        &reader,
        "predict",
        &[restored.clone(), input.clone()],
        1,
    ))
    .unwrap();
    assert_eq!(restored_prediction.value(), prediction.value());

    let graph = block_on(call_builtin_async("layerGraph", &[result.value().clone()]))
        .expect("extract a branched LayerGraph from the actual public network");
    let assert_graph = |value: &Value| {
        let Value::Object(graph) = value else {
            panic!("canonical LayerGraph")
        };
        assert!(graph.class_name().is(runmat_types::standard::LAYER_GRAPH));
        let Some(Value::ObjectArray(layers)) = graph.property("Layers") else {
            panic!("typed graph Layers")
        };
        assert!(layers.class_name().is(runmat_types::standard::LAYER_CLASS));
        assert_eq!(layers.shape(), [6, 1]);
        let Value::Object(branch) = &layers.data()[2] else {
            panic!("typed learned branch")
        };
        assert!(branch.class_name().is(K::FullyConnected.class()));
        let Value::Object(original_branch) = &restored_layers.data()[2] else {
            unreachable!()
        };
        assert_eq!(
            branch.property("Weights"),
            original_branch.property("Weights")
        );
        let Some(Value::Object(graph_connections)) = graph.property("Connections") else {
            panic!("typed graph Connections")
        };
        for name in ["Source", "Destination"] {
            assert_eq!(
                table_rows::text(graph_connections, "Connections", name, NETWORK).unwrap(),
                table_rows::text(connections, "Connections", name, NETWORK).unwrap()
            );
        }
    };
    assert_graph(graph.value());
    let (graph_reader, loaded_graph) =
        fresh_mat_roundtrip(graph.value(), &directory.path().join("layer-graph.mat"));
    let loaded_graph = loaded_graph.expect("fresh-session LayerGraph MAT load");
    let Value::Struct(vars) = loaded_graph.value() else {
        panic!("graph MAT variables")
    };
    let stored_graph = vars.fields.get("network").expect("LayerGraph variable");
    assert_graph(stored_graph);
    let graph_copy = block_on(call_builtin_async_with_outputs_in_context(
        &graph_reader,
        "layerGraph",
        std::slice::from_ref(stored_graph),
        1,
    ))
    .expect("ordinary graph copy after restore");
    assert_graph(graph_copy.value());
    let analysis = block_on(call_builtin_async_with_outputs_in_context(
        &graph_reader,
        "analyzeNetwork",
        std::slice::from_ref(stored_graph),
        1,
    ))
    .expect("ordinary graph inspection after restore");
    assert!(matches!(analysis.value(), Value::Object(report)
        if report.property("NumLayers") == Some(&Value::Num(6.0))));

    let architecture = block_on(call_builtin_async("importCaffeLayers", &files[..1]))
        .expect("public layer-only import returns a branched LayerGraph");
    let Value::Object(graph) = architecture.value() else {
        panic!("branched import returns a graph")
    };
    assert!(graph.class_name().is(runmat_types::standard::LAYER_GRAPH));
    let Some(Value::ObjectArray(layers)) = graph.property("Layers") else {
        panic!("typed imported Layers")
    };
    assert!(layers.class_name().is(runmat_types::standard::LAYER_CLASS));
    assert_eq!(layers.shape(), [5, 1]);
    assert!(matches!(layers.data().last(), Some(Value::Object(last))
        if last.class_name().is(K::Softmax.class())));
    for branch in &layers.data()[1..3] {
        let Value::Object(branch) = branch else {
            panic!("imported dense layer")
        };
        for property in ["Weights", "Bias"] {
            assert!(
                matches!(branch.property(property), Some(Value::Tensor(value))
                if value.is_empty())
            );
        }
    }
    let Some(Value::Object(graph_connections)) = graph.property("Connections") else {
        panic!("imported branch Connections")
    };
    for name in ["Source", "Destination"] {
        let original = table_rows::text(connections, "Connections", name, NETWORK).unwrap();
        assert_eq!(
            table_rows::text(graph_connections, "Connections", name, "importCaffeLayers")
                .unwrap()
                .as_slice(),
            &original[..5]
        );
    }
    let initialized = block_on(call_builtin_async(
        "dlnetwork",
        &[architecture.value().clone()],
    ))
    .expect("ordinary assembly initializes both imported branches");
    let Value::Object(assembled) = initialized.value() else {
        panic!("assembled dlnetwork")
    };
    assert_eq!(assembled.property("Initialized"), Some(&Value::Bool(true)));
    let Some(Value::ObjectArray(layers)) = assembled.property("Layers") else {
        panic!("assembled Layers")
    };
    let features = [2.0_f64, 3.0, 4.0];
    let mut logits = [0.0; 2];
    for &index in &[2, 1] {
        let Value::Object(branch) = &layers.data()[index] else {
            panic!("initialized dense layer")
        };
        let Some(Value::Tensor(weights)) = branch.property("Weights") else {
            panic!("initializer must fill weights")
        };
        let Some(Value::Tensor(bias)) = branch.property("Bias") else {
            panic!("initializer must fill bias")
        };
        assert_eq!(weights.shape(), [2, 3]);
        assert_eq!(bias.as_f64_slice().unwrap(), &[0.0, 0.0]);
        let weights = weights.as_f64_slice().unwrap();
        for (channel, sum) in logits.iter_mut().enumerate() {
            *sum += features
                .iter()
                .enumerate()
                .map(|(feature, &x)| weights[2 * feature + channel] * x)
                .sum::<f64>();
        }
    }
    let expected = 1.0 / (1.0 + (logits[1] - logits[0]).exp());
    let scores = block_on(call_builtin_async(
        "predict",
        &[
            initialized.value().clone(),
            Value::Tensor(Tensor::new(features.to_vec(), vec![1, 3]).unwrap()),
        ],
    ))
    .expect("host prediction from the layer-only import");
    let Value::Tensor(scores) = scores.value() else {
        panic!("numeric prediction")
    };
    let scores = scores.as_f64_slice().unwrap();
    assert_eq!(scores.len(), 2);
    assert!((scores[0] - expected).abs() < 1e-12);
    assert!((scores[1] - (1.0 - expected)).abs() < 1e-12);

    std::fs::write(
        &caffemodel,
        single_layer(b"right", 3, 2, &[3., 0., 0., 0., -1., 0.], &[0.; 2]),
    )
    .unwrap();
    assert!(import()
        .unwrap_err()
        .message()
        .contains("checkpoint layer 'left': missing trained parameters"));

    // A single-category dictionary and its 1-by-1 code each use a
    // scalar MAT carrier. Classification still needs the typed array pair.
    std::fs::write(&prototxt, SOURCE.replace("num_output:2", "num_output:1")).unwrap();
    std::fs::write(
        &caffemodel,
        [
            single_layer(b"right", 3, 1, &[3., 0., 0.], &[0.]),
            single_layer(b"left", 3, 1, &[1., 0., 0.], &[0.]),
        ]
        .concat(),
    )
    .unwrap();
    let single = import().unwrap();
    let (reader, single) =
        fresh_mat_roundtrip(single.value(), &directory.path().join("single-class.mat"));
    let single = single.expect("fresh-session single-class MAT load");
    let Value::Struct(fields) = single.value() else {
        panic!("single-class MAT variables")
    };
    let single = fields.fields.get("network").unwrap();
    let prediction = block_on(call_builtin_async_with_outputs_in_context(
        &reader,
        "classify",
        &[single.clone(), input],
        2,
    ))
    .expect("classify restored single-category graph");
    let Value::OutputList(outputs) = prediction.value() else {
        panic!("single-class classification outputs")
    };
    let [Value::Object(single_labels), Value::Tensor(single_score)] = outputs.as_slice() else {
        panic!("single-class label and score")
    };
    assert_eq!(
        categorical_observation_labels(single_labels).unwrap(),
        [Some("1".into())]
    );
    assert_eq!(single_score.as_f32_slice().unwrap(), [1.0]);

    std::fs::write(&prototxt, SOURCE.replace("coeff:[1,1]", "coeff:[1,.5]")).unwrap();
    let coefficient = import().unwrap_err();
    assert!(coefficient
        .message()
        .contains("unit Eltwise SUM coefficients"));
    let layer_coefficient =
        block_on(call_builtin_async("importCaffeLayers", &files[..1])).unwrap_err();
    assert_eq!(
        layer_coefficient.identifier(),
        Some("RunMat:deepLearning:Unsupported")
    );
    assert!(layer_coefficient
        .message()
        .contains("unit Eltwise SUM coefficients"));
    std::fs::write(
        &prototxt,
        SOURCE
            .replace("type:\"Eltwise\"", "type:\"Concat\"")
            .replace(
                "eltwise_param { operation:SUM coeff:[1,1] }",
                "concat_param { axis:1 }",
            ),
    )
    .unwrap();
    assert!(import()
        .unwrap_err()
        .message()
        .contains("layer 'add' cannot be imported"));
    std::fs::write(
        &prototxt,
        format!(r#"{SOURCE}layer {{name:"extra" type:"ReLU" bottom:"data" top:"extra"}}"#),
    )
    .unwrap();
    assert!(import()
        .unwrap_err()
        .message()
        .contains("one terminal data output"));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn caffe_spatial_dag_mat_preserves_double_singleton_parameters_and_rejects_wrong_channels() {
    use crate::{
        builtins::{
            deep_learning::{
                arguments::DeepLearningObjectEdit as _,
                model::{
                    layer_collection::{EditedLayers, LayerSlots},
                    DAG_NETWORK_CLASS,
                },
            },
            table::categorical_observation_labels,
        },
        context::RuntimeContext,
        dispatcher::{
            call_builtin_async, call_builtin_async_with_outputs,
            call_builtin_async_with_outputs_in_context,
        },
    };
    use futures::executor::block_on;
    use runmat_builtins::DeepLearningLayerKind as K;
    use runmat_value::ObjectInstance;

    fn network_layer_column(network: &Value) -> (&ObjectInstance, &[Value]) {
        let Value::Object(network) = network else {
            panic!("typed network")
        };
        assert!(network.class_name().is(DAG_NETWORK_CLASS));
        assert_eq!(network.property("Initialized"), Some(&Value::Bool(true)));
        let Some(Value::ObjectArray(layers)) = network.property("Layers") else {
            panic!("typed layers")
        };
        assert_eq!(layers.shape(), [7, 1]);
        (network, layers.data())
    }

    const DEPLOYMENT: &str = r#"
        layer {name:"x" type:"Input" top:"data" input_param { shape { dim:[1,1,1,2] } }}
        layer {name:"left" type:"Convolution" bottom:"data" top:"left"
            convolution_param { num_output:1 kernel_size:1 }}
        layer {name:"right" type:"Convolution" bottom:"data" top:"right"
            convolution_param { num_output:1 kernel_size:1 }}
        layer {name:"sum" type:"Eltwise" bottom:["right","left"] top:"sum"
            eltwise_param { operation:SUM }}
        layer {name:"scores" type:"InnerProduct" bottom:"sum" top:"scores"
            inner_product_param { num_output:2 }}
        layer {name:"prob" type:"Softmax" bottom:"scores" top:"prob"}
    "#;
    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    let prototxt = directory.path().join("spatial.prototxt");
    let caffemodel = directory.path().join("spatial.caffemodel");
    let weight = 1.000_000_000_000_000_2_f64;
    let conv = |name: &[u8], weight: f64, bias: f64| {
        layer_record(
            name,
            b"Convolution",
            &[
                packed_double(&[1, 1, 1, 1], &[weight]),
                packed_double(&[1], &[bias]),
            ],
        )
    };
    std::fs::write(&prototxt, DEPLOYMENT).unwrap();
    std::fs::write(
        &caffemodel,
        [
            conv(b"right", -0.25, 0.5),
            single_layer(b"scores", 2, 2, &[1., 0., 0., 1.], &[0.; 2]),
            conv(b"left", weight, -0.0),
        ]
        .concat(),
    )
    .unwrap();
    let args = [
        Value::string(prototxt.to_string_lossy().into_owned()),
        Value::string(caffemodel.to_string_lossy().into_owned()),
    ];
    let imported = block_on(call_builtin_async(NETWORK, &args))
        .expect("import spatial DAG with exact bound weights");
    let classify = |runtime: Option<&RuntimeContext>, network: &Value| {
        let input = Value::Tensor(Tensor::from_f32(vec![2., -2.], vec![1, 2]).unwrap());
        let args = [network.clone(), input];
        let prediction = match runtime {
            Some(runtime) => block_on(call_builtin_async_with_outputs_in_context(
                runtime, "classify", &args, 2,
            )),
            None => block_on(call_builtin_async_with_outputs("classify", &args, 2)),
        }
        .expect("classify spatial DAG");
        let Value::OutputList(outputs) = prediction.value() else {
            panic!("classification outputs")
        };
        let [Value::Object(labels), Value::Tensor(scores)] = outputs.as_slice() else {
            panic!("label and score matrix")
        };
        assert_eq!(
            categorical_observation_labels(labels).unwrap(),
            [Some("1".into())]
        );
        assert_eq!(scores.shape(), [1, 2]);
        scores.as_f32_slice().unwrap().to_vec()
    };
    let before = classify(None, imported.value());
    // The left branch gives [2,-2] and the right [0,1]. The identity
    // classifier therefore sees logits [2,-1] at single precision.
    assert!((before[0] - 0.952_574_13).abs() <= 1e-6);

    let (reader, loaded) =
        fresh_mat_roundtrip(imported.value(), &directory.path().join("spatial.mat"));
    let loaded = loaded.expect("fresh-session spatial DAG MAT load");
    let Value::Struct(fields) = loaded.value() else {
        panic!("MAT variables")
    };
    let restored = fields.fields.get("network").unwrap();
    let (original, original_layers) = network_layer_column(imported.value());
    let (_, restored_layers) = network_layer_column(restored);
    for layer_column in [original_layers, restored_layers] {
        for (index, weight, bias) in [(1, weight, -0.0_f64), (2, -0.25, 0.5)] {
            let Value::Object(layer) = &layer_column[index] else {
                panic!("typed convolution")
            };
            assert!(layer.class_name().is(K::Convolution2D.class()));
            for (name, shape, expected) in [
                ("Weights", &[1, 1, 1, 1][..], weight),
                ("Bias", &[1, 1, 1][..], bias),
            ] {
                let Some(Value::Tensor(parameter)) = layer.property(name) else {
                    panic!("{name} must remain a tensor")
                };
                assert_eq!(parameter.shape(), shape);
                assert_eq!(
                    parameter.as_f64_slice().unwrap()[0].to_bits(),
                    expected.to_bits()
                );
            }
        }
    }
    for (index, kind) in [(1, K::Convolution2D), (5, K::Softmax)] {
        let (Value::Object(original), Value::Object(restored)) =
            (&original_layers[index], &restored_layers[index])
        else {
            panic!("typed fixed-port layers")
        };
        assert!(restored.class_name().is(kind.class()));
        for property in ["InputNames", "OutputNames"] {
            assert!(matches!(original.property(property), Some(Value::Cell(_))));
            assert_eq!(restored.property(property), original.property(property));
        }
    }
    assert_eq!(classify(Some(&reader), restored), before);

    // Bypass importer admission only to construct an inconsistent saved
    // object. The layer's own declared channel count and initialization bit
    // stay intact; its two-channel parameter cannot fit the producing image.
    let mut invalid = original.clone();
    let mut slots = EditedLayers::copy(&invalid, None, NETWORK).unwrap();
    slots
        .edit_layer(1, |layer| {
            layer
                .replace_dl_property(
                    "Weights",
                    Value::Tensor(Tensor::new(vec![1., 2.], vec![1, 1, 2, 1]).unwrap()),
                )
                .map(drop)
        })
        .unwrap();
    slots.publish(&mut invalid).unwrap();
    assert_eq!(invalid.property("Initialized"), Some(&Value::Bool(true)));
    let (_, invalid) = fresh_mat_roundtrip(
        &Value::Object(invalid),
        &directory.path().join("wrong-channels.mat"),
    );
    let error = invalid.expect_err("load must reject inconsistent initialized DAG weights");
    assert!(
        error.message().contains("Weights has shape [1, 1, 2, 1]"),
        "{error}"
    );
}

#[test]
fn caffe_v2_parameter_preflight_preserves_shape_precision_and_source_words() {
    let single = [
        1.25_f32.to_bits().to_le_bytes(),
        (-0.0_f32).to_bits().to_le_bytes(),
    ]
    .concat();
    let double = 1.000_000_000_000_000_2_f64.to_bits().to_le_bytes();
    let encoded = layer_record(
        b"projection",
        b"InnerProduct",
        &[
            blob_field(&[1, 2], 5, &single),
            blob_field(&[1], 8, &double),
        ],
    );
    let plan = checkpoint(&encoded).unwrap();
    let weights = &plan.layers["projection"];
    assert_eq!(weights.kind, "InnerProduct");
    assert_eq!(weights.blobs[0].shape, [1, 2]);
    let Words::Single(weight_bytes) = weights.blobs[0].data else {
        panic!("single precision")
    };
    assert_eq!(weight_bytes, single.as_slice());
    assert!(encoded
        .windows(single.len())
        .any(|span| std::ptr::eq(span.as_ptr(), weight_bytes.as_ptr())));
    assert_eq!(weights.blobs[1].shape, [1]);
    assert_eq!(weights.blobs[1].data, Words::Double(&double));
}

#[test]
fn caffe_v2_parameter_preflight_rejects_ambiguous_or_inconsistent_checkpoints() {
    let zeros = [0; 4];
    for shape in [
        vec![0],
        vec![u64::MAX],
        vec![i64::MAX as u64, i64::MAX as u64],
        vec![1; MAX_BLOB_RANK + 1],
        vec![2],
    ] {
        let encoded = layer_record(
            b"projection",
            b"InnerProduct",
            &[blob_field(&shape, 5, &zeros)],
        );
        assert!(matches!(checkpoint(&encoded), Err(Invalid(_))));
    }
    let mut mixed = blob_field(&[1], 5, &zeros);
    bytes(8, &[0; 8], &mut mixed);
    let encoded = layer_record(b"projection", b"InnerProduct", &[mixed]);
    assert!(matches!(
        checkpoint(&encoded),
        Err(Invalid("duplicate Caffe singular or packed field"))
    ));

    let mut encoded = layer_record(b"projection", b"InnerProduct", &[]);
    let duplicate = encoded.clone();
    encoded.extend_from_slice(&duplicate);
    assert!(matches!(
        checkpoint(&encoded),
        Err(Invalid("duplicate Caffe checkpoint layer name"))
    ));
    encoded.pop();
    assert!(matches!(
        checkpoint(&encoded),
        Err(Invalid("truncated protobuf field"))
    ));

    let mut legacy = Vec::new();
    bytes(2, &[], &mut legacy);
    assert!(matches!(
        checkpoint(&legacy),
        Err(Unsupported("Caffe V1 checkpoint layers are unsupported"))
    ));
}

/// The R2026a importCaffeLayers and importCaffeNetwork "digitsnet" examples
/// (https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importcaffelayers.html,
/// https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importcaffenetwork.html).
/// The MathWorks example files ship only with MATLAB, so this deployment is
/// authored from the documented layer list with deterministic weights.
#[test]
fn caffe_digitsnet_doc_examples_publish_the_documented_layers() {
    use crate::builtins::deep_learning::display::display_lines;
    use crate::dispatcher::{call_builtin_async, call_builtin_async_with_outputs};
    use futures::executor::block_on;

    const DIGITSNET: &str = r#"
      name: "digitsnet"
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
    let directory = tempfile::tempdir().unwrap();
    let protofile = directory.path().join("digitsnet.prototxt");
    let datafile = directory.path().join("digits_iter_10000.caffemodel");
    std::fs::write(&protofile, DIGITSNET).unwrap();
    let ramp = |count: usize, scale: f32| {
        (0..count)
            .map(|index| ((index % 13) as f32 - 6.0) * scale)
            .collect::<Vec<_>>()
    };
    let conv = layer_record(
        b"conv1",
        b"Convolution",
        &[
            packed_single(&[20, 1, 5, 5], &ramp(500, 0.01)),
            packed_single(&[20], &ramp(20, 0.001)),
        ],
    );
    let dense = single_layer(b"ip1", 2880, 10, &ramp(28_800, 0.001), &ramp(10, 0.01));
    std::fs::write(&datafile, [conv, dense].concat()).unwrap();
    let protofile = Value::string(protofile.to_string_lossy().into_owned());

    // layers = importCaffeLayers(protofile)
    let layers = block_on(call_builtin_async(
        "importCaffeLayers",
        std::slice::from_ref(&protofile),
    ))
    .unwrap()
    .value()
    .clone();
    assert_eq!(
        display_lines(&layers).unwrap(),
        [
            "  1×7 Layer array with layers:",
            "",
            "     1   'testdata'   Image Input             28×28×1 images with 'none' normalization",
            "     2   'conv1'      2-D Convolution         20 5×5 convolutions with stride [1  1] and padding [0  0  0  0]",
            "     3   'relu1'      ReLU                    ReLU",
            "     4   'pool1'      2-D Max Pooling         2×2 max pooling with stride [2  2] and padding [0  0  0  0]",
            "     5   'ip1'        Fully Connected         Fully connected layer with output size 10",
            "     6   'loss'       Softmax                 Softmax",
            "     7   'output'     Classification Output   crossentropyex with 'class1', 'class2', and 8 other classes",
        ]
    );

    // net = importCaffeNetwork(protofile,datafile)
    let net = block_on(call_builtin_async(
        NETWORK,
        &[
            protofile,
            Value::string(datafile.to_string_lossy().into_owned()),
        ],
    ))
    .unwrap()
    .value()
    .clone();
    let Value::Object(object) = &net else {
        panic!("SeriesNetwork")
    };
    assert!(object
        .class_name()
        .is(crate::builtins::deep_learning::model::SERIES_NETWORK_CLASS));
    let Some(Value::ObjectArray(column)) = object.property("Layers") else {
        panic!("typed layer column")
    };
    assert_eq!(column.shape(), [7, 1]);
    let names = display_lines(&Value::ObjectArray(column.clone())).unwrap();
    assert!(names[2].contains("'testdata'") && names[8].contains("'ClassificationOutput'"));
    let image = Value::Tensor(
        Tensor::new(
            ramp(784, 1.0).into_iter().map(f64::from).collect(),
            vec![28, 28],
        )
        .unwrap(),
    );
    let result = block_on(call_builtin_async_with_outputs(
        "classify",
        &[net.clone(), image],
        2,
    ))
    .unwrap();
    let Value::OutputList(outputs) = result.value() else {
        panic!("label and scores")
    };
    let Value::Tensor(scores) = &outputs[1] else {
        panic!("scores")
    };
    assert_eq!(scores.shape(), [1, 10]);
}
