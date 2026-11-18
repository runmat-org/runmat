use super::{
    constants::Constant,
    proto::{Float, Model, Reference},
};
use crate::builtins::deep_learning::model::protobuf::ReadError;
use runmat_value::NumericStorage;

// A producer-equivalent TensorFlow 2 signature wrapper. These helpers emit
// the field numbers and wire types defined by TensorFlow's public protos.
pub(super) fn varint(mut value: u64, out: &mut Vec<u8>) {
    while value >= 128 {
        out.push((value as u8 & 127) | 128);
        value >>= 7;
    }
    out.push(value as u8);
}

pub(super) fn integer(out: &mut Vec<u8>, field: u64, value: u64) {
    varint(field << 3, out);
    varint(value, out);
}

pub(super) fn bytes(out: &mut Vec<u8>, field: u64, value: impl AsRef<[u8]>) {
    let value = value.as_ref();
    varint(field << 3 | 2, out);
    varint(value.len() as u64, out);
    out.extend(value);
}

fn map(out: &mut Vec<u8>, field: u64, key: &str, value: impl AsRef<[u8]>) {
    let mut entry = Vec::new();
    bytes(&mut entry, 1, key);
    bytes(&mut entry, 2, value);
    bytes(out, field, entry);
}

pub(super) fn shape(out: &mut Vec<u8>, field: u64, dims: &[i64]) {
    let mut labels = Vec::new();
    for &dim in dims {
        let mut entry = Vec::new();
        integer(&mut entry, 1, dim as u64);
        bytes(&mut labels, 2, entry);
    }
    bytes(out, field, labels);
}

fn endpoint(reference: &str, count: i64) -> Vec<u8> {
    let mut out = Vec::new();
    bytes(&mut out, 1, reference);
    integer(&mut out, 2, 1); // DT_FLOAT
    shape(&mut out, 3, &[-1, count]);
    out
}

fn attr_dtype(out: &mut Vec<u8>, name: &str) {
    let mut attr = Vec::new();
    integer(&mut attr, 6, 1);
    map(out, 5, name, attr);
}

fn node(name: &str, op: &str, inputs: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    bytes(&mut out, 1, name);
    bytes(&mut out, 2, op);
    for input in inputs {
        bytes(&mut out, 3, *input);
    }
    out
}

fn call(name: &str, input: &str, callee: &str) -> Vec<u8> {
    let mut out = node(name, "PartitionedCall", &[input]);
    let mut function = Vec::new();
    bytes(&mut function, 1, callee);
    let mut attr = Vec::new();
    bytes(&mut attr, 10, function);
    map(&mut out, 5, "f", attr);
    // Tin/Tout are list-valued AttrValues. Both have one DT_FLOAT item.
    let mut types = Vec::new();
    bytes(&mut types, 6, [1]);
    let mut attr = Vec::new();
    bytes(&mut attr, 1, types);
    for name in ["Tin", "Tout"] {
        map(&mut out, 5, name, &attr);
    }
    // ConfigProto.allow_soft_placement = true. The importer never loads
    // TensorFlow executor settings.
    let mut config = Vec::new();
    bytes(&mut config, 2, [0x38, 1]);
    map(&mut out, 5, "config_proto", config);
    out
}

fn constant(name: &str, dims: &[i64], values: &[f32], compact: bool) -> Vec<u8> {
    let mut out = node(name, "Const", &[]);
    attr_dtype(&mut out, "dtype");
    let mut tensor = Vec::new();
    integer(&mut tensor, 1, 1);
    shape(&mut tensor, 2, dims);
    let words = values
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    bytes(&mut tensor, if compact { 5 } else { 4 }, words);
    let mut attr = Vec::new();
    bytes(&mut attr, 8, tensor);
    map(&mut out, 5, "value", attr);
    out
}

fn unary(name: &str, op: &str, input: &str) -> Vec<u8> {
    let mut out = node(name, op, &[input]);
    attr_dtype(&mut out, "T");
    out
}

fn function(name: &str, output: &str, tail: &str, nodes: &[Vec<u8>]) -> Vec<u8> {
    let mut signature = Vec::new();
    bytes(&mut signature, 1, name);
    for (field, name) in [(2, "x"), (3, output)] {
        let mut arg = Vec::new();
        bytes(&mut arg, 1, name);
        integer(&mut arg, 3, 1);
        bytes(&mut signature, field, arg);
    }
    let mut out = Vec::new();
    bytes(&mut out, 1, signature);
    for node in nodes {
        bytes(&mut out, 3, node);
    }
    map(&mut out, 4, output, tail);
    out
}

fn saved_model(duplicate_output: bool, duplicate_graph: bool) -> Vec<u8> {
    saved_model_using_port(duplicate_output, duplicate_graph, "relu:activations:0")
}

fn saved_model_using_port(
    duplicate_output: bool,
    duplicate_graph: bool,
    activation_port: &str,
) -> Vec<u8> {
    saved_model_fixture(duplicate_output, duplicate_graph, activation_port, false)
}

fn saved_model_fixture(
    duplicate_output: bool,
    duplicate_graph: bool,
    activation_port: &str,
    with_bias: bool,
) -> Vec<u8> {
    let mut graph = Vec::new();
    let mut placeholder = node("serving_default_x", "Placeholder", &[]);
    attr_dtype(&mut placeholder, "dtype");
    let mut attr = Vec::new();
    shape(&mut attr, 7, &[-1, 3]);
    map(&mut placeholder, 5, "shape", attr);
    bytes(&mut graph, 1, placeholder);
    bytes(
        &mut graph,
        1,
        call(
            "PartitionedCall",
            "serving_default_x",
            "__inference_signature_wrapper_20",
        ),
    );
    // TensorFlow saves non-serving initializer/saver nodes too. They are
    // outside the selected output's data dependencies.
    bytes(&mut graph, 1, node("NoOp", "NoOp", &[]));
    let mut library = Vec::new();
    let mut matmul = node("MatMul", "MatMul", &["x", "kernel:output:0"]);
    attr_dtype(&mut matmul, "T");
    let weights = if with_bias {
        [16_777_216., 0., -16_777_216., 1., 0., 0.]
    } else {
        [2., 0., -0., 3., 0., -1.]
    };
    let mut fixture = vec![constant("kernel", &[3, 2], &weights, false), matmul];
    let source = if with_bias {
        fixture.push(constant("bias", &[2], &[1., 2.], true));
        let mut add = node("BiasAdd", "BiasAdd", &["MatMul:product:0", "bias:output:0"]);
        attr_dtype(&mut add, "T");
        let mut format = Vec::new();
        bytes(&mut format, 2, "NHWC");
        map(&mut add, 5, "data_format", format);
        fixture.push(add);
        "BiasAdd:output:0"
    } else {
        "MatMul:product:0"
    };
    fixture.push(unary("relu", "Relu", source));
    fixture.push(unary("Identity", "Identity", activation_port));
    bytes(
        &mut library,
        1,
        function(
            "__inference_predict_10",
            "identity",
            "Identity:output:0",
            &fixture,
        ),
    );
    bytes(
        &mut library,
        1,
        function(
            "__inference_signature_wrapper_20",
            "identity",
            "Identity:output:0",
            &[
                call("PartitionedCall", "x", "__inference_predict_10"),
                unary("Identity", "Identity", "PartitionedCall:output:0"),
            ],
        ),
    );
    bytes(&mut graph, 2, library);
    let mut meta = Vec::new();
    let mut info = Vec::new();
    bytes(&mut info, 4, "serve");
    bytes(&mut info, 5, "2.15.0");
    bytes(&mut meta, 1, info);
    bytes(&mut meta, 2, graph);
    let mut signature = Vec::new();
    map(&mut signature, 1, "x", endpoint("serving_default_x:0", 3));
    map(
        &mut signature,
        2,
        "scores",
        endpoint("PartitionedCall:0", 2),
    );
    if duplicate_output {
        map(
            &mut signature,
            2,
            "scores",
            endpoint("PartitionedCall:0", 2),
        );
    }
    bytes(&mut signature, 3, "tensorflow/serving/predict");
    map(&mut meta, 5, "serving_default", signature);
    // A reserved init signature is not a prediction signature.
    map(&mut meta, 5, "__saved_model_init_op", b"");
    let mut model = Vec::new();
    integer(&mut model, 1, 1);
    bytes(&mut model, 2, &meta);
    if duplicate_graph {
        bytes(&mut model, 2, meta);
    }
    model
}

#[test]
fn tensor_flow_serving_binding_selects_meta_signature_and_nested_named_ports() {
    let bytes = saved_model(false, false);
    let model = Model::decode(&bytes).unwrap();
    assert_eq!(model.input.key, "x");
    assert_eq!(model.input.dtype, Float::Single);
    assert_eq!(model.input.features, 3);
    assert_eq!(model.output.key, "scores");
    assert_eq!(model.output.features, 2);
    assert_eq!(
        Reference::decode(model.input.reference, false).unwrap(),
        Reference::Graph("serving_default_x")
    );
    let Reference::Graph(producer) = Reference::decode(model.output.reference, false).unwrap()
    else {
        panic!("graph output")
    };
    let call = model.graph.nodes.get(producer).unwrap();
    assert_eq!(call.inputs, ["serving_default_x"]);
    let mut quote = 8192;
    let wrapper = model
        .graph
        .function(call.callee().unwrap(), &mut quote)
        .unwrap();
    assert_eq!(wrapper.inputs[0].name, "x");
    assert_eq!(wrapper.inputs[0].dtype, Float::Single);
    assert_eq!(wrapper.output.name, "identity");
    assert_eq!(
        Reference::decode(wrapper.tail, true).unwrap(),
        Reference::Result {
            producer: "Identity",
            output: "output",
        }
    );
    let nested = wrapper.nodes.get("PartitionedCall").unwrap();
    assert_eq!(
        Reference::decode(nested.inputs[0], true).unwrap(),
        Reference::Argument("x")
    );
    let predict = model
        .graph
        .function(nested.callee().unwrap(), &mut quote)
        .unwrap();
    let kernel = predict.nodes.get("kernel").unwrap();
    assert_eq!(kernel.name, "kernel");
    let mut budget = 48;
    let constant = Constant::from_node(&kernel, &mut budget).unwrap();
    assert_eq!(constant.dims, [3, 2]);
    assert_eq!(constant.dtype, Float::Single);
    let NumericStorage::F32(weights) = constant.data else {
        panic!("exact TensorFlow single")
    };
    assert_eq!(weights, [2., 0., 0., 3., 0., -1.]);
    assert_eq!(weights[2].to_bits(), (-0.0f32).to_bits());
    assert_eq!(budget, 24);
}

#[test]
fn tensor_flow_saved_model_rejects_missing_or_ambiguous_ports_and_constant_extent() {
    assert!(matches!(
        Model::decode(&saved_model(true, false)),
        Err(ReadError::Unsupported(_))
    ));
    assert!(matches!(
        Model::decode(&saved_model(false, true)),
        Err(ReadError::Invalid(_))
    ));
    assert!(matches!(
        Reference::decode("kernel:output:3", true),
        Err(ReadError::Unsupported(_))
    ));
    assert!(matches!(
        Reference::decode("^hidden", false),
        Err(ReadError::Unsupported(_))
    ));
    let wrong_port = saved_model_using_port(false, false, "relu:output:0");
    let model = Model::decode(&wrong_port).unwrap();
    assert!(matches!(
        super::lower::admit(&model),
        Err(ReadError::Invalid(
            "TensorFlow FunctionDef names the wrong operator result"
        ))
    ));
    let mut graph = Vec::new();
    bytes(&mut graph, 1, constant("compact", &[3], &[2., -0.], true));
    bytes(&mut graph, 1, constant("truncated", &[2], &[2.], false));
    let graph = super::proto::Graph::decode(&graph).unwrap();
    let mut budget = 11;
    assert!(Constant::from_node(&graph.nodes.get("compact").unwrap(), &mut budget).is_err());
    assert_eq!(budget, 11);
    let mut budget = 20;
    let value = Constant::from_node(&graph.nodes.get("compact").unwrap(), &mut budget).unwrap();
    let NumericStorage::F32(weights) = value.data else {
        panic!("exact TensorFlow single")
    };
    assert_eq!(weights[2].to_bits(), (-0.0f32).to_bits());
    assert_eq!(budget, 8);
    assert!(Constant::from_node(&graph.nodes.get("truncated").unwrap(), &mut budget).is_err());
    assert_eq!(budget, 8);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn tensor_flow_saved_model_folder_initializes_real_dense_for_dl_and_legacy_networks() {
    use crate::builtins::table::categorical_observation_labels;
    use crate::dispatcher::{call_builtin_async, call_builtin_async_with_outputs};
    use futures::executor::block_on;
    use runmat_value::{StringArray, Tensor, Value};

    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(
        directory.path().join("saved_model.pb"),
        saved_model(false, false),
    )
    .unwrap();
    std::fs::create_dir(directory.path().join("variables")).unwrap();
    let folder = Value::string(directory.path().to_string_lossy().into_owned());
    let labels = Value::StringArray(
        StringArray::new(vec!["left".to_owned(), "right".to_owned()], vec![1, 2]).unwrap(),
    );
    let import = |options: Vec<Value>| {
        let args = std::iter::once(folder.clone())
            .chain(options)
            .collect::<Vec<_>>();
        block_on(call_builtin_async_with_outputs(
            "importTensorFlowNetwork",
            &args,
            1,
        ))
    };
    let features =
        || Value::Tensor(Tensor::from_f32(vec![2., 1., -3., 5., 4., 2.], vec![2, 3]).unwrap());
    let dl = import(vec![
        Value::string("TargetNetwork"),
        Value::string("dlnetwork"),
        Value::string("OutputLayerType"),
        Value::string("pixelclassification"),
        Value::string("Classes"),
        Value::Bool(false),
        Value::string("Verbose"),
        Value::Bool(false),
    ])
    .unwrap();
    let Value::Object(network) = dl.value() else {
        panic!("typed dlnetwork")
    };
    assert!(network.class_name().is(runmat_types::standard::DL_NETWORK));
    assert_eq!(network.property("Initialized"), Some(&Value::Bool(true)));
    let slots = super::super::parameters::view(network, super::NAME).unwrap();
    let [slot] = slots.as_slice() else {
        panic!("kernel is the only learnable slot")
    };
    assert_eq!(
        slot.key.role,
        super::super::parameters::ParameterRole::Weights
    );
    let Some(Value::Tensor(kernel)) = slot.value else {
        panic!("bound TensorFlow kernel")
    };
    assert_eq!(kernel.shape(), [2, 3]);
    assert_eq!(
        kernel.as_f32_slice().unwrap()[2].to_bits(),
        (-0.0f32).to_bits()
    );
    let y = block_on(call_builtin_async(
        "predict",
        &[dl.value().clone(), features()],
    ))
    .unwrap();
    assert!(matches!(y.value(), Value::Tensor(y)
        if y.shape() == [2, 2] && y.as_f32_slice() == Some(&[4., 2., 0., 13.][..])));

    let dag = import(vec![
        Value::string("OutputLayerType"),
        Value::string("classification"),
        Value::string("Classes"),
        labels,
        Value::string("Verbose"),
        Value::Bool(false),
    ])
    .unwrap();
    assert!(matches!(dag.value(), Value::Object(net)
        if net.class_name().is(runmat_types::standard::DAG_NETWORK)));
    let predictions = block_on(call_builtin_async_with_outputs(
        "classify",
        &[dag.value().clone(), features()],
        2,
    ))
    .unwrap();
    let Value::OutputList(outputs) = predictions.value() else {
        panic!("labels and scores")
    };
    let [Value::Object(labels), Value::Tensor(scores)] = outputs.as_slice() else {
        panic!("exact classification outputs")
    };
    assert_eq!(
        categorical_observation_labels(labels).unwrap(),
        [Some("left".to_owned()), Some("right".to_owned())]
    );
    assert_eq!(scores.as_f32_slice(), Some(&[4., 2., 0., 13.][..]));

    std::fs::write(
        directory.path().join("saved_model.pb"),
        saved_model_fixture(false, false, "relu:activations:0", true),
    )
    .unwrap();
    let biased = import(vec![
        Value::string("TargetNetwork"),
        Value::string("dlnetwork"),
        Value::string("Verbose"),
        Value::Bool(false),
    ])
    .unwrap();
    let Value::Object(net) = biased.value() else {
        panic!("typed biased dlnetwork")
    };
    let slots = super::super::parameters::view(net, super::NAME).unwrap();
    let [_, offset] = slots.as_slice() else {
        panic!("TensorFlow kernel and Bias slots")
    };
    assert_eq!(
        offset.key.role,
        super::super::parameters::ParameterRole::Bias
    );
    assert!(matches!(offset.value, Some(Value::Tensor(bias))
        if bias.shape() == [2, 1] && bias.as_f32_slice() == Some(&[1., 2.][..])));
    let x = Value::Tensor(Tensor::from_f32(vec![1.; 3], vec![1, 3]).unwrap());
    let y = block_on(call_builtin_async("predict", &[biased.value().clone(), x])).unwrap();
    // The first dot cancels to zero. Starting with bias loses the unit
    // at the first product instead, and incorrectly predicts zero.
    assert!(matches!(y.value(), Value::Tensor(y) if y.as_f32_slice() == Some(&[1., 3.][..])));
}
