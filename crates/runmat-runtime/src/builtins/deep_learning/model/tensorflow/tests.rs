use super::{
    constants::Constant,
    proto::{Float, Model, Reference},
};
use crate::builtins::deep_learning::model::protobuf::ReadError;
use runmat_value::NumericStorage;

// A producer-equivalent TensorFlow 2 signature wrapper. These helpers emit
// the field numbers and wire types defined by TensorFlow's public protos.
fn varint(mut value: u64, out: &mut Vec<u8>) {
    while value >= 128 {
        out.push((value as u8 & 127) | 128);
        value >>= 7;
    }
    out.push(value as u8);
}

fn integer(out: &mut Vec<u8>, field: u64, value: u64) {
    varint(field << 3, out);
    varint(value, out);
}

fn bytes(out: &mut Vec<u8>, field: u64, value: impl AsRef<[u8]>) {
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

fn shape(out: &mut Vec<u8>, field: u64, dims: &[i64]) {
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
    let fixture = [
        constant("kernel", &[3, 2], &[2., 0., -0., 3., 0., -1.], false),
        matmul,
        unary("relu", "Relu", "MatMul:product:0"),
        unary("Identity", "Identity", "relu:activations:0"),
    ];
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
    let wrapper = model.graph.function(call.callee().unwrap()).unwrap();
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
    let predict = model.graph.function(nested.callee().unwrap()).unwrap();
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
