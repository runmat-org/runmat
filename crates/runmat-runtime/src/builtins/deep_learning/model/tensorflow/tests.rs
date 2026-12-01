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
    shaped_endpoint(reference, &[-1, count])
}

fn shaped_endpoint(reference: &str, dims: &[i64]) -> Vec<u8> {
    let mut out = Vec::new();
    bytes(&mut out, 1, reference);
    integer(&mut out, 2, 1); // DT_FLOAT
    shape(&mut out, 3, dims);
    out
}

fn attr_dtype(out: &mut Vec<u8>, name: &str) {
    typed_attr(out, name, 1);
}

fn typed_attr(out: &mut Vec<u8>, name: &str, dtype: u64) {
    let mut attr = Vec::new();
    integer(&mut attr, 6, dtype);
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
    typed_call(name, false, &[input], callee, &[1], &[1])
}

fn typed_list(out: &mut Vec<u8>, key: &str, dtypes: &[u8]) {
    let mut types = Vec::new();
    bytes(&mut types, 6, dtypes);
    let mut attr = Vec::new();
    bytes(&mut attr, 1, types);
    map(out, 5, key, attr);
}

fn typed_call(
    name: &str,
    stateful: bool,
    inputs: &[&str],
    callee: &str,
    tin: &[u8],
    tout: &[u8],
) -> Vec<u8> {
    let operation = if stateful {
        "StatefulPartitionedCall"
    } else {
        "PartitionedCall"
    };
    let mut out = node(name, operation, inputs);
    let mut function = Vec::new();
    bytes(&mut function, 1, callee);
    let mut attr = Vec::new();
    bytes(&mut attr, 10, function);
    map(&mut out, 5, "f", attr);
    typed_list(&mut out, "Tin", tin);
    typed_list(&mut out, "Tout", tout);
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
    typed_function(name, &[("x", 1)], (output, 1), tail, nodes, None)
}

fn typed_function(
    name: &str,
    inputs: &[(&str, u64)],
    output: (&str, u64),
    tail: &str,
    nodes: &[Vec<u8>],
    controls: Option<&[&str]>,
) -> Vec<u8> {
    let mut signature = Vec::new();
    bytes(&mut signature, 1, name);
    // OpDef ArgDef uses concrete TensorFlow dtype enum numbers.
    for (field, (name, dtype)) in inputs
        .iter()
        .copied()
        .map(|arg| (2, arg))
        .chain(std::iter::once((3, output)))
    {
        let mut arg = Vec::new();
        bytes(&mut arg, 1, name);
        integer(&mut arg, 3, dtype);
        bytes(&mut signature, field, arg);
    }
    if let Some(controls) = controls {
        integer(&mut signature, 17, 1);
        for control in controls {
            bytes(&mut signature, 20, *control);
        }
    }
    let mut out = Vec::new();
    bytes(&mut out, 1, signature);
    for node in nodes {
        bytes(&mut out, 3, node);
    }
    map(&mut out, 4, output.0, tail);
    if let Some(controls) = controls {
        for control in controls {
            map(&mut out, 6, control, *control);
        }
    }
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

fn placeholder(name: &str, dtype: u64, dims: &[i64]) -> Vec<u8> {
    let mut value = node(name, "Placeholder", &[]);
    typed_attr(&mut value, "dtype", dtype);
    let mut attr = Vec::new();
    shape(&mut attr, 7, dims);
    map(&mut value, 5, "shape", attr);
    value
}

fn handle(name: &str, shared: &str, dims: &[i64]) -> Vec<u8> {
    let mut value = node(name, "VarHandleOp", &[]);
    attr_dtype(&mut value, "dtype");
    let mut attr = Vec::new();
    shape(&mut attr, 7, dims);
    map(&mut value, 5, "shape", attr);
    let mut attr = Vec::new();
    bytes(&mut attr, 2, shared);
    map(&mut value, 5, "shared_name", attr);
    value
}

fn strings(name: &str, values: &[&str]) -> Vec<u8> {
    let mut value = node(name, "Const", &[]);
    typed_attr(&mut value, "dtype", 7);
    let mut tensor = Vec::new();
    integer(&mut tensor, 1, 7);
    shape(&mut tensor, 2, &[values.len() as i64]);
    for &value in values {
        bytes(&mut tensor, 8, value);
    }
    let mut attr = Vec::new();
    bytes(&mut attr, 8, tensor);
    map(&mut value, 5, "value", attr);
    value
}

fn variable_model(bias_result: &str, serving_writes: bool) -> Vec<u8> {
    use super::checkpoint::tests::{BIAS, KERNEL};
    let mut graph = Vec::new();
    for node in [
        placeholder("serving_default_x", 1, &[-1, 3]),
        placeholder("saver_filename", 7, &[]),
        handle("graph_weight_7", "shared_weight_7", &[3, 2]),
        handle("graph_offset_4", "shared_offset_4", &[2]),
        typed_call(
            "StatefulPartitionedCall",
            true,
            &["serving_default_x", "graph_weight_7", "graph_offset_4"],
            "__inference_signature_wrapper_20",
            &[1, 20, 20],
            &[1],
        ),
        typed_call(
            "StatefulPartitionedCall_2",
            true,
            &["saver_filename", "graph_weight_7", "graph_offset_4"],
            "__inference__traced_restore_40",
            &[7, 20, 20],
            &[7],
        ),
        node("NoOp", "NoOp", &[]),
    ] {
        bytes(&mut graph, 1, node);
    }
    let mut restore = node(
        "RestoreV2",
        "RestoreV2",
        &[
            "prefix",
            "tensor_names:output:0",
            "shape_and_slices:output:0",
        ],
    );
    typed_list(&mut restore, "dtypes", &[1, 1]);
    let mut assign_kernel = node(
        "assign_kernel",
        "AssignVariableOp",
        &["resource0", "kernel_value:output:0"],
    );
    attr_dtype(&mut assign_kernel, "dtype");
    let mut assign_bias = node(
        "assign_bias",
        "AssignVariableOp",
        &["resource1", "bias_value:output:0"],
    );
    attr_dtype(&mut assign_bias, "dtype");
    let mut restore_tail = node(
        "restore_tail",
        "Identity",
        &["prefix", "^assign_kernel", "^assign_bias", "^RestoreV2"],
    );
    typed_attr(&mut restore_tail, "T", 7);
    let restore = typed_function(
        "__inference__traced_restore_40",
        &[("prefix", 7), ("resource0", 20), ("resource1", 20)],
        ("identity", 7),
        "restore_tail:output:0",
        &[
            strings("tensor_names", &[BIAS, KERNEL]),
            strings("shape_and_slices", &["", ""]),
            restore,
            unary("kernel_value", "Identity", "RestoreV2:tensors:1"),
            unary("bias_value", "Identity", bias_result),
            assign_kernel,
            assign_bias,
            restore_tail,
        ],
        Some(&["RestoreV2", "assign_kernel", "assign_bias"]),
    );
    let mut read_kernel = node("read_kernel", "ReadVariableOp", &["captured0"]);
    attr_dtype(&mut read_kernel, "dtype");
    let mut read_bias = node("read_bias", "ReadVariableOp", &["captured1"]);
    attr_dtype(&mut read_bias, "dtype");
    let mut matmul = node("MatMul", "MatMul", &["x", "read_kernel:value:0"]);
    attr_dtype(&mut matmul, "T");
    let mut add = node(
        "BiasAdd",
        "BiasAdd",
        &["MatMul:product:0", "read_bias:value:0"],
    );
    attr_dtype(&mut add, "T");
    let mut prediction_nodes = vec![
        read_kernel,
        read_bias,
        matmul,
        add,
        unary("relu", "Relu", "BiasAdd:output:0"),
    ];
    let mut prediction_tail = if serving_writes {
        let mut bad = node(
            "write",
            "AssignVariableOp",
            &["captured0", "read_kernel:value:0"],
        );
        attr_dtype(&mut bad, "dtype");
        prediction_nodes.push(bad);
        node(
            "Identity",
            "Identity",
            &["relu:activations:0", "^read_kernel", "^read_bias", "^write"],
        )
    } else {
        node(
            "Identity",
            "Identity",
            &["relu:activations:0", "^read_kernel", "^read_bias"],
        )
    };
    attr_dtype(&mut prediction_tail, "T");
    prediction_nodes.push(prediction_tail);
    let args = [("x", 1), ("captured0", 20), ("captured1", 20)];
    let prediction = typed_function(
        "__inference_predict_10",
        &args,
        ("identity", 1),
        "Identity:output:0",
        &prediction_nodes,
        Some(&["read_kernel", "read_bias"]),
    );
    let mut wrapper_tail = node(
        "Identity",
        "Identity",
        &[
            "StatefulPartitionedCall:output:0",
            "^StatefulPartitionedCall",
        ],
    );
    attr_dtype(&mut wrapper_tail, "T");
    let wrapper = typed_function(
        "__inference_signature_wrapper_20",
        &args,
        ("identity", 1),
        "Identity:output:0",
        &[
            typed_call(
                "StatefulPartitionedCall",
                true,
                &["x", "captured0", "captured1"],
                "__inference_predict_10",
                &[1, 20, 20],
                &[1],
            ),
            wrapper_tail,
        ],
        Some(&["StatefulPartitionedCall"]),
    );
    let mut library = Vec::new();
    for function in [restore, prediction, wrapper] {
        bytes(&mut library, 1, function);
    }
    bytes(&mut graph, 2, library);
    let mut meta = Vec::new();
    let mut info = Vec::new();
    bytes(&mut info, 4, "serve");
    bytes(&mut info, 5, "2.15.0");
    bytes(&mut meta, 1, info);
    bytes(&mut meta, 2, graph);
    let mut saver = Vec::new();
    bytes(&mut saver, 1, "saver_filename:0");
    bytes(&mut saver, 3, "StatefulPartitionedCall_2");
    integer(&mut saver, 7, 2);
    bytes(&mut meta, 3, saver);
    let mut init = Vec::new();
    let mut init_op = Vec::new();
    bytes(&mut init_op, 1, "NoOp");
    map(&mut init, 2, "__saved_model_init_op", init_op);
    map(&mut meta, 5, "__saved_model_init_op", init);
    let mut signature = Vec::new();
    map(&mut signature, 1, "x", endpoint("serving_default_x:0", 3));
    map(
        &mut signature,
        2,
        "scores",
        endpoint("StatefulPartitionedCall:0", 2),
    );
    bytes(&mut signature, 3, "tensorflow/serving/predict");
    map(&mut meta, 5, "serving_default", signature);
    let mut model = Vec::new();
    integer(&mut model, 1, 1);
    bytes(&mut model, 2, meta);
    model
}

#[test]
fn tensor_flow_serving_binding_selects_meta_signature_and_nested_named_ports() {
    let bytes = saved_model(false, false);
    let model = Model::decode(&bytes).unwrap();
    assert_eq!(model.input.key, "x");
    assert_eq!(model.input.dtype, Float::Single);
    assert_eq!(model.input.shape, super::proto::EndpointShape::Feature(3));
    assert_eq!(model.output.key, "scores");
    assert_eq!(model.output.shape, super::proto::EndpointShape::Feature(2));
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
    assert_eq!(
        wrapper.inputs[0].dtype,
        super::proto::DType::Real(Float::Single)
    );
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
        super::lower::admit(&model, None),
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

#[test]
fn tensor_flow_saver_proves_keys_without_resource_name_matching_or_serving_writes() {
    use super::checkpoint::tests::{BIAS, KERNEL};
    let graph = variable_model("RestoreV2:tensors:0", false);
    let model = Model::decode(&graph).unwrap();
    let bindings = super::restore::bind(&model, &mut (32 * 1024)).unwrap();
    assert_eq!(bindings["graph_weight_7"].key, KERNEL);
    assert_eq!(bindings["graph_weight_7"].shape, [3, 2]);
    assert_eq!(bindings["graph_offset_4"].key, BIAS);
    assert!(super::lower::admit(&model, None)
        .unwrap()
        .needs_checkpoint());
    let bad_port = variable_model("RestoreV2:tensors:2", false);
    let model = Model::decode(&bad_port).unwrap();
    assert!(matches!(
        super::lower::admit(&model, None),
        Err(ReadError::Invalid(
            "TensorFlow assignment has no matching RestoreV2 result"
        ))
    ));
    let writer = variable_model("RestoreV2:tensors:0", true);
    let model = Model::decode(&writer).unwrap();
    assert!(matches!(
        super::lower::admit(&model, None),
        Err(ReadError::Unsupported(
            "TensorFlow serving control dependency is not proven read-only"
        ))
    ));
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

    let (index, shard) = super::checkpoint::tests::feature_checkpoint(
        [16_777_216., 0., -16_777_216., 1., 0., 0.],
        [1., 2.],
    );
    for (member, bytes) in [
        (
            "saved_model.pb",
            variable_model("RestoreV2:tensors:0", false),
        ),
        (super::checkpoint::INDEX, index),
        (super::checkpoint::NUMERIC_SHARD, shard),
    ] {
        std::fs::write(directory.path().join(member), bytes).unwrap();
    }
    let restored = import(vec![
        Value::string("TargetNetwork"),
        Value::string("dlnetwork"),
        Value::string("Verbose"),
        Value::Bool(false),
    ])
    .unwrap();
    let Value::Object(network) = restored.value() else {
        panic!("checkpoint network")
    };
    assert_eq!(network.property("Initialized"), Some(&Value::Bool(true)));
    let restored_slots = super::super::parameters::view(network, super::NAME).unwrap();
    assert_eq!(restored_slots.len(), slots.len());
    for (restored, frozen) in restored_slots.iter().zip(&slots) {
        assert_eq!(restored.key.role, frozen.key.role);
        assert_eq!(restored.value, frozen.value);
    }
    let x = Value::Tensor(Tensor::from_f32(vec![1.; 3], vec![1, 3]).unwrap());
    let restored_y = block_on(call_builtin_async(
        "predict",
        &[restored.value().clone(), x],
    ))
    .unwrap();
    assert_eq!(restored_y.value(), y.value());
}

#[cfg(not(target_arch = "wasm32"))]
const IMAGE_KERNEL: &str = "conv2d/kernel/.ATTRIBUTES/VARIABLE_VALUE";
#[cfg(not(target_arch = "wasm32"))]
const IMAGE_BIAS: &str = "conv2d/bias/.ATTRIBUTES/VARIABLE_VALUE";

#[cfg(not(target_arch = "wasm32"))]
enum SpatialTail<'a> {
    Pool(&'a str),
    MaxPool(&'a str),
    Linear,
    Softmax,
    Classifier { batch: i64, int64_content: bool },
}

#[cfg(not(target_arch = "wasm32"))]
fn spatial_model(
    hwio: &[f32; 16],
    bias: Option<[f32; 2]>,
    checkpoint: bool,
    tail: Option<SpatialTail<'_>>,
) -> Vec<u8> {
    const KERNEL_SHAPE: [i64; 4] = [2, 2, 2, 2];
    let mut graph = Vec::new();
    let mut library = Vec::new();
    let mut meta = Vec::new();
    let known_image = checkpoint || matches!(&tail, Some(SpatialTail::Classifier { .. }));
    let dims = [-1, if known_image { 2 } else { -1 }, 3, 2];
    bytes(&mut graph, 1, placeholder("image", 1, &dims));
    let mut captures = vec![("x", 1)];
    let mut read_controls = Vec::new();
    let (call_op, kernel, kernel_port, captures, controls) = if checkpoint {
        let mut restore = node(
            "restore",
            "RestoreV2",
            &["prefix", "keys:output:0", "slices:output:0"],
        );
        let mut keys = vec![IMAGE_KERNEL];
        let mut restore_args = vec![("prefix", 7), ("captured", 20)];
        let mut assign_controls = vec!["assign"];
        let mut restore_capture = vec!["saver_filename", "graph_filter"];
        let mut serving_capture = vec!["image", "graph_filter"];
        captures.push(("captured", 20));
        read_controls.push("kernel");
        let mut restore_nodes = Vec::new();
        if bias.is_some() {
            keys.push(IMAGE_BIAS);
            restore_args.push(("offset", 20));
            restore_capture.push("graph_offset");
            serving_capture.push("graph_offset");
            assign_controls.push("assign_offset");
            captures.push(("offset", 20));
            read_controls.push("bias");
            bytes(
                &mut graph,
                1,
                handle("graph_offset", "non_checkpoint_offset", &[2]),
            );
            let mut assign_offset = node(
                "assign_offset",
                "AssignVariableOp",
                &["offset", "restore:tensors:1"],
            );
            attr_dtype(&mut assign_offset, "dtype");
            restore_nodes.push(assign_offset);
        }
        typed_list(&mut restore, "dtypes", &vec![1; keys.len()]);
        let mut assign = node(
            "assign",
            "AssignVariableOp",
            &["captured", "restore:tensors:0"],
        );
        attr_dtype(&mut assign, "dtype");
        let mut return_prefix = node("return_prefix", "Identity", &["prefix", "^assign"]);
        typed_attr(&mut return_prefix, "T", 7);
        restore_nodes.extend([
            strings("keys", &keys),
            strings("slices", &vec![""; keys.len()]),
            restore,
            assign,
            return_prefix,
        ]);
        bytes(
            &mut library,
            1,
            typed_function(
                "restore_filter",
                &restore_args,
                ("out", 7),
                "return_prefix:output:0",
                &restore_nodes,
                Some(&assign_controls),
            ),
        );
        for node in [
            placeholder("saver_filename", 7, &[]),
            handle("graph_filter", "non_checkpoint_shared_name", &KERNEL_SHAPE),
            typed_call(
                "restore_call",
                true,
                &restore_capture,
                "restore_filter",
                &restore_args
                    .iter()
                    .map(|&(_, dtype)| dtype as u8)
                    .collect::<Vec<_>>(),
                &[7],
            ),
            typed_call(
                "StatefulPartitionedCall",
                true,
                &serving_capture,
                "spatial_inference",
                &captures
                    .iter()
                    .map(|&(_, dtype)| dtype as u8)
                    .collect::<Vec<_>>(),
                &[1],
            ),
            node("NoOp", "NoOp", &[]),
        ] {
            bytes(&mut graph, 1, node);
        }
        let mut saver = Vec::new();
        bytes(&mut saver, 1, "saver_filename:0");
        bytes(&mut saver, 3, "restore_call");
        integer(&mut saver, 7, 2);
        bytes(&mut meta, 3, saver);
        let mut init = Vec::new();
        let mut init_op = Vec::new();
        bytes(&mut init_op, 1, "NoOp");
        map(&mut init, 2, "__saved_model_init_op", init_op);
        map(&mut meta, 5, "__saved_model_init_op", init);
        let mut read = node("kernel", "ReadVariableOp", &["captured"]);
        attr_dtype(&mut read, "dtype");
        (
            "StatefulPartitionedCall:0",
            read,
            "kernel:value:0",
            captures.as_slice(),
            Some(read_controls.as_slice()),
        )
    } else {
        bytes(
            &mut graph,
            1,
            call("PartitionedCall", "image", "spatial_inference"),
        );
        (
            "PartitionedCall:0",
            constant("kernel", &KERNEL_SHAPE, hwio, false),
            "kernel:output:0",
            captures.as_slice(),
            None,
        )
    };
    let mut conv = node("conv", "Conv2D", &["x", kernel_port]);
    attr_dtype(&mut conv, "T");
    let mut list = Vec::new();
    bytes(&mut list, 3, [1; 4]);
    let mut attr = Vec::new();
    bytes(&mut attr, 1, list);
    map(&mut conv, 5, "strides", attr);
    let mut attr = Vec::new();
    bytes(&mut attr, 2, "SAME");
    map(&mut conv, 5, "padding", attr);
    let mut serving = vec![kernel, conv];
    let mut relu_input = "conv:output:0";
    if let Some(offset) = bias {
        let offset_ref = if checkpoint {
            let mut read = node("bias", "ReadVariableOp", &["offset"]);
            attr_dtype(&mut read, "dtype");
            serving.push(read);
            "bias:value:0"
        } else {
            serving.push(constant("bias", &[2], &offset, false));
            "bias:output:0"
        };
        let mut add = node("add", "BiasAdd", &[relu_input, offset_ref]);
        attr_dtype(&mut add, "T");
        serving.push(add);
        relu_input = "add:output:0";
    }
    if !matches!(&tail, Some(SpatialTail::Linear)) {
        serving.push(unary("relu", "Relu", relu_input));
    }
    let (tail, output_dims): (&str, &[i64]) = match tail {
        Some(SpatialTail::Linear) => (relu_input, &dims),
        Some(SpatialTail::Softmax) => {
            serving.push(unary("probabilities", "Softmax", "relu:activations:0"));
            ("probabilities:softmax:0", &dims)
        }
        Some(tail @ (SpatialTail::Pool(_) | SpatialTail::MaxPool(_))) => {
            let (op, mode) = match tail {
                SpatialTail::Pool(mode) => ("AvgPool", mode),
                SpatialTail::MaxPool(mode) => ("MaxPool", mode),
                _ => unreachable!(),
            };
            let mut avg = unary("avg", op, "relu:activations:0");
            for (key, values) in [("ksize", [1, 2, 2, 1]), ("strides", [1, 1, 2, 1])] {
                let mut list = Vec::new();
                bytes(&mut list, 3, values);
                let mut attr = Vec::new();
                bytes(&mut attr, 1, list);
                map(&mut avg, 5, key, attr);
            }
            let mut attr = Vec::new();
            bytes(&mut attr, 2, mode);
            map(&mut avg, 5, "padding", attr);
            serving.push(avg);
            (
                "avg:output:0",
                if mode == "SAME" {
                    &[-1, 2, 2, 2]
                } else {
                    &[-1, 1, 1, 2]
                },
            )
        }
        Some(SpatialTail::Classifier {
            batch,
            int64_content,
        }) => {
            let shape_dtype = if int64_content { 9 } else { 3 };
            let mut size = node("flatten/shape", "Const", &[]);
            typed_attr(&mut size, "dtype", shape_dtype);
            let mut words = Vec::new();
            integer(&mut words, 1, shape_dtype);
            shape(&mut words, 2, &[2]);
            if int64_content {
                let raw = [batch, 12]
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect::<Vec<_>>();
                bytes(&mut words, 4, raw);
            } else {
                integer(&mut words, 7, batch as u64);
                integer(&mut words, 7, 12);
            }
            let mut attr = Vec::new();
            bytes(&mut attr, 8, words);
            map(&mut size, 5, "value", attr);
            let mut reshape = node(
                "flatten/Reshape",
                "Reshape",
                &["relu:activations:0", "flatten/shape:output:0"],
            );
            attr_dtype(&mut reshape, "T");
            typed_attr(&mut reshape, "Tshape", shape_dtype);
            let mut weights = [0.; 24];
            weights[2 * 2] = 0.25;
            weights[3 * 2 + 1] = 0.25;
            let mut dense = node(
                "head",
                "MatMul",
                &["flatten/Reshape:output:0", "head_kernel:output:0"],
            );
            attr_dtype(&mut dense, "T");
            serving.extend([
                size,
                reshape,
                constant("head_kernel", &[12, 2], &weights, false),
                dense,
                unary("probabilities", "Softmax", "head:product:0"),
            ]);
            ("probabilities:softmax:0", &[-1, 2])
        }
        None => ("relu:activations:0", &dims),
    };
    let wrapper = typed_function(
        "spatial_inference",
        captures,
        ("output", 1),
        tail,
        &serving,
        controls,
    );
    bytes(&mut library, 1, wrapper);
    bytes(&mut graph, 2, library);
    let mut info = Vec::new();
    bytes(&mut info, 4, "serve");
    bytes(&mut info, 5, "2.15.0");
    bytes(&mut meta, 1, info);
    bytes(&mut meta, 2, graph);
    let mut signature = Vec::new();
    map(
        &mut signature,
        1,
        "image",
        shaped_endpoint("image:0", &dims),
    );
    map(
        &mut signature,
        2,
        "output",
        shaped_endpoint(call_op, output_dims),
    );
    bytes(&mut signature, 3, "tensorflow/serving/predict");
    map(&mut meta, 5, "serving_default", signature);
    let mut model = Vec::new();
    integer(&mut model, 1, 1);
    bytes(&mut model, 2, meta);
    model
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn tensor_flow_saved_model_imports_nhwc_convolution_with_image_size() {
    use crate::builtins::deep_learning::arguments::DeepLearningObjectEdit as _;
    use crate::builtins::table::categorical_observation_labels;
    use crate::dispatcher::{
        call_builtin_async, call_builtin_async_in_context, call_builtin_async_with_outputs,
    };
    use futures::executor::block_on;
    use runmat_builtins::DeepLearningLayerKind as K;
    use runmat_value::{CharArray, ObjectInstance, StringArray, Tensor, Value};

    let hwio = [
        1., -1., -0., 1., 0., 0., 1., 0., 2., 0., -1., 0., 3., 0., 0., 0.,
    ];

    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(
        directory.path().join("saved_model.pb"),
        spatial_model(&hwio, None, false, None),
    )
    .unwrap();
    let folder = Value::string(directory.path().to_string_lossy().into_owned());
    let image_size = |width| Value::Tensor(Tensor::new(vec![2., width, 2.], vec![3, 1]).unwrap());
    let import = |target, size| {
        let mut args = vec![
            folder.clone(),
            Value::string("TargetNetwork"),
            Value::string(target),
            Value::string("OutputLayerType"),
            Value::string("classification"),
            Value::string("Verbose"),
            Value::Bool(false),
        ];
        if let Some(size) = size {
            args.extend([Value::string("ImageInputSize"), size]);
        }
        block_on(call_builtin_async(super::NAME, &args))
    };
    let error = import("dlnetwork", None).unwrap_err();
    assert!(error.message().contains("ImageInputSize to resolve"));
    let error = import("dlnetwork", Some(image_size(4.))).unwrap_err();
    assert!(error
        .message()
        .contains("declared TensorFlow input geometry"));
    let error = import("dagnetwork", Some(image_size(3.))).unwrap_err();
    assert!(error.message().contains("spatial output requires"));

    let net = import("dlnetwork", Some(image_size(3.))).unwrap();
    let Value::Object(network) = net.value() else {
        panic!("typed dlnetwork");
    };
    assert_eq!(network.property("Initialized"), Some(&Value::Bool(true)));
    let Some(Value::ObjectArray(layers)) = network.property("Layers") else {
        panic!("typed layer column");
    };
    let [Value::Object(input), Value::Object(conv), Value::Object(relu)] = layers.data() else {
        panic!("image, convolution and activation");
    };
    assert!(input.class_name().is(K::ImageInput.class()));
    assert!(conv.class_name().is(K::Convolution2D.class()));
    assert!(relu.class_name().is(K::Relu.class()));
    let slots = super::super::parameters::view(network, super::NAME).unwrap();
    let [slot] = slots.as_slice() else {
        panic!("only a filter learnable");
    };
    let Some(Value::Tensor(weights)) = slot.value else {
        panic!("bound HWIO filter");
    };
    assert_eq!(weights.shape(), [2, 2, 2, 2]);
    let values = weights.as_f32_slice().unwrap();
    assert_eq!(
        values,
        [1., 2., 0., 3., -0., -1., 1., 0., -1., 0., 0., 0., 1., 0., 0., 0.]
    );
    assert_eq!(values[4].to_bits(), (-0.0f32).to_bits());
    let image = Value::Tensor(
        Tensor::from_f32(
            vec![1., 2., 3., 4., 5., 6., 10., 20., 30., 40., 50., 60.],
            vec![2, 3, 2],
        )
        .unwrap(),
    );
    let predict = |net: &Value| {
        block_on(call_builtin_async("predict", &[net.clone(), image.clone()])).unwrap()
    };
    let frozen = predict(net.value());
    let Value::Tensor(output) = frozen.value() else {
        panic!("typed image prediction");
    };
    // SAME has an odd pad on bottom/right. Compare the full, distinctly
    // ordered channel planes, including the clipped ReLU value at the edge.
    assert_eq!(output.shape(), [2, 3, 2]);
    assert_eq!(
        output.as_f32_slice().unwrap(),
        [27., 42., 39., 64., 0., 6., 9., 18., 27., 36., 45., 54.]
    );

    let (index, shard) =
        super::checkpoint::tests::f32_bundle(&[(IMAGE_KERNEL, &[2, 2, 2, 2], &hwio)]);
    std::fs::create_dir(directory.path().join("variables")).unwrap();
    for (member, bytes) in [
        ("saved_model.pb", spatial_model(&hwio, None, true, None)),
        (super::checkpoint::INDEX, index),
        (super::checkpoint::NUMERIC_SHARD, shard),
    ] {
        std::fs::write(directory.path().join(member), bytes).unwrap();
    }
    // The checkpoint graph specifies complete input geometry. The
    // inconsistent fallback does not change that declaration.
    let restored = import("dlnetwork", Some(image_size(4.))).unwrap();
    let Value::Object(network) = restored.value() else {
        panic!("typed checkpoint dlnetwork");
    };
    let slots = super::super::parameters::view(network, super::NAME).unwrap();
    let [slot] = slots.as_slice() else {
        panic!("only the restored filter learnable");
    };
    let Some(Value::Tensor(restored_weights)) = slot.value else {
        panic!("checkpoint HWIO filter");
    };
    let restored_words = restored_weights.as_f32_slice().unwrap();
    assert_eq!(restored_weights.shape(), weights.shape());
    assert!(restored_words
        .iter()
        .zip(values)
        .all(|(restored, frozen)| restored.to_bits() == frozen.to_bits()));
    assert_eq!(predict(restored.value()).value(), frozen.value());

    let big = 16_777_216.;
    let mut biased_kernel = hwio;
    for word in biased_kernel.iter_mut().step_by(2) {
        *word = 0.;
    }
    biased_kernel[0] = big;
    biased_kernel[4] = -big;
    let offset = [1., -2.];
    let biased_image = Value::Tensor(
        Tensor::from_f32(
            vec![1., 1., 1., 1., 1., 1., 10., 20., 30., 40., 50., 60.],
            vec![2, 3, 2],
        )
        .unwrap(),
    );
    let (index, shard) = super::checkpoint::tests::f32_bundle(&[
        (IMAGE_BIAS, &[2], &offset),
        (IMAGE_KERNEL, &[2, 2, 2, 2], &biased_kernel),
    ]);
    for (member, bytes) in [
        (super::checkpoint::INDEX, index),
        (super::checkpoint::NUMERIC_SHARD, shard),
    ] {
        std::fs::write(directory.path().join(member), bytes).unwrap();
    }
    for checkpoint in [false, true] {
        std::fs::write(
            directory.path().join("saved_model.pb"),
            spatial_model(&biased_kernel, Some(offset), checkpoint, None),
        )
        .unwrap();
        let net = import("dlnetwork", Some(image_size(3.))).unwrap();
        let Value::Object(network) = net.value() else {
            panic!("typed biased dlnetwork");
        };
        let slots = super::super::parameters::view(network, super::NAME).unwrap();
        let [_, bias] = slots.as_slice() else {
            panic!("prepared filter and bias");
        };
        assert_eq!(bias.key.role, super::super::parameters::ParameterRole::Bias);
        assert!(
            matches!(bias.value, Some(Value::Tensor(bias)) if bias.shape() == [1, 1, 2] && bias.as_f32_slice() == Some(offset.as_slice()))
        );
        let output = block_on(call_builtin_async(
            "predict",
            &[net.value().clone(), biased_image.clone()],
        ))
        .unwrap();
        let Value::Tensor(output) = output.value() else {
            panic!("biased spatial prediction");
        };
        // The first filter's interior dot cancels to zero. Adding one
        // before accumulating 2^24 and -2^24 instead loses the unit.
        assert_eq!(
            output.as_f32_slice().unwrap(),
            [1., 1., 1., 1., big, big, 7., 17., 27., 37., 47., 57.]
        );
    }

    // R2026a importTensorFlowNetwork maps MaxPool to maxPooling2dLayer.
    // The ReLU planes above pooled by 2x2 windows with strides [1 2]: SAME
    // pads one row at the bottom and one column at the right.
    for (padding, shape, expected) in [
        (
            "SAME",
            [2, 2, 2],
            &[64., 64., 6., 6., 36., 36., 54., 54.][..],
        ),
        ("VALID", [1, 1, 2], &[64., 36.][..]),
    ] {
        std::fs::write(
            directory.path().join("saved_model.pb"),
            spatial_model(&hwio, None, false, Some(SpatialTail::MaxPool(padding))),
        )
        .unwrap();
        let net = import("dlnetwork", Some(image_size(3.))).unwrap();
        let Value::Object(network) = net.value() else {
            panic!("typed max-pooled dlnetwork");
        };
        let Some(Value::ObjectArray(layers)) = network.property("Layers") else {
            panic!("typed layer column");
        };
        let Some(Value::Object(pool)) = layers.data().last() else {
            panic!("typed max pooling layer");
        };
        assert!(pool.class_name().is(K::MaxPooling2D.class()));
        let pooled = predict(net.value());
        let Value::Tensor(pooled) = pooled.value() else {
            panic!("max-pooled image tensor");
        };
        assert_eq!(pooled.shape(), shape);
        assert_eq!(pooled.as_f32_slice(), Some(expected));
    }

    for (padding, shape, expected) in [
        (
            "SAME",
            [2, 2, 2],
            &[43., 53., 3., 6., 22.5, 27., 49.5, 54.][..],
        ),
        ("VALID", [1, 1, 2], &[43., 22.5][..]),
    ] {
        std::fs::write(
            directory.path().join("saved_model.pb"),
            spatial_model(&hwio, None, false, Some(SpatialTail::Pool(padding))),
        )
        .unwrap();
        let net = import("dlnetwork", Some(image_size(3.))).unwrap();
        let Value::Object(network) = net.value() else {
            panic!("typed pooled dlnetwork");
        };
        let Some(Value::ObjectArray(layers)) = network.property("Layers") else {
            panic!("typed layer column");
        };
        let assert_mean_padding = |pool: &ObjectInstance| {
            assert!(pool.class_name().is(K::AveragePooling2D.class()));
            assert_eq!(
                pool.property("PaddingValue"),
                Some(&Value::CharArray(CharArray::new_row("mean")))
            );
            assert!(pool.property("_WindowPolicy").is_none());
        };
        let Some(Value::Object(pool)) = layers.data().last() else {
            panic!("typed average pooling layer");
        };
        assert_mean_padding(pool);
        let pooled = predict(net.value());
        let Value::Tensor(pooled) = pooled.value() else {
            panic!("pooled image tensor");
        };
        assert_eq!(pooled.shape(), shape);
        // SAME's edge windows divide by the number of live samples, with
        // one contributor at the lower-right corner; VALID omits them.
        assert_eq!(pooled.as_f32_slice(), Some(expected));

        if padding == "SAME" {
            let mut old = network.clone();
            let mut old_layers = layers.data().to_vec();
            let Some(Value::Object(pool)) = old_layers.last_mut() else {
                panic!("typed old average pooling layer");
            };
            pool.replace_dl_property("PaddingValue", Value::Num(0.0))
                .unwrap();
            pool.replace_dl_property(
                "_WindowPolicy",
                Value::CharArray(CharArray::new_row("full-exclude-padding")),
            )
            .unwrap();
            let old_layers =
                super::super::layer_collection::layer_vector(None, &old_layers, super::NAME)
                    .unwrap();
            old.replace_dl_property("Layers", old_layers.value().clone())
                .unwrap();
            let old = Value::Object(old);
            for (value, filename) in [
                (net.value(), "mean-pool.mat"),
                (&old, "legacy-mean-pool.mat"),
            ] {
                let (reader, read) = super::super::persistence::fresh_mat_roundtrip(
                    value,
                    &directory.path().join(filename),
                );
                let read = read.expect("new or legacy average pooling MAT restore");
                let Value::Struct(fields) = read.value() else {
                    panic!("MAT variables");
                };
                let value = fields.fields.get("network").unwrap();
                let Value::Object(network) = value else {
                    panic!("restored typed network");
                };
                let Some(Value::ObjectArray(layers)) = network.property("Layers") else {
                    panic!("restored layer column");
                };
                let Some(Value::Object(pool)) = layers.data().last() else {
                    panic!("restored average pooling");
                };
                assert_mean_padding(pool);
                let result = block_on(call_builtin_async_in_context(
                    &reader,
                    "predict",
                    &[value.clone(), image.clone()],
                ))
                .unwrap();
                assert_eq!(result.value(), &Value::Tensor(pooled.clone()));
            }
        }
    }

    let model_path = directory.path().join("saved_model.pb");
    std::fs::write(
        &model_path,
        spatial_model(&hwio, None, false, Some(SpatialTail::Softmax)),
    )
    .unwrap();
    let softmax = import("dlnetwork", Some(image_size(3.))).unwrap();
    let Value::Object(network) = softmax.value() else {
        panic!("typed spatial probabilities network");
    };
    let Some(Value::ObjectArray(layers)) = network.property("Layers") else {
        panic!("typed layer column");
    };
    assert!(
        matches!(layers.data().last(), Some(Value::Object(layer)) if layer.class_name().is(K::Softmax.class()))
    );
    let image_words = [1., 2., 3., 4., 5., 6., 10., 20., 30., 40., 50., 60.];
    let mut logits_input = image_words.map(|value| value * 16.).to_vec();
    logits_input.extend(image_words.map(|value| value * 0.125));
    logits_input[12] = f32::NAN;
    let image_batch = Value::Tensor(Tensor::from_f32(logits_input, vec![2, 3, 2, 2]).unwrap());
    let probabilities = block_on(call_builtin_async(
        "predict",
        &[softmax.value().clone(), image_batch],
    ))
    .unwrap();
    let Value::Tensor(probabilities) = probabilities.value() else {
        panic!("SSCB probabilities");
    };
    assert_eq!(probabilities.shape(), [2, 3, 2, 2]);
    let words = probabilities.as_f32_slice().unwrap();
    // Conv/ReLU logits from the two independently verified channel planes.
    // The first observation needs a stable exponential; the second has one
    // NaN corner that must not contaminate the other pixels or observation.
    for (batch, scale) in [16.0f32, 0.125].into_iter().enumerate() {
        for (pixel, (left, right)) in [27., 42., 39., 64., 0., 6.]
            .into_iter()
            .zip([9., 18., 27., 36., 45., 54.])
            .enumerate()
        {
            let base = batch * 12 + pixel;
            let actual = [words[base], words[base + 6]];
            if batch == 1 && pixel == 0 {
                assert!(actual.into_iter().all(f32::is_nan));
            } else {
                let expected = (1f32 + ((right - left) * scale).exp()).recip();
                assert!((actual[0] - expected).abs() < 1e-6);
                assert!((actual[1] - (1. - expected)).abs() < 1e-6);
            }
        }
    }
    // The rank-four, channels-last Keras BaseConv path emits Conv2D,
    // direct BiasAdd, and no activation for a linear image head. Use the
    // existing saver graph to bind the two captured source parameters.
    let offset = [1., -15.];
    let (index, shard) = super::checkpoint::tests::f32_bundle(&[
        (IMAGE_BIAS, &[2], &offset),
        (IMAGE_KERNEL, &[2, 2, 2, 2], &hwio),
    ]);
    for (member, bytes) in [
        (
            "saved_model.pb",
            spatial_model(&hwio, Some(offset), true, Some(SpatialTail::Linear)),
        ),
        (super::checkpoint::INDEX, index),
        (super::checkpoint::NUMERIC_SHARD, shard),
    ] {
        std::fs::write(directory.path().join(member), bytes).unwrap();
    }
    let spatial_regression = block_on(call_builtin_async(
        super::NAME,
        &[
            folder.clone(),
            Value::string("OutputLayerType"),
            Value::string("regression"),
            Value::string("Verbose"),
            Value::Bool(false),
        ],
    ))
    .unwrap();
    let inputs = image_words
        .into_iter()
        .chain(image_words.map(|word| -word))
        .collect::<Vec<_>>();
    let images = Value::Tensor(Tensor::from_f32(inputs, vec![2, 3, 2, 2]).unwrap());
    let expected = [
        28., 43., 40., 65., -42., 7., -6., 3., 12., 21., 30., 39., -26., -41., -38., -63., 44.,
        -5., -24., -33., -42., -51., -60., -69.,
    ];
    let verify_regression = |runtime: Option<&crate::context::RuntimeContext>, value: &Value| {
        let Value::Object(network) = value else {
            panic!("typed spatial regression DAGNetwork");
        };
        assert!(network.class_name().is(runmat_types::standard::DAG_NETWORK));
        assert_eq!(network.property("Initialized"), Some(&Value::Bool(true)));
        let Some(Value::ObjectArray(layers)) = network.property("Layers") else {
            panic!("typed layer column");
        };
        let [Value::Object(_), Value::Object(conv), Value::Object(output)] = layers.data() else {
            panic!("image, linear convolution and regression");
        };
        assert!(conv.class_name().is(K::Convolution2D.class()));
        assert!(output.class_name().is(K::RegressionOutput.class()));
        let args = [value.clone(), images.clone()];
        let prediction = match runtime {
            Some(runtime) => block_on(call_builtin_async_in_context(runtime, "predict", &args)),
            None => block_on(call_builtin_async("predict", &args)),
        }
        .unwrap();
        let Value::Tensor(response) = prediction.value() else {
            panic!("numeric spatial responses");
        };
        assert_eq!(response.shape(), [2, 3, 2, 2]);
        assert_eq!(response.as_f32_slice(), Some(expected.as_slice()));
    };
    verify_regression(None, spatial_regression.value());
    let (reader, loaded) = super::super::persistence::fresh_mat_roundtrip(
        spatial_regression.value(),
        &directory.path().join("image-regression.mat"),
    );
    let loaded = loaded.expect("fresh-runtime spatial regression MAT restore");
    let Value::Struct(fields) = loaded.value() else {
        panic!("MAT variables");
    };
    verify_regression(Some(&reader), fields.fields.get("network").unwrap());

    let write_classifier = |batch, int64_content| {
        std::fs::write(
            &model_path,
            spatial_model(
                &hwio,
                None,
                false,
                Some(SpatialTail::Classifier {
                    batch,
                    int64_content,
                }),
            ),
        )
        .unwrap();
    };
    write_classifier(1, false);
    let error = import("dlnetwork", None).unwrap_err();
    assert!(error
        .message()
        .contains("image Reshape must preserve batch"));

    let images = Value::Tensor(
        Tensor::from_f32(
            [
                1., 2., 3., 4., 5., 6., 10., 20., 30., 40., 50., 60., 0., 0., 0., 0., 0., 0., 10.,
                20., 30., 40., 50., 60.,
            ]
            .to_vec(),
            vec![2, 3, 2, 2],
        )
        .unwrap(),
    );
    let sigmoid = |delta: f32| 1. / (1. + (-delta).exp());
    let [first, second] = [sigmoid(3.), sigmoid(-5.)];
    let verify_scores = |scores: &Tensor, expected: [f32; 4]| {
        assert_eq!(scores.shape(), [2, 2]);
        for (&actual, expected) in scores.as_f32_slice().unwrap().iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
        }
    };

    write_classifier(-1, false);
    let dl = import("dlnetwork", None).unwrap();
    let prediction = block_on(call_builtin_async(
        "predict",
        &[dl.value().clone(), images.clone()],
    ))
    .unwrap();
    let Value::Tensor(prediction) = prediction.value() else {
        panic!("CB predictions");
    };
    // These weights select the adjacent channels of the same H/W
    // coordinate. Column-major HWC or row-major CHW gives different logits.
    verify_scores(prediction, [first, 1. - first, second, 1. - second]);

    write_classifier(-1, true);
    let dag = block_on(call_builtin_async(
        super::NAME,
        &[
            folder,
            Value::string("OutputLayerType"),
            Value::string("classification"),
            Value::string("Classes"),
            Value::StringArray(
                StringArray::new(vec!["left".to_owned(), "right".to_owned()], vec![1, 2]).unwrap(),
            ),
            Value::string("Verbose"),
            Value::Bool(false),
        ],
    ))
    .unwrap();
    let Value::Object(network) = dag.value() else {
        panic!("typed DAGNetwork");
    };
    assert!(network.class_name().is(runmat_types::standard::DAG_NETWORK));
    let Some(Value::ObjectArray(layers)) = network.property("Layers") else {
        panic!("typed Layer column");
    };
    assert!(
        matches!(&layers.data()[3], Value::Object(flatten) if flatten.class_name().is(K::KerasFlattenCStyle.class()))
    );
    assert!(
        matches!(layers.data().last(), Some(Value::Object(layer)) if layer.class_name().is(K::ClassificationOutput.class()))
    );
    let result = block_on(call_builtin_async_with_outputs(
        "classify",
        &[dag.value().clone(), images],
        2,
    ))
    .unwrap();
    let Value::OutputList(outputs) = result.value() else {
        panic!("legacy classify outputs");
    };
    let [Value::Object(labels), Value::Tensor(scores)] = outputs.as_slice() else {
        panic!("categorical labels and native scores");
    };
    assert_eq!(
        categorical_observation_labels(labels).unwrap(),
        [Some("left".into()), Some("right".into())]
    );
    verify_scores(scores, [first, second, 1. - first, 1. - second]);
}

fn conv_1x1(name: &str, input: &str, kernel: &str) -> Vec<u8> {
    let mut conv = node(name, "Conv2D", &[input, kernel]);
    attr_dtype(&mut conv, "T");
    let mut list = Vec::new();
    bytes(&mut list, 3, [1; 4]);
    let mut attr = Vec::new();
    bytes(&mut attr, 1, list);
    map(&mut conv, 5, "strides", attr);
    let mut attr = Vec::new();
    bytes(&mut attr, 2, "VALID");
    map(&mut conv, 5, "padding", attr);
    conv
}

/// A two-branch NHWC graph: conv+bias+relu and conv+relu branches read the
/// same input, ConcatV2 joins them on channels, then Reshape, MatMul and
/// Softmax. `axis` is the ConcatV2 axis word.
fn branched_model(axis: i32) -> Vec<u8> {
    let dims = [-1, 2, 2, 1];
    let mut graph = Vec::new();
    let mut library = Vec::new();
    bytes(&mut graph, 1, placeholder("image", 1, &dims));
    bytes(
        &mut graph,
        1,
        call("PartitionedCall", "image", "branched_inference"),
    );
    let mut add = node(
        "bias_a",
        "BiasAdd",
        &["conv_a:output:0", "offset_a:output:0"],
    );
    attr_dtype(&mut add, "T");
    let mut axis_node = node("axis", "Const", &[]);
    typed_attr(&mut axis_node, "dtype", 3);
    let mut words = Vec::new();
    integer(&mut words, 1, 3);
    shape(&mut words, 2, &[]);
    integer(&mut words, 7, axis as i64 as u64);
    let mut attr = Vec::new();
    bytes(&mut attr, 8, words);
    map(&mut axis_node, 5, "value", attr);
    let mut concat = node(
        "concat",
        "ConcatV2",
        &[
            "relu_a:activations:0",
            "relu_b:activations:0",
            "axis:output:0",
        ],
    );
    attr_dtype(&mut concat, "T");
    typed_attr(&mut concat, "Tidx", 3);
    let mut count = Vec::new();
    integer(&mut count, 3, 2);
    map(&mut concat, 5, "N", count);
    let mut size = node("flatten/shape", "Const", &[]);
    typed_attr(&mut size, "dtype", 3);
    let mut words = Vec::new();
    integer(&mut words, 1, 3);
    shape(&mut words, 2, &[2]);
    integer(&mut words, 7, u64::MAX);
    integer(&mut words, 7, 8);
    let mut attr = Vec::new();
    bytes(&mut attr, 8, words);
    map(&mut size, 5, "value", attr);
    let mut reshape = node(
        "flatten/Reshape",
        "Reshape",
        &["concat:output:0", "flatten/shape:output:0"],
    );
    attr_dtype(&mut reshape, "T");
    typed_attr(&mut reshape, "Tshape", 3);
    // Feature f of the C-order flatten is channel f % 2: score 1 sums the
    // first branch and score 2 the second.
    let mut head = [0.; 16];
    for feature in 0..8 {
        head[feature * 2 + feature % 2] = 1.;
    }
    let mut dense = node(
        "head",
        "MatMul",
        &["flatten/Reshape:output:0", "head_kernel:output:0"],
    );
    attr_dtype(&mut dense, "T");
    let nodes = vec![
        constant("kernel_a", &[1, 1, 1, 1], &[2.], false),
        conv_1x1("conv_a", "x", "kernel_a:output:0"),
        constant("offset_a", &[1], &[1.], false),
        add,
        unary("relu_a", "Relu", "bias_a:output:0"),
        constant("kernel_b", &[1, 1, 1, 1], &[-1.], false),
        conv_1x1("conv_b", "x", "kernel_b:output:0"),
        unary("relu_b", "Relu", "conv_b:output:0"),
        axis_node,
        concat,
        size,
        reshape,
        constant("head_kernel", &[8, 2], &head, false),
        dense,
        unary("probabilities", "Softmax", "head:product:0"),
    ];
    bytes(
        &mut library,
        1,
        function(
            "branched_inference",
            "output",
            "probabilities:softmax:0",
            &nodes,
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
    map(
        &mut signature,
        1,
        "image",
        shaped_endpoint("image:0", &dims),
    );
    map(
        &mut signature,
        2,
        "output",
        shaped_endpoint("PartitionedCall:0", &[-1, 2]),
    );
    bytes(&mut signature, 3, "tensorflow/serving/predict");
    map(&mut meta, 5, "serving_default", signature);
    let mut model = Vec::new();
    integer(&mut model, 1, 1);
    bytes(&mut model, 2, meta);
    model
}

/// Branched graphs: two consumers of the input, a BiasAdd folded into one
/// branch, and ConcatV2 on NHWC channels published as
/// depthConcatenationLayer with named connections.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn tensor_flow_saved_model_imports_branched_concat_graph() {
    use crate::dispatcher::call_builtin_async;
    use futures::executor::block_on;
    use runmat_builtins::DeepLearningLayerKind as K;
    use runmat_value::{Tensor, Value};

    let _provider = runmat_filesystem::provider_override_lock();
    let import = |axis: i32, target: &str| {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("saved_model.pb"),
            branched_model(axis),
        )
        .unwrap();
        let folder = Value::string(directory.path().to_string_lossy().into_owned());
        block_on(call_builtin_async(
            super::NAME,
            &[
                folder,
                Value::string("TargetNetwork"),
                Value::string(target),
                Value::string("OutputLayerType"),
                Value::string("classification"),
                Value::string("Verbose"),
                Value::Bool(false),
            ],
        ))
    };
    let error = import(1, "dlnetwork").unwrap_err();
    assert!(
        error.message().contains("channel axis"),
        "{}",
        error.message()
    );
    // x = [1 -2; 3 -4]: branch 1 relu(2x+1) sums to 10, branch 2 relu(-x) to 6.
    let image = Value::Tensor(Tensor::from_f32(vec![1., 3., -2., -4.], vec![2, 2, 1]).unwrap());
    let expected = [
        1. / (1. + (-4f64).exp()),
        (-4f64).exp() / (1. + (-4f64).exp()),
    ];
    for (axis, target) in [(3, "dlnetwork"), (-1, "dagnetwork")] {
        let net = import(axis, target).unwrap();
        let Value::Object(network) = net.value() else {
            panic!("typed network");
        };
        let Some(Value::ObjectArray(layers)) = network.property("Layers") else {
            panic!("typed layer column");
        };
        let concat = layers
            .data()
            .iter()
            .position(|layer| {
                matches!(layer, Value::Object(layer)
                    if layer.class_name().is(K::DepthConcatenation.class()))
            })
            .expect("depth concatenation layer");
        assert_eq!(concat, 5);
        assert_eq!(
            layers.data().len(),
            if target == "dlnetwork" { 9 } else { 10 }
        );
        let output = block_on(call_builtin_async(
            "predict",
            &[net.value().clone(), image.clone()],
        ))
        .unwrap();
        let Value::Tensor(scores) = output.value() else {
            panic!("typed scores");
        };
        let scores = scores
            .as_f32_slice()
            .map(|values| values.iter().map(|&v| f64::from(v)).collect::<Vec<_>>())
            .or_else(|| scores.as_f64_slice().map(<[f64]>::to_vec))
            .expect("real scores");
        assert_eq!(scores.len(), 2, "{target}");
        for (score, expected) in scores.iter().zip(expected) {
            assert!((score - expected).abs() < 1e-5, "{target}: {scores:?}");
        }
    }
}
