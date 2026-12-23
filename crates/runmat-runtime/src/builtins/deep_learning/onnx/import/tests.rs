use super::*;
use futures::executor::block_on;

#[test]
fn imports_matmul_with_broadcast_bias_and_channel_normalization() {
    let node = |name, op, inputs, output, attributes| read::Node {
        name,
        op,
        inputs,
        outputs: vec![output],
        attributes,
    };
    let data = |dims, data| read::Initializer {
        dims,
        data: NumericStorage::F32(data),
    };
    let info = |name| read::ValueInfo {
        name,
        dtype: 1,
        dims: vec![None, Some(2)],
    };
    let bias = [0x0a, 1, 2, 0x10, 1, 0x4a, 8, 0, 0, 128, 63, 0, 0, 0, 0];
    let mut graph = read::Graph {
        opset: 17,
        nodes: vec![
            node(
                "multiply",
                "MatMul",
                vec!["x", "weights"],
                "product",
                BTreeMap::new(),
            ),
            node(
                "constant",
                "Constant",
                vec![],
                "bias",
                BTreeMap::from([("value", read::Attribute::Tensor(&bias))]),
            ),
            node(
                "add",
                "Add",
                vec!["bias", "product"],
                "shifted",
                BTreeMap::new(),
            ),
            node(
                "normalize",
                "LayerNormalization",
                vec!["shifted", "scale"],
                "y",
                BTreeMap::from([("epsilon", read::Attribute::Number(1.75))]),
            ),
        ],
        initializers: BTreeMap::from([
            ("weights", data(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0])),
            ("scale", data(vec![1, 2], vec![2.0, 4.0])),
        ]),
        inputs: vec![info("x")],
        outputs: vec![info("y")],
    };
    let options = Options {
        target: Target::Dl,
        ..Options::default()
    };
    let plan = admit_graph(&graph, &options, ResultKind::Network, "test").unwrap();
    assert_eq!(plan.len(), 3, "MatMul and its bias become one dense layer");
    let network = publish(
        plan,
        BTreeMap::new(),
        ResultKind::Network,
        Target::Dl,
        None,
        "test",
    )
    .unwrap();
    let Value::Object(net) = network.value() else {
        panic!("a canonical network")
    };
    let result = block_on(model::predict_deep_learning_object(
        net.clone(),
        Value::Tensor(Tensor::from_f32(vec![2.0, 0.0], vec![1, 2]).unwrap()),
        vec![],
    ))
    .unwrap();
    let Value::Tensor(result) = &result[0] else {
        panic!("a numeric prediction")
    };
    let actual = result.as_f32_slice().expect("single-precision prediction");
    let expected = [1.5_f32, -3.0];
    assert_eq!(actual.len(), expected.len());
    // [3, 0] has mean 1.5 and population variance 2.25. Adding epsilon
    // gives variance 4 before reciprocal sqrt. Backend f32 approximations
    // can differ in the last bits; the graph must still match the oracle.
    for (&got, want) in actual.iter().zip(expected) {
        assert!(
            (got - want).abs() <= f32::EPSILON * want.abs(),
            "expected {want}, got {got}"
        );
    }
    graph.nodes.swap(1, 2);
    let error = admit_graph(&graph, &options, ResultKind::Network, "test")
        .err()
        .expect("forward references must fail");
    assert!(error.message().contains("constant initializer 'bias'"));
}
