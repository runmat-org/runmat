use super::entrypoints::{
    adjacency_builtin, bfsearch_builtin, conncomp_builtin, degree_builtin, dfsearch_builtin,
    digraph_builtin, distances_builtin, findedge_builtin as findedge_impl, graph_builtin,
    indegree_builtin, neighbors_builtin, numedges_builtin, numnodes_builtin, outdegree_builtin,
    predecessors_builtin, shortestpath_builtin, successors_builtin, toposort_builtin,
    treelayout_builtin,
};
use super::nearest::nearest_builtin;
use super::parsing::{node_index_from_f64, numeric_vector};
use super::{DIGRAPH_CLASS, GRAPH_CLASS, NUM_NODES_PROPERTY};
use crate::builtins::table::{table_from_columns, table_replace_variables_like, table_variables};
use futures::executor::block_on;
use runmat_value::{IntegerStorage, LogicalArray, ObjectInstance, StringArray, Tensor, Value};

async fn findedge_builtin(
    graph: Value,
    source: Value,
    target: Value,
) -> crate::BuiltinResult<Value> {
    findedge_impl(
        graph,
        crate::builtins::common::test_support::builtin_arguments(vec![source, target]),
    )
    .await
}

trait GraphFixtureEdit {
    fn fixture_set_property(&mut self, name: &str, value: Value) -> Option<Value>;
    fn fixture_property_mut(&mut self, name: &str) -> Option<&mut Value>;
}
impl GraphFixtureEdit for ObjectInstance {
    fn fixture_set_property(&mut self, name: &str, value: Value) -> Option<Value> {
        let context = crate::context::legacy::active();
        let _source = crate::execution::structure::replacement::lease(
            &Value::Object(self.clone()),
            context.as_ref(),
        )
        .expect("fixture source roots");
        let value = crate::execution::structure::replacement::root(value, context.as_ref())
            .expect("fixture replacement roots");
        value
            .with_owned(|value| {
                crate::execution::object::replacement::replace_property(
                    context.as_ref(),
                    self,
                    name,
                    value,
                    |message, source| {
                        crate::context::host_allocation::host_allocation_runtime_error(
                            context.as_ref(),
                            "RunMat:graph:FixtureAllocation",
                            message,
                            source,
                        )
                    },
                    |message| super::graph_error("graph", message),
                )
            })
            .expect("fixture property destination")
    }
    fn fixture_property_mut(&mut self, name: &str) -> Option<&mut Value> {
        let value = self.property(name)?.clone();
        self.fixture_set_property(name, value);
        self.try_property_mut_unique(name)
    }
}

#[test]
fn graph_classes_register_in_each_runtime_context() {
    let first = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    let second = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));

    for runtime in [&first, &second] {
        let _selected = runtime.enter();
        block_on(graph_builtin(
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .expect("graph constructor");
        block_on(digraph_builtin(
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .expect("digraph constructor");
        for identity in [GRAPH_CLASS, DIGRAPH_CLASS] {
            assert!(
                crate::class_registry::issue_builtin_class_in_context(runtime, &identity.into())
                    .is_some(),
                "{identity} must be registered in the selected runtime"
            );
        }
    }
}

fn numeric(data: Vec<f64>, rows: usize, cols: usize) -> Value {
    Value::Tensor(Tensor::new(data, vec![rows, cols]).expect("tensor"))
}

fn int_numeric(storage: IntegerStorage, rows: usize, cols: usize) -> Value {
    let tensor = Tensor::new_integer(storage, vec![rows, cols]).expect("integer tensor");
    Value::Tensor(tensor)
}

async fn weighted_adjacency(graph: Value) -> crate::BuiltinResult<Value> {
    adjacency_builtin(
        graph,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::from("weighted")]),
    )
    .await
}

fn tensor_data(value: Value) -> Vec<f64> {
    match value {
        Value::SparseTensor(t) => t.to_dense().unwrap().materialize_f64(),
        Value::Tensor(t) => t.materialize_f64(),
        Value::Num(n) => vec![n],
        other => panic!("expected numeric value, got {other:?}"),
    }
}

#[test]
fn graph_constructor_builds_edges_nodes_and_adjacency() {
    let graph = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            numeric(vec![1.0, 2.0, 3.0], 3, 1),
            numeric(vec![2.0, 3.0, 1.0], 3, 1),
        ]),
    ))
    .expect("graph");
    assert_eq!(
        block_on(numnodes_builtin(graph.clone())).unwrap(),
        Value::Num(3.0)
    );
    assert_eq!(
        block_on(numedges_builtin(graph.clone())).unwrap(),
        Value::Num(3.0)
    );

    let adjacency = block_on(weighted_adjacency(graph)).expect("adjacency");
    assert_eq!(
        tensor_data(adjacency),
        vec![0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]
    );
}

#[test]
fn logical_adjacency_is_documented_input_in_both_compatibility_modes() {
    let _matlab = crate::compatibility::push_runmat_extensions_enabled(false);
    let undirected = Value::LogicalArray(
        LogicalArray::new(vec![0, 1, 1, 0], vec![2, 2]).expect("logical adjacency"),
    );
    let graph = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![undirected]),
    ))
    .expect("logical graph");
    assert_eq!(
        tensor_data(block_on(weighted_adjacency(graph)).expect("adjacency")),
        vec![0.0, 1.0, 1.0, 0.0],
    );

    let directed = Value::LogicalArray(
        LogicalArray::new(vec![0, 0, 1, 0], vec![2, 2]).expect("logical adjacency"),
    );
    let graph = block_on(digraph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![directed.clone()]),
    ))
    .expect("logical digraph");
    assert_eq!(
        tensor_data(block_on(weighted_adjacency(graph)).expect("adjacency")),
        vec![0.0, 0.0, 1.0, 0.0],
    );
    let lower = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            directed.clone(),
            Value::String("lower".into()),
        ]),
    ))
    .expect("logical lower triangle");
    assert_eq!(block_on(numedges_builtin(lower)).unwrap(), Value::Num(0.0));
    let upper = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            directed.clone(),
            Value::String("upper".into()),
        ]),
    ))
    .expect("logical upper triangle");
    assert_eq!(
        tensor_data(block_on(weighted_adjacency(upper)).expect("adjacency")),
        vec![0.0, 1.0, 1.0, 0.0],
    );
    let error = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            directed,
            Value::String("upper".into()),
            Value::String("extra".into()),
        ]),
    ))
    .expect_err("adjacency accepts at most one option");
    assert_eq!(error.identifier(), Some("RunMat:graph:InvalidArgument"));
}

#[test]
fn traversal_and_component_families_have_concrete_results() {
    let graph = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            numeric(vec![1.0, 2.0, 4.0], 3, 1),
            numeric(vec![2.0, 3.0, 5.0], 3, 1),
        ]),
    ))
    .expect("graph");
    assert_eq!(
        tensor_data(block_on(degree_builtin(graph.clone())).unwrap()),
        vec![1.0, 2.0, 1.0, 1.0, 1.0],
    );
    assert_eq!(
        tensor_data(block_on(conncomp_builtin(graph.clone())).unwrap()),
        vec![1.0, 1.0, 1.0, 2.0, 2.0],
    );
    assert_eq!(
        tensor_data(block_on(neighbors_builtin(graph.clone(), Value::Num(2.0))).unwrap()),
        vec![1.0, 3.0],
    );
    assert_eq!(
        tensor_data(block_on(bfsearch_builtin(graph.clone(), Value::Num(1.0))).unwrap()),
        vec![1.0, 2.0, 3.0],
    );
    assert_eq!(
        tensor_data(block_on(dfsearch_builtin(graph.clone(), Value::Num(1.0))).unwrap()),
        vec![1.0, 2.0, 3.0],
    );
    {
        let _outputs = crate::output_count::push_output_count(Some(2)).unwrap();
        let args = crate::builtins::common::test_support::builtin_arguments(vec![numeric(
            vec![2., 1., 2.],
            1,
            3,
        )]);
        let Value::OutputList(values) = block_on(findedge_impl(graph.clone(), args)).unwrap()
        else {
            panic!("missing endpoints")
        };
        assert_eq!(tensor_data(values[0].clone()), vec![2., 1., 2.]);
        assert_eq!(tensor_data(values[1].clone()), vec![3., 2., 3.]);
    }
    assert_eq!(
        block_on(findedge_builtin(
            graph.clone(),
            Value::Num(2.0),
            Value::Num(3.0)
        ))
        .unwrap(),
        Value::Num(2.0),
    );
    assert_eq!(
        block_on(findedge_builtin(graph, Value::Num(1.0), Value::Num(5.0))).unwrap(),
        Value::Num(0.0),
    );
}

#[test]
fn undirected_self_loop_counts_twice_across_degree_queries() {
    let graph = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(1.0),
            Value::Num(1.0),
        ]),
    ))
    .expect("self-loop graph");
    for result in [
        block_on(degree_builtin(graph.clone())),
        block_on(indegree_builtin(graph.clone())),
        block_on(outdegree_builtin(graph)),
    ] {
        assert_eq!(tensor_data(result.expect("degree")), vec![2.0]);
    }
}

#[test]
fn graph_constructor_accepts_typed_integer_node_vectors() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let graph = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            int_numeric(IntegerStorage::I16(vec![1, 2, 3]), 3, 1),
            int_numeric(IntegerStorage::U16(vec![2, 3, 1]), 3, 1),
            int_numeric(IntegerStorage::U8(vec![1, 2, 3]), 3, 1),
        ]),
    ))
    .expect("graph");
    assert_eq!(
        block_on(numnodes_builtin(graph.clone())).unwrap(),
        Value::Num(3.0)
    );
    assert_eq!(
        tensor_data(block_on(weighted_adjacency(graph)).unwrap()),
        vec![0.0, 1.0, 3.0, 1.0, 0.0, 2.0, 3.0, 2.0, 0.0]
    );
}

#[test]
fn graph_adjacency_reads_typed_integer_storage_exactly() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let graph = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![int_numeric(
            IntegerStorage::I16(vec![0, 2, 0, 0, 0, 3, 4, 0, 0]),
            3,
            3,
        )]),
    ))
    .expect("graph from adjacency");

    assert_eq!(
        tensor_data(block_on(weighted_adjacency(graph)).unwrap()),
        vec![0.0, 2.0, 4.0, 2.0, 0.0, 3.0, 4.0, 3.0, 0.0]
    );
}

#[test]
fn digraph_adjacency_reads_typed_integer_storage_exactly() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let graph = block_on(digraph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![int_numeric(
            IntegerStorage::I16(vec![0, 2, 0, 0, 0, 3, 4, 0, 0]),
            3,
            3,
        )]),
    ))
    .expect("digraph from adjacency");

    assert_eq!(
        tensor_data(block_on(weighted_adjacency(graph)).unwrap()),
        vec![0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0]
    );
}

#[test]
fn graph_adjacency_triangle_modes_read_typed_integer_storage_exactly() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let upper = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            int_numeric(IntegerStorage::I16(vec![0, 9, 0, 2, 0, 8, 4, 3, 0]), 3, 3),
            Value::String("upper".into()),
        ]),
    ))
    .expect("upper graph");
    assert_eq!(
        tensor_data(block_on(weighted_adjacency(upper)).unwrap()),
        vec![0.0, 2.0, 4.0, 2.0, 0.0, 3.0, 4.0, 3.0, 0.0]
    );

    let lower = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            int_numeric(IntegerStorage::I16(vec![0, 2, 4, 9, 0, 3, 0, 8, 0]), 3, 3),
            Value::String("lower".into()),
        ]),
    ))
    .expect("lower graph");
    assert_eq!(
        tensor_data(block_on(weighted_adjacency(lower)).unwrap()),
        vec![0.0, 2.0, 4.0, 2.0, 0.0, 3.0, 4.0, 3.0, 0.0]
    );
}

#[test]
fn integer_graph_data_forms_are_gated_but_node_indices_remain_structural() {
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let endpoints = vec![
        int_numeric(IntegerStorage::I16(vec![1]), 1, 1),
        int_numeric(IntegerStorage::U16(vec![2]), 1, 1),
    ];
    let graph = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(endpoints.clone()),
    ))
    .expect("integer node pairs remain structural");
    assert_eq!(
        tensor_data(
            block_on(neighbors_builtin(
                graph.clone(),
                int_numeric(IntegerStorage::I64(vec![1]), 1, 1),
            ))
            .expect("integer node selector")
        ),
        vec![2.0],
    );
    assert!(block_on(neighbors_builtin(
        graph,
        int_numeric(IntegerStorage::U64(vec![(1_u64 << 53) + 1]), 1, 1),
    ))
    .is_err());
    let typed_adjacency = int_numeric(IntegerStorage::U16(vec![0, 2, 2, 0]), 2, 2);
    let error = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![typed_adjacency.clone()]),
    ))
    .expect_err("typed adjacency requires RunMat mode");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:GraphIntegerAdjacencyExtension")
    );
    let error = block_on(digraph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![typed_adjacency.clone()]),
    ))
    .expect_err("typed digraph adjacency requires RunMat mode");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:DigraphIntegerAdjacencyExtension")
    );
    let weighted = [
        endpoints,
        vec![int_numeric(IntegerStorage::U64(vec![2]), 1, 1)],
    ]
    .concat();
    let error = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(weighted.clone()),
    ))
    .expect_err("typed edge weight requires RunMat mode");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:GraphIntegerWeightsExtension")
    );
    let error = block_on(digraph_builtin(
        crate::builtins::common::test_support::builtin_arguments(weighted.clone()),
    ))
    .expect_err("typed directed edge weight requires RunMat mode");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:DigraphIntegerWeightsExtension")
    );
    drop(_strict);

    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    assert!(block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![typed_adjacency])
    ))
    .is_ok());
    assert!(block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(weighted)
    ))
    .is_ok());
}

#[test]
fn resident_integer_adjacency_gate_precedes_owner_download() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let matrix = Tensor::new_integer(IntegerStorage::U16(vec![0, 1, 1, 0]), vec![2, 2])
            .expect("typed adjacency");
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &matrix)
            .expect("resident adjacency");
        provider.reset_telemetry();
        let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = block_on(graph_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![Value::GpuTensor(
                resident.clone(),
            )]),
        ))
        .expect_err("compatibility gate");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:GraphIntegerAdjacencyExtension")
        );
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        drop(_strict);

        let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
        let graph = block_on(graph_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![Value::GpuTensor(
                resident,
            )]),
        ))
        .expect("RunMat integer adjacency");
        assert_eq!(
            tensor_data(block_on(weighted_adjacency(graph)).expect("adjacency")),
            vec![0.0, 1.0, 1.0, 0.0]
        );
        assert!(provider.telemetry_snapshot().download_bytes > 0);
    });
}

#[test]
fn resident_integer_edge_weight_gate_precedes_owner_download() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let weight = Tensor::new_integer(IntegerStorage::U64(vec![1_u64 << 63]), vec![1, 1])
            .expect("typed weight");
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &weight)
            .expect("resident weight");
        let endpoints = vec![numeric(vec![1.0], 1, 1), numeric(vec![2.0], 1, 1)];
        provider.reset_telemetry();
        let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = block_on(graph_builtin(
            crate::builtins::common::test_support::builtin_arguments(
                [endpoints.clone(), vec![Value::GpuTensor(resident.clone())]].concat(),
            ),
        ))
        .expect_err("compatibility gate");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:GraphIntegerWeightsExtension")
        );
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        drop(_strict);

        let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
        let graph = block_on(graph_builtin(
            crate::builtins::common::test_support::builtin_arguments(
                [endpoints, vec![Value::GpuTensor(resident)]].concat(),
            ),
        ))
        .expect("RunMat integer weight");
        assert_eq!(
            tensor_data(block_on(weighted_adjacency(graph)).expect("adjacency")),
            vec![0.0, (1_u64 << 63) as f64, (1_u64 << 63) as f64, 0.0]
        );
        assert!(provider.telemetry_snapshot().download_bytes > 0);
    });
}

#[test]
fn digraph_preserves_direction_for_neighbors_and_degree() {
    let graph = block_on(digraph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            numeric(vec![1.0, 1.0, 2.0], 3, 1),
            numeric(vec![2.0, 3.0, 3.0], 3, 1),
        ]),
    ))
    .expect("digraph");
    use super::entrypoints::{
        findnode_builtin, inedges_builtin, laplacian_builtin, outedges_builtin,
    };
    assert_eq!(
        tensor_data(
            block_on(findnode_builtin(
                graph.clone(),
                numeric(vec![3., 4., 1.], 1, 3)
            ))
            .unwrap()
        ),
        vec![3., 0., 1.]
    );
    assert_eq!(
        tensor_data(block_on(inedges_builtin(graph.clone(), Value::Num(3.))).unwrap()),
        vec![2., 3.]
    );
    assert_eq!(
        tensor_data(block_on(outedges_builtin(graph.clone(), Value::Num(1.))).unwrap()),
        vec![1., 2.]
    );
    assert!(block_on(laplacian_builtin(graph.clone())).is_err());
    assert_eq!(
        tensor_data(block_on(outdegree_builtin(graph.clone())).unwrap()),
        vec![2.0, 1.0, 0.0]
    );
    assert_eq!(
        tensor_data(block_on(indegree_builtin(graph.clone())).unwrap()),
        vec![0.0, 1.0, 2.0]
    );
    assert_eq!(
        tensor_data(block_on(successors_builtin(graph.clone(), Value::Num(1.0))).unwrap()),
        vec![2.0, 3.0]
    );
    assert_eq!(
        tensor_data(block_on(predecessors_builtin(graph, Value::Num(3.0))).unwrap()),
        vec![1.0, 2.0]
    );
}

#[test]
fn named_graph_returns_named_paths() {
    let names = Value::StringArray(
        StringArray::new(vec!["a".into(), "b".into(), "c".into()], vec![3, 1]).expect("names"),
    );
    let graph = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            numeric(vec![1.0, 2.0], 2, 1),
            numeric(vec![2.0, 3.0], 2, 1),
            numeric(vec![2.0, 1.0], 2, 1),
            names,
        ]),
    ))
    .expect("graph");
    let path = block_on(shortestpath_builtin(
        graph,
        Value::CharArray(runmat_value::CharArray::new_row("a")),
        Value::CharArray(runmat_value::CharArray::new_row("c")),
    ))
    .expect("path");
    let Value::StringArray(path) = path else {
        panic!("expected named path");
    };
    assert_eq!(path.data(), vec!["a", "b", "c"]);
}

#[test]
fn adjacency_constructor_and_distances_use_weights() {
    let graph = block_on(digraph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![numeric(
            vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 10.0, 1.0, 0.0],
            3,
            3,
        )]),
    ))
    .expect("digraph");
    let distances = block_on(distances_builtin(
        graph,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(1.0),
            Value::Num(3.0),
        ]),
    ))
    .expect("distances");
    assert_eq!(distances, Value::Num(3.0));
}

#[test]
fn edge_endnodes_table_accepts_typed_integer_matrix() {
    let endnodes = int_numeric(IntegerStorage::U16(vec![1, 2, 2, 3]), 2, 2);
    let edges =
        table_from_columns(vec!["EndNodes".to_string()], vec![endnodes]).expect("edges table");
    let nodes = table_from_columns(
        vec!["Index".to_string()],
        vec![numeric(vec![1.0, 2.0, 3.0], 3, 1)],
    )
    .expect("nodes table");
    let mut graph = ObjectInstance::new(GRAPH_CLASS.to_string());
    graph.fixture_set_property(NUM_NODES_PROPERTY, Value::Num(3.0));
    graph.fixture_set_property("Edges", edges);
    graph.fixture_set_property("Nodes", nodes);
    let graph = Value::Object(graph);
    assert_eq!(
        tensor_data(block_on(weighted_adjacency(graph)).unwrap()),
        vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    );
}

#[test]
fn undirected_adjacency_constructor_accepts_lower_triangle() {
    let graph = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![numeric(
            vec![0.0, 5.0, 0.0, 0.0],
            2,
            2,
        )]),
    ))
    .expect("graph");
    assert_eq!(
        block_on(numedges_builtin(graph.clone())).unwrap(),
        Value::Num(1.0)
    );
    assert_eq!(
        tensor_data(block_on(weighted_adjacency(graph)).unwrap()),
        vec![0.0, 5.0, 5.0, 0.0]
    );
}

#[test]
fn undirected_asymmetric_adjacency_uses_upper_then_lower_fallback() {
    let graph = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![numeric(
            vec![0.0, 5.0, 7.0, 0.0],
            2,
            2,
        )]),
    ))
    .expect("asymmetric graph");
    assert_eq!(
        tensor_data(block_on(weighted_adjacency(graph)).expect("adjacency")),
        vec![0.0, 7.0, 7.0, 0.0]
    );

    let fallback = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![numeric(
            vec![0.0, 5.0, 0.0, 0.0],
            2,
            2,
        )]),
    ))
    .expect("lower fallback");
    assert_eq!(
        tensor_data(block_on(weighted_adjacency(fallback)).expect("adjacency")),
        vec![0.0, 5.0, 5.0, 0.0]
    );
}

#[test]
fn adjacency_collapses_parallel_edges_and_rejects_ambiguous_weights() {
    let graph = block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            numeric(vec![1.0, 1.0], 2, 1),
            numeric(vec![2.0, 2.0], 2, 1),
            numeric(vec![2.0, 3.0], 2, 1),
        ]),
    ))
    .expect("parallel weighted edges");
    assert_eq!(
        block_on(numedges_builtin(graph.clone())).unwrap(),
        Value::Num(2.0)
    );
    assert!(block_on(weighted_adjacency(graph.clone())).is_err());
    let result = block_on(adjacency_builtin(
        graph,
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .unwrap();
    assert!(matches!(result, Value::SparseTensor(_)));
    assert_eq!(tensor_data(result), vec![0., 1., 1., 0.]);
}

#[test]
fn nearest_selects_method_direction_node_kind_and_output_prefix() {
    use crate::builtins::common::test_support::builtin_arguments;
    let graph = block_on(digraph_builtin(builtin_arguments(vec![
        numeric(vec![1.0, 2.0, 1.0, 3.0, 4.0], 1, 5),
        numeric(vec![2.0, 3.0, 3.0, 3.0, 5.0], 1, 5),
        numeric(vec![3.0, -2.0, 4.0, 0.0, 1.0], 1, 5),
        Value::StringArray(
            StringArray::new(
                ["A", "B😀", "C", "D", "E"].map(str::to_owned).into(),
                vec![1, 5],
            )
            .unwrap(),
        ),
    ])))
    .unwrap();
    let nearest = |source, radius, options| {
        block_on(nearest_builtin(
            None,
            graph.clone(),
            source,
            Value::Num(radius),
            builtin_arguments(options),
        ))
    };
    let ids = nearest(Value::Num(1.0), 1.0, Vec::new()).unwrap();
    assert_eq!(tensor_data(ids.value().as_slice()[0].clone()), vec![3.0]);
    let unweighted = nearest(
        Value::Num(1.0),
        1.0,
        vec![Value::string("Method"), Value::string("unweighted")],
    )
    .unwrap();
    assert_eq!(
        tensor_data(unweighted.value().as_slice()[0].clone()),
        vec![2.0, 3.0]
    );
    let positive = nearest(
        Value::Num(1.0),
        3.0,
        vec![Value::string("Method"), Value::string("positive")],
    );
    assert!(positive.unwrap_err().to_string().contains("nonnegative"));

    // Exercise the same solver under a selected finite grant. Construct the
    // graph outside the grant so this checks the solver's scratch lifetime.
    check_nearest_path_scratch(&graph);

    let _outputs = crate::output_count::push_output_count(Some(2)).unwrap();
    let result = nearest(
        Value::CharArray(runmat_value::CharArray::new_row("C")),
        f64::INFINITY,
        vec![
            Value::string("Direction"),
            Value::string("incoming"),
            Value::string("Method"),
            Value::string("mixed"),
        ],
    )
    .unwrap();
    let outputs = result.value().as_slice();
    assert_eq!(outputs.len(), 2);
    let Value::Cell(names) = &outputs[0] else {
        panic!("expected a cell array of names");
    };
    assert_eq!(names.shape.as_slice(), &[2, 1]);
    assert_eq!(
        super::parsing::parse_string_vector(&outputs[0]).unwrap(),
        ["B😀", "A"]
    );
    assert_eq!(tensor_data(outputs[1].clone()), vec![-2.0, 1.0]);
    let Value::OutputList(outputs) = block_on(shortestpath_builtin(
        graph,
        Value::Num(1.0),
        Value::Num(3.0),
    ))
    .unwrap() else {
        panic!("expected path and distance");
    };
    assert_eq!(outputs[1], Value::Num(1.0));
}

fn check_nearest_path_scratch(graph: &Value) {
    use super::paths::{PathDirection, PathMethod, PathWorkspace, ShortestPaths};
    use crate::context::host_effect::ManagedHostEffectLedger;
    use crate::context::{
        ParallelCapability, RuntimeContext, RuntimeParallelResources, RuntimeParallelService,
        RuntimeServicePorts,
    };
    use std::rc::Rc;

    struct FiniteGraphHost(ManagedHostEffectLedger);
    impl RuntimeParallelService for FiniteGraphHost {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }

        fn placement_resources(&self) -> RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..RuntimeParallelResources::default()
            }
        }

        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }

    let input = super::construction::graph_data(graph, "nearest").unwrap();
    for capacity in [1, 16_384] {
        let ledger = ManagedHostEffectLedger::new_with_epoch(capacity, 1);
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default()
                        .with_parallel(Rc::new(FiniteGraphHost(ledger.clone()))),
                );
        let before = ledger.snapshot().free_bytes();
        let _selected = runtime.enter();
        let workspace = PathWorkspace::capture(Some(&runtime), "nearest").unwrap();
        let result = ShortestPaths::prepare(
            (&input).into(),
            PathDirection::Outgoing,
            PathMethod::Unweighted,
            workspace,
        );
        if capacity == 1 {
            assert!(
                result.is_err(),
                "a finite graph must not bypass the scratch grant"
            );
        } else {
            let paths = result.unwrap();
            let prepared = ledger.snapshot().free_bytes();
            assert!(prepared < before, "adjacency must retain its grant");
            let labels = paths.from(0).unwrap();
            assert_eq!(&labels.distances[..3], &[0.0, 1.0, 1.0]);
            assert!(ledger.snapshot().free_bytes() < prepared);
            drop(labels);
            assert_eq!(ledger.snapshot().free_bytes(), prepared);
        }
        assert_eq!(ledger.snapshot().free_bytes(), before);
    }

    // The public selected invocation must also own the decoded edges, the
    // returned cell and char backing, and the two-result carrier.
    let ledger = ManagedHostEffectLedger::new_with_epoch(65_536, 1);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(FiniteGraphHost(ledger.clone()))),
        );
    let _selected = runtime.enter();
    let _outputs = crate::output_count::push_output_count(Some(2)).unwrap();
    let before = ledger.snapshot().free_bytes();
    let args = crate::builtins::common::test_support::builtin_arguments(vec![
        Value::string("Method"),
        Value::string("unweighted"),
    ]);
    let result = block_on(nearest_builtin(
        Some(runtime.clone()),
        graph.clone(),
        Value::string("A"),
        Value::Num(1.0),
        args,
    ))
    .expect("selected named nearest");
    assert!(result.value().has_retained_output_claim());
    let [Value::Cell(names), Value::Tensor(distances)] = result.value().as_slice() else {
        panic!("expected matched named and numeric column outputs");
    };
    assert_eq!(names.shape.as_slice(), &[2, 1]);
    assert_eq!(distances.shape(), &[2, 1]);
    assert_eq!(distances.as_f64_slice().unwrap(), &[1.0, 1.0]);
    assert_eq!(
        super::parsing::parse_string_vector(&result.value().as_slice()[0]).unwrap(),
        ["B😀", "C"]
    );
    assert!(ledger.snapshot().free_bytes() < before);
    drop(result);
    assert_eq!(ledger.snapshot().free_bytes(), before);
}

#[test]
fn graph_path_cycle_policy_is_shared_and_unweighted_paths_ignore_it() {
    use crate::builtins::common::test_support::builtin_arguments;
    let directed = block_on(digraph_builtin(builtin_arguments(vec![
        numeric(vec![1.0, 3.0, 4.0], 1, 3),
        numeric(vec![2.0, 4.0, 3.0], 1, 3),
        numeric(vec![1.0, -2.0, 1.0], 1, 3),
    ])))
    .unwrap();
    let error = block_on(distances_builtin(
        directed.clone(),
        builtin_arguments(Vec::new()),
    ))
    .unwrap_err();
    assert!(error.to_string().contains("negative-weight cycle"));
    let source = Value::Num(1.0);
    let radius = Value::Num(f64::INFINITY);
    assert!(block_on(nearest_builtin(
        None,
        directed.clone(),
        source.clone(),
        radius.clone(),
        builtin_arguments(Vec::new())
    ))
    .is_err());
    let ids = block_on(nearest_builtin(
        None,
        directed,
        source,
        radius,
        builtin_arguments(vec![Value::string("Method"), Value::string("unweighted")]),
    ))
    .unwrap();
    assert_eq!(tensor_data(ids.value().as_slice()[0].clone()), vec![2.0]);
}

#[test]
fn treelayout_returns_single_or_pair_by_output_count() {
    let result =
        block_on(treelayout_builtin(numeric(vec![0.0, 1.0, 1.0, 2.0], 1, 4))).expect("treelayout");
    assert_eq!(tensor_data(result).len(), 4);

    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let result =
        block_on(treelayout_builtin(numeric(vec![0.0, 1.0, 1.0, 2.0], 1, 4))).expect("treelayout");
    let Value::OutputList(values) = result else {
        panic!("expected output list");
    };
    assert_eq!(values.len(), 2);
    assert_eq!(tensor_data(values[0].clone()).len(), 4);
    assert_eq!(tensor_data(values[1].clone()), vec![-0.0, -1.0, -1.0, -2.0]);
}

#[test]
fn empty_treelayout_obeys_requested_output_count() {
    let empty = numeric(Vec::new(), 1, 0);
    let assert_empty_row = |value: &Value| {
        let Value::Tensor(tensor) = value else {
            panic!("expected empty tensor, got {value:?}");
        };
        assert_eq!(tensor.shape(), &[1, 0]);
        assert!(tensor.materialize_f64().is_empty());
    };

    assert_empty_row(&block_on(treelayout_builtin(empty.clone())).expect("default output"));
    for (count, expected) in [(0, 0), (1, 1), (2, 2)] {
        let _outputs =
            crate::output_count::push_output_count(Some(count)).expect("output-count scope");
        let Value::OutputList(values) =
            block_on(treelayout_builtin(empty.clone())).expect("empty tree outputs")
        else {
            panic!("expected output list");
        };
        assert_eq!(values.len(), expected);
        for value in &values {
            assert_empty_row(value);
        }
    }
    let _outputs = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let error = block_on(treelayout_builtin(empty)).expect_err("too many outputs");
    assert_eq!(error.identifier(), Some("RunMat:graph:InvalidArgument"));
}

#[test]
fn impossible_graph_output_counts_precede_resident_downloads() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let source = Tensor::new(vec![1.0], vec![1, 1]).expect("source");
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &source)
            .expect("resident control");
        let graph = block_on(graph_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                numeric(vec![1.0], 1, 1),
                numeric(vec![2.0], 1, 1),
            ]),
        ))
        .expect("graph");
        provider.reset_telemetry();
        let _outputs = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
        let error = block_on(treelayout_builtin(Value::GpuTensor(resident.clone())))
            .expect_err("invalid tree output request");
        assert_eq!(error.identifier(), Some("RunMat:graph:InvalidArgument"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);

        let error = block_on(shortestpath_builtin(
            graph,
            Value::GpuTensor(resident),
            Value::Num(2.0),
        ))
        .expect_err("invalid path output request");
        assert_eq!(error.identifier(), Some("RunMat:graph:InvalidArgument"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn treelayout_accepts_typed_integer_parent_vector() {
    let result = block_on(treelayout_builtin(int_numeric(
        IntegerStorage::I16(vec![0, 1, 1, 2]),
        1,
        4,
    )))
    .expect("treelayout");
    assert_eq!(tensor_data(result).len(), 4);
}

#[test]
fn graph_numeric_vector_reads_large_typed_integer_storage_exactly() {
    let wide = 9_007_199_254_740_993_u64;
    let value = int_numeric(IntegerStorage::U64(vec![wide, wide - 1]), 1, 2);
    match usize::try_from(wide) {
        Ok(wide_usize) => {
            assert_eq!(
                numeric_vector(&value, "graph").expect("numeric vector"),
                vec![wide_usize, wide_usize - 1]
            );
        }
        Err(_) => {
            assert!(numeric_vector(&value, "graph").is_err());
        }
    }
}

#[test]
fn graph_numeric_vector_rejects_unrepresentable_double_boundary_before_cast() {
    let boundary = if usize::BITS == 64 {
        usize::MAX as f64
    } else {
        (usize::MAX as f64) + 1.0
    };

    assert!(numeric_vector(&Value::Num(boundary), "graph").is_err());
    assert!(numeric_vector(&Value::Num(1.5), "graph").is_err());
}

#[test]
fn graph_node_index_rejects_unrepresentable_double_boundary_before_cast() {
    let boundary = if usize::BITS == 64 {
        usize::MAX as f64
    } else {
        (usize::MAX as f64) + 1.0
    };

    assert!(node_index_from_f64(boundary, usize::MAX, "graph").is_err());
    assert!(node_index_from_f64(1.5, 3, "graph").is_err());
}

#[test]
fn graph_rejects_nonfinite_and_inexact_adjacency_weights() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    for weight in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(block_on(graph_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![numeric(
                vec![weight],
                1,
                1
            )])
        ))
        .is_err());
    }
    let inexact = int_numeric(IntegerStorage::U64(vec![(1_u64 << 53) + 1]), 1, 1);
    assert!(block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![inexact])
    ))
    .is_err());
    let exact_wide = int_numeric(IntegerStorage::U64(vec![1_u64 << 63]), 1, 1);
    assert!(block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![exact_wide])
    ))
    .is_ok());

    let endpoints = [numeric(vec![1.0], 1, 1), numeric(vec![2.0], 1, 1)];
    let inexact_weight = int_numeric(IntegerStorage::U64(vec![(1_u64 << 53) + 1]), 1, 1);
    assert!(block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            endpoints[0].clone(),
            endpoints[1].clone(),
            inexact_weight,
        ])
    ))
    .is_err());
    let exact_weight = int_numeric(IntegerStorage::U64(vec![1_u64 << 63]), 1, 1);
    assert!(block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            endpoints[0].clone(),
            endpoints[1].clone(),
            exact_weight,
        ])
    ))
    .is_ok());
}

#[test]
fn graph_rejects_fractional_node_ids_and_mismatched_weight_lengths() {
    assert!(block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            numeric(vec![1.5], 1, 1),
            numeric(vec![2.0], 1, 1),
        ])
    ))
    .is_err());
    assert!(block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            numeric(vec![1.0, 2.0], 2, 1),
            numeric(vec![2.0, 3.0], 2, 1),
            numeric(vec![1.0], 1, 1),
        ])
    ))
    .is_err());
    let nd = Value::Tensor(Tensor::new(vec![0.0; 8], vec![2, 2, 2]).unwrap());
    assert!(block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![nd.clone()])
    ))
    .is_err());
    assert!(block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            nd,
            numeric(vec![1.0; 8], 8, 1)
        ])
    ))
    .is_err());
    assert!(block_on(graph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            numeric(vec![0.0, 1.0, 1.0, 0.0], 2, 2),
            Value::String("upper".into()),
            Value::String("ignored".into()),
        ])
    ))
    .is_err());
}

#[test]
fn topological_order_counts_parallel_edges_without_false_cycle() {
    let graph = block_on(digraph_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            numeric(vec![1.0, 1.0], 2, 1),
            numeric(vec![2.0, 2.0], 2, 1),
        ]),
    ))
    .expect("parallel edges");
    assert_eq!(
        block_on(super::entrypoints::isdag_builtin(graph.clone())).unwrap(),
        Value::Bool(true)
    );
    for (args, count) in [(vec![], 1.), (vec![Value::Num(2.)], 0.)] {
        let edited = block_on(super::entrypoints::rmedge_builtin(
            graph.clone(),
            Value::Num(1.),
            crate::builtins::common::test_support::builtin_arguments(args),
        ))
        .unwrap();
        assert_eq!(
            block_on(numedges_builtin(edited.clone())).unwrap(),
            Value::Num(count)
        );
        assert_eq!(block_on(numnodes_builtin(edited)).unwrap(), Value::Num(2.));
    }
    let args = crate::builtins::common::test_support::builtin_arguments;
    let undirected = block_on(graph_builtin(args(vec![
        numeric(vec![1., 1., 2., 3.], 1, 4),
        numeric(vec![2., 2., 3., 1.], 1, 4),
    ])))
    .unwrap();
    let Value::Cell(paths) = block_on(super::cycles::allpaths_builtin(
        None,
        undirected.clone(),
        Value::Num(1.),
        Value::Num(3.),
        args(vec![]),
    ))
    .unwrap() else {
        panic!("expected paths")
    };
    assert_eq!(paths.data().len(), 3);
    assert_eq!(tensor_data(paths.data()[0].clone()), vec![1., 2., 3.]);
    assert_eq!(tensor_data(paths.data()[2].clone()), vec![1., 3.]);
    let Value::Cell(cycles) = block_on(super::cycles::allcycles_builtin(
        None,
        undirected.clone(),
        args(vec![]),
    ))
    .unwrap() else {
        panic!("expected cycles")
    };
    assert_eq!(cycles.data().len(), 3);
    assert_eq!(tensor_data(cycles.data()[0].clone()), vec![1., 2.]);
    let Value::Cell(cycles) = block_on(super::cycles::allcycles_builtin(
        None,
        undirected,
        args(vec![
            Value::String("MinCycleLength".into()),
            Value::Num(3.),
            Value::String("MaxNumCycles".into()),
            Value::Num(1.),
        ]),
    ))
    .unwrap() else {
        panic!("expected one triangle")
    };
    assert_eq!(cycles.data().len(), 1);
    assert_eq!(tensor_data(cycles.data()[0].clone()), vec![1., 2., 3.]);
    let incidence = block_on(super::entrypoints::incidence_builtin(graph.clone())).unwrap();
    let Value::SparseTensor(matrix) = incidence else {
        panic!("expected sparse incidence")
    };
    assert_eq!(matrix.row_indices, vec![0, 1, 0, 1]);
    assert_eq!(matrix.as_f64_slice().unwrap(), &[-1., 1., -1., 1.]);
    assert_eq!(
        tensor_data(block_on(toposort_builtin(graph)).expect("acyclic graph")),
        vec![1.0, 2.0],
    );
}

#[test]
fn malformed_host_controls_precede_provider_downloads() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let source = Tensor::new(vec![1.0], vec![1, 1]).expect("tensor");
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &source)
            .expect("resident source");
        provider.reset_telemetry();
        let error = block_on(graph_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::GpuTensor(resident),
                numeric(vec![1.5], 1, 1),
            ]),
        ))
        .expect_err("fractional endpoint");
        assert_eq!(error.identifier(), Some("RunMat:graph:InvalidArgument"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);

        let source = Tensor::new(vec![1.0], vec![1, 1]).expect("tensor");
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &source)
            .expect("resident source");
        provider.reset_telemetry();
        let error = block_on(graph_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::GpuTensor(resident),
                numeric(vec![2.0], 1, 1),
                Value::Num(f64::INFINITY),
            ]),
        ))
        .expect_err("nonfinite host weight");
        assert_eq!(error.identifier(), Some("RunMat:graph:InvalidArgument"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn graph_gathers_only_consumed_nested_table_values() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let graph = block_on(graph_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                numeric(vec![1.0], 1, 1),
                numeric(vec![2.0], 1, 1),
            ]),
        ))
        .expect("graph");
        let Value::Object(mut object) = graph else {
            unreachable!()
        };
        let endpoints = Tensor::new(vec![1.0, 2.0], vec![1, 2]).expect("endpoints");
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &endpoints)
            .expect("resident endpoints");
        object.fixture_set_property("Unrelated", Value::GpuTensor(resident.clone()));
        provider.reset_telemetry();
        assert_eq!(
            block_on(numedges_builtin(Value::Object(object.clone()))).unwrap(),
            Value::Num(1.0),
        );
        assert_eq!(
            block_on(numnodes_builtin(Value::Object(object.clone()))).unwrap(),
            Value::Num(2.0),
        );
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        let Value::Object(edges) = object.properties().get("Edges").unwrap() else {
            unreachable!()
        };
        let vars = table_variables(edges).expect("edge variables");
        let context = crate::context::legacy::active();
        let prepared = crate::execution::structure::replacement::record(&vars, context.as_ref())
            .expect("fixture private variables");
        let _roots = prepared.1;
        let mut vars = prepared.0;
        vars.try_replace_unique("EndNodes", Value::GpuTensor(resident))
            .expect("existing fixture column");
        let replacement = table_replace_variables_like(edges, vars).expect("table replacement");
        object.fixture_set_property("Edges", replacement);
        provider.reset_telemetry();
        assert_eq!(
            tensor_data(block_on(weighted_adjacency(Value::Object(object))).expect("adjacency")),
            vec![0.0, 1.0, 1.0, 0.0],
        );
        assert!(provider.telemetry_snapshot().download_bytes > 0);
    });
}

#[test]
fn malformed_host_graph_property_precedes_nested_download() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let graph = block_on(graph_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                numeric(vec![1.0], 1, 1),
                numeric(vec![2.0], 1, 1),
            ]),
        ))
        .expect("graph");
        let Value::Object(mut object) = graph else {
            unreachable!()
        };
        let endpoints = Tensor::new(vec![1.0, 2.0], vec![1, 2]).expect("endpoints");
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &endpoints)
            .expect("resident endpoints");
        let Value::Object(edges) = object.properties().get("Edges").unwrap() else {
            unreachable!()
        };
        let vars = table_variables(edges).expect("edge variables");
        let context = crate::context::legacy::active();
        let prepared = crate::execution::structure::replacement::record(&vars, context.as_ref())
            .expect("fixture private variables");
        let _roots = prepared.1;
        let mut vars = prepared.0;
        vars.try_replace_unique("EndNodes", Value::GpuTensor(resident))
            .expect("existing fixture column");
        let replacement = table_replace_variables_like(edges, vars).expect("table replacement");
        object.fixture_set_property("Edges", replacement);
        object.fixture_set_property(NUM_NODES_PROPERTY, Value::String("invalid".into()));
        provider.reset_telemetry();
        let error = block_on(weighted_adjacency(Value::Object(object))).expect_err("invalid count");
        assert_eq!(error.identifier(), Some("RunMat:graph:InvalidArgument"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn host_weight_length_uses_resident_endnode_shape_before_download() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let graph = block_on(graph_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                numeric(vec![1.0, 2.0], 2, 1),
                numeric(vec![2.0, 3.0], 2, 1),
                numeric(vec![2.0, 3.0], 2, 1),
            ]),
        ))
        .expect("weighted graph");
        let Value::Object(mut graph) = graph else {
            panic!("expected graph object");
        };
        let endpoints = Tensor::new(vec![1.0, 2.0], vec![1, 2]).expect("one edge");
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &endpoints)
            .expect("resident endpoints");
        let Some(Value::Object(edges)) = graph.fixture_property_mut("Edges") else {
            panic!("expected Edges table");
        };
        // Deliberately forge an inconsistent table: public table construction
        // correctly refuses unequal column heights, but graph admission must
        // still diagnose a malformed object before touching the provider.
        let Some(Value::Struct(variables)) = edges.fixture_property_mut("__table_variables") else {
            panic!("expected table variables");
        };
        let context = crate::context::legacy::active();
        let prepared =
            crate::execution::structure::replacement::record(variables, context.as_ref())
                .expect("fixture private variables");
        let _roots = prepared.1;
        *variables = prepared.0;
        variables
            .try_replace_unique("EndNodes", Value::GpuTensor(resident))
            .expect("existing fixture column");
        provider.reset_telemetry();
        let error = block_on(weighted_adjacency(Value::Object(graph)))
            .expect_err("host Weight length disagrees with resident EndNodes row count");
        assert_eq!(error.identifier(), Some("RunMat:graph:InvalidArgument"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn invalid_host_node_controls_precede_resident_graph_downloads() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let graph = block_on(graph_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                numeric(vec![1.0], 1, 1),
                numeric(vec![2.0], 1, 1),
            ]),
        ))
        .expect("graph");
        let Value::Object(mut object) = graph else {
            panic!("expected graph object");
        };
        let endpoints = Tensor::new(vec![1.0, 2.0], vec![1, 2]).expect("endpoints");
        let resident = crate::builtins::common::gpu_helpers::upload_tensor(provider, &endpoints)
            .expect("resident endpoints");
        let Value::Object(edges) = object.properties().get("Edges").unwrap() else {
            panic!("expected Edges table");
        };
        let vars = table_variables(edges).expect("edge variables");
        let context = crate::context::legacy::active();
        let prepared = crate::execution::structure::replacement::record(&vars, context.as_ref())
            .expect("fixture private variables");
        let _roots = prepared.1;
        let mut vars = prepared.0;
        vars.try_replace_unique("EndNodes", Value::GpuTensor(resident))
            .expect("existing fixture column");
        object.fixture_set_property(
            "Edges",
            table_replace_variables_like(edges, vars).expect("table replacement"),
        );
        let graph = Value::Object(object);
        let invalid = numeric(vec![1.5], 1, 1);
        provider.reset_telemetry();
        for result in [
            block_on(neighbors_builtin(graph.clone(), invalid.clone())),
            block_on(findedge_builtin(
                graph.clone(),
                Value::Num(1.0),
                invalid.clone(),
            )),
            block_on(shortestpath_builtin(
                graph.clone(),
                invalid.clone(),
                Value::Num(2.0),
            )),
            block_on(bfsearch_builtin(graph.clone(), invalid.clone())),
            block_on(dfsearch_builtin(graph.clone(), invalid.clone())),
            block_on(distances_builtin(
                graph.clone(),
                crate::builtins::common::test_support::builtin_arguments(vec![invalid.clone()]),
            )),
            block_on(distances_builtin(
                graph.clone(),
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::Num(1.0),
                    Value::Num(2.0),
                    Value::Num(1.0),
                ]),
            )),
        ] {
            let error = result.expect_err("invalid host control or arity");
            assert!(error.identifier().is_some());
            assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        }
        assert_eq!(
            tensor_data(block_on(neighbors_builtin(graph, Value::Num(1.0))).unwrap()),
            vec![2.0],
        );
        assert!(provider.telemetry_snapshot().download_bytes > 0);
    });
}

#[test]
fn graph_table_attributes_follow_parallel_edges_and_reordered_nodes() {
    use crate::builtins::common::test_support::builtin_arguments;
    let edges = table_from_columns(
        vec!["EndNodes".into(), "Tag".into()],
        vec![
            numeric(vec![3., 2., 1., 2., 1., 2.], 3, 2),
            numeric(vec![10., 20., 30.], 3, 1),
        ],
    )
    .unwrap();
    let nodes =
        table_from_columns(vec!["Score".into()], vec![numeric(vec![4., 5., 6.], 3, 1)]).unwrap();
    let empty = block_on(graph_builtin(builtin_arguments(vec![]))).unwrap();
    let with_nodes = block_on(super::entrypoints::addnode_builtin(empty, nodes.clone())).unwrap();
    let graph = block_on(super::entrypoints::addedge_builtin(
        with_nodes,
        edges.clone(),
        builtin_arguments(vec![]),
    ))
    .unwrap();
    assert_eq!(
        super::construction::graph_data(&graph, "graph")
            .unwrap()
            .edges
            .len(),
        3
    );
    let original = block_on(graph_builtin(builtin_arguments(vec![edges, nodes]))).unwrap();
    let permutation = block_on(super::isomorphism::isomorphism_builtin(
        None,
        original.clone(),
        graph.clone(),
        builtin_arguments(vec![Value::from("NodeVariables"), Value::from("Score")]),
    ))
    .unwrap();
    assert_eq!(tensor_data(permutation), vec![1., 2., 3.]);
    let compare = |other: Value, args: Vec<Value>| {
        block_on(super::isomorphism::isisomorphic_builtin(
            None,
            original.clone(),
            other,
            builtin_arguments(args),
        ))
        .unwrap()
    };
    assert_eq!(
        compare(
            graph,
            vec![
                Value::from("NodeVariables"),
                Value::from("Score"),
                Value::from("EdgeVariables"),
                Value::from("Tag")
            ]
        ),
        Value::Bool(true)
    );
    let graph = block_on(super::entrypoints::subgraph_builtin(
        original.clone(),
        numeric(vec![2., 1.], 2, 1),
    ))
    .unwrap();
    let check = |graph: &Value, property: &str, key: &str, expected: Vec<f64>| {
        let Value::Object(obj) = graph else { panic!() };
        let Some(Value::Object(table)) = obj.property(property) else {
            panic!()
        };
        assert_eq!(
            tensor_data(table_variables(table).unwrap().fields[key].clone()),
            expected
        );
    };
    {
        let _outputs = crate::output_count::push_output_count(Some(3)).unwrap();
        let simplify = |args| {
            block_on(super::simplify::simplify_builtin(
                None,
                original.clone(),
                builtin_arguments(args),
            ))
            .unwrap()
        };
        let Value::OutputList(values) = simplify(vec![]) else {
            panic!()
        };
        check(&values[0], "Edges", "Tag", vec![20., 10.]);
        check(&values[0], "Nodes", "Score", vec![4., 5., 6.]);
        assert_eq!(tensor_data(values[1].clone()), vec![1., 1., 2.]);
        assert_eq!(tensor_data(values[2].clone()), vec![2., 1.]);
        let Value::OutputList(values) = simplify(vec![
            Value::from("sum"),
            Value::from("AggregationVariables"),
            Value::from("Tag"),
        ]) else {
            panic!()
        };
        check(&values[0], "Edges", "Tag", vec![50., 10.]);
    }
    {
        let reorder = |order| {
            block_on(super::entrypoints::reordernodes_builtin(
                original.clone(),
                order,
            ))
        };
        assert!(reorder(numeric(vec![1., 2.], 1, 2)).is_err());
        assert!(reorder(numeric(vec![1., 2., 2.], 1, 3)).is_err());
        let _outputs = crate::output_count::push_output_count(Some(2)).unwrap();
        let Value::OutputList(values) = reorder(numeric(vec![3., 2., 1.], 1, 3)).unwrap() else {
            panic!()
        };
        check(&values[0], "Nodes", "Score", vec![6., 5., 4.]);
        check(&values[0], "Edges", "Tag", vec![10., 20., 30.]);
        check(
            &values[0],
            "Edges",
            "EndNodes",
            vec![1., 2., 2., 2., 3., 3.],
        );
        assert_eq!(tensor_data(values[1].clone()), vec![3., 1., 2.]);
    }
    check(&graph, "Nodes", "Score", vec![5., 4.]);
    check(&graph, "Edges", "Tag", vec![20., 30.]);
    check(&graph, "Edges", "EndNodes", vec![1., 1., 2., 2.]);
    let graph = block_on(super::entrypoints::rmedge_builtin(
        graph,
        Value::Num(1.),
        builtin_arguments(vec![]),
    ))
    .unwrap();
    check(&graph, "Edges", "Tag", vec![30.]);
}
