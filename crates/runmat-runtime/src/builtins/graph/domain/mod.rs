use runmat_types::MemberAccess;

use std::collections::{HashMap, VecDeque};

use runmat_builtins::{
    BuiltinErrorDescriptor, DIGRAPH_CLASS, GRAPH_CLASS, GRAPH_ERROR_INTERNAL,
    GRAPH_ERROR_INVALID_ARGUMENT,
};
use runmat_macros::runtime_builtin;
use runmat_value::{IntValue, ObjectInstance, StringArray, Tensor, Value};

use crate::builtins::common::tensor;
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult, RuntimeError};

const NUM_NODES_PROPERTY: &str = "NumNodes";
const GRAPH_NAME: &str = "graph";
const DIGRAPH_NAME: &str = "digraph";

#[derive(Clone, Debug)]
struct GraphData {
    directed: bool,
    node_names: Option<Vec<String>>,
    edges: Vec<Edge>,
    node_count: usize,
}

#[derive(Clone, Debug)]
struct Edge {
    source: usize,
    target: usize,
    weight: f64,
}

fn graph_error(name: &'static str, message: impl Into<String>) -> RuntimeError {
    error_from_descriptor(name, GRAPH_ERROR_INVALID_ARGUMENT, message)
}

fn internal_error(name: &'static str, message: impl Into<String>) -> RuntimeError {
    error_from_descriptor(name, GRAPH_ERROR_INTERNAL, message)
}

fn error_from_descriptor(
    name: &'static str,
    descriptor: BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> RuntimeError {
    let builder = build_runtime_error(message).with_builtin(name);
    match descriptor.identifier {
        Some(identifier) => builder.with_identifier(identifier).build(),
        None => builder.build(),
    }
}

mod algorithms;
mod admission;
mod class_registry;
mod construction;
mod cycles;
mod isomorphism;
#[cfg(target_arch = "wasm32")]
pub(crate) use cycles::{
    __runmat_wasm_register_builtin_allcycles_builtin,
    __runmat_wasm_register_builtin_allpaths_builtin,
};
#[cfg(target_arch = "wasm32")]
pub(crate) use isomorphism::{
    __runmat_wasm_register_builtin_isisomorphic_builtin,
    __runmat_wasm_register_builtin_isomorphism_builtin,
};
mod simplify;
#[cfg(target_arch = "wasm32")]
pub(crate) use simplify::__runmat_wasm_register_builtin_simplify_builtin;
mod entrypoints;
mod nearest;
mod parsing;
mod paths;
mod tree_layout;

/// Use exactly the same parent validation and node coordinates as treelayout.
#[cfg(feature = "plot-core")]
pub(crate) fn layout_for_plot(value: &Value) -> BuiltinResult<(Vec<usize>, Vec<f64>, Vec<f64>)> {
    let parents = parsing::numeric_vector(value, "treeplot")?;
    let (x, y) = tree_layout::tree_coordinates(&parents)?;
    Ok((parents, x, y))
}

#[cfg(test)]
mod tests;

#[cfg(target_arch = "wasm32")]
pub(crate) use entrypoints::{
    __runmat_wasm_register_builtin_addedge_builtin, __runmat_wasm_register_builtin_addnode_builtin,
    __runmat_wasm_register_builtin_adjacency_builtin,
    __runmat_wasm_register_builtin_bfsearch_builtin,
    __runmat_wasm_register_builtin_conncomp_builtin, __runmat_wasm_register_builtin_degree_builtin,
    __runmat_wasm_register_builtin_dfsearch_builtin,
    __runmat_wasm_register_builtin_digraph_builtin_context,
    __runmat_wasm_register_builtin_distances_builtin,
    __runmat_wasm_register_builtin_findedge_builtin,
    __runmat_wasm_register_builtin_findnode_builtin,
    __runmat_wasm_register_builtin_graph_builtin_context,
    __runmat_wasm_register_builtin_incidence_builtin,
    __runmat_wasm_register_builtin_indegree_builtin,
    __runmat_wasm_register_builtin_inedges_builtin, __runmat_wasm_register_builtin_isdag_builtin,
    __runmat_wasm_register_builtin_laplacian_builtin,
    __runmat_wasm_register_builtin_neighbors_builtin,
    __runmat_wasm_register_builtin_numedges_builtin,
    __runmat_wasm_register_builtin_numnodes_builtin,
    __runmat_wasm_register_builtin_outdegree_builtin,
    __runmat_wasm_register_builtin_outedges_builtin,
    __runmat_wasm_register_builtin_predecessors_builtin,
    __runmat_wasm_register_builtin_reordernodes_builtin,
    __runmat_wasm_register_builtin_rmedge_builtin, __runmat_wasm_register_builtin_rmnode_builtin,
    __runmat_wasm_register_builtin_shortestpath_builtin,
    __runmat_wasm_register_builtin_subgraph_builtin,
    __runmat_wasm_register_builtin_successors_builtin,
    __runmat_wasm_register_builtin_toposort_builtin,
    __runmat_wasm_register_builtin_treelayout_builtin,
};
#[cfg(target_arch = "wasm32")]
pub(crate) use nearest::__runmat_wasm_register_builtin_nearest_builtin;
