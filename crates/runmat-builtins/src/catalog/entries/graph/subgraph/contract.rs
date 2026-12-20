use super::super::shared::{descriptor, param, signature};
use crate::*;
pub const SUBGRAPH_DESCRIPTOR: BuiltinDescriptor = descriptor(
    &[signature(
        "out = subgraph(G, nodes)",
        &[
            param("G", BuiltinParamType::Any, "Graph or digraph."),
            param("nodes", BuiltinParamType::Any, "Node indices or names."),
        ],
        &[param(
            "out",
            BuiltinParamType::Any,
            "Select the graph induced by a node list.",
        )],
    )],
    BuiltinOutputMode::Fixed,
);
