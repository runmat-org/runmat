use super::super::shared::{descriptor, param, signature};
use crate::*;
pub const RMNODE_DESCRIPTOR: BuiltinDescriptor = descriptor(
    &[signature(
        "out = rmnode(G, nodes)",
        &[
            param("G", BuiltinParamType::Any, "Graph or digraph."),
            param("nodes", BuiltinParamType::Any, "Node indices or names."),
        ],
        &[param(
            "out",
            BuiltinParamType::Any,
            "Remove nodes and their incident edges.",
        )],
    )],
    BuiltinOutputMode::Fixed,
);
