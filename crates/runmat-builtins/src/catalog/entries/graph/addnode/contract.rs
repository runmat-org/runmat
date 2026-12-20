use super::super::shared::{descriptor, param, signature};
use crate::*;
pub const ADDNODE_DESCRIPTOR: BuiltinDescriptor = descriptor(
    &[signature(
        "out = addnode(G, nodes)",
        &[
            param("G", BuiltinParamType::Any, "Graph or digraph."),
            param(
                "nodes",
                BuiltinParamType::Any,
                "Node count, names or table.",
            ),
        ],
        &[param(
            "out",
            BuiltinParamType::Any,
            "Graph with appended nodes.",
        )],
    )],
    BuiltinOutputMode::Fixed,
);
