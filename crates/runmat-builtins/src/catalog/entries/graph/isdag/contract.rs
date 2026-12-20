use super::super::shared::{descriptor, param, signature};
use crate::*;
pub const ISDAG_DESCRIPTOR: BuiltinDescriptor = descriptor(
    &[signature(
        "out = isdag(G)",
        &[param("G", BuiltinParamType::Any, "Graph or digraph.")],
        &[param(
            "out",
            BuiltinParamType::Any,
            "Check whether a directed graph has a cycle.",
        )],
    )],
    BuiltinOutputMode::Fixed,
);
