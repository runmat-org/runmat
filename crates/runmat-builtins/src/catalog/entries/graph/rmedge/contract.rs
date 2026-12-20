use super::super::shared::{descriptor, param, signature};
use crate::*;
pub const RMEDGE_DESCRIPTOR: BuiltinDescriptor = descriptor(
    &[
        signature(
            "out = rmedge(G, s, t)",
            &[
                param("G", BuiltinParamType::Any, "Graph or digraph."),
                param("s", BuiltinParamType::Any, "Source nodes."),
                param("t", BuiltinParamType::Any, "Target nodes."),
            ],
            &[param(
                "out",
                BuiltinParamType::Any,
                "Graph with matching edges removed.",
            )],
        ),
        signature(
            "out = rmedge(G, indices)",
            &[
                param("G", BuiltinParamType::Any, "Graph or digraph."),
                param("indices", BuiltinParamType::Any, "Edge indices."),
            ],
            &[param(
                "out",
                BuiltinParamType::Any,
                "Remove edges by index or endpoint pair.",
            )],
        ),
    ],
    BuiltinOutputMode::Fixed,
);
