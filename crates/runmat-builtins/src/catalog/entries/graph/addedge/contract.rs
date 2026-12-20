use super::super::shared::{descriptor, param, signature};
use crate::*;
pub const ADDEDGE_DESCRIPTOR: BuiltinDescriptor = descriptor(
    &[
        signature(
            "out = addedge(G, s, t, weights)",
            &[
                param("G", BuiltinParamType::Any, "Graph or digraph."),
                param("s", BuiltinParamType::Any, "Source nodes."),
                param("t", BuiltinParamType::Any, "Target nodes."),
                param(
                    "weights",
                    BuiltinParamType::Any,
                    "Scalar or per-edge weights.",
                ),
            ],
            &[param(
                "out",
                BuiltinParamType::Any,
                "Graph with added edges.",
            )],
        ),
        signature(
            "out = addedge(G, s, t)",
            &[
                param("G", BuiltinParamType::Any, "Graph or digraph."),
                param("s", BuiltinParamType::Any, "Source nodes."),
                param("t", BuiltinParamType::Any, "Target nodes."),
            ],
            &[param(
                "out",
                BuiltinParamType::Any,
                "Graph with added edges.",
            )],
        ),
        signature(
            "out = addedge(G, edges)",
            &[
                param("G", BuiltinParamType::Any, "Graph or digraph."),
                param("edges", BuiltinParamType::Any, "Edge edges."),
            ],
            &[param(
                "out",
                BuiltinParamType::Any,
                "Graph with added edge rows.",
            )],
        ),
    ],
    BuiltinOutputMode::Fixed,
);
