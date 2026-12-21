use super::super::shared::{descriptor, param, signature};
use crate::*;
pub const REORDERNODES_DESCRIPTOR: BuiltinDescriptor = descriptor(
    &[signature(
        "[out, idx] = reordernodes(G, order)",
        &[
            param("G", BuiltinParamType::Any, "Graph or digraph."),
            param("order", BuiltinParamType::Any, "Node indices or names."),
        ],
        &[
            param(
                "out",
                BuiltinParamType::Any,
                "Reorder graph nodes and return the corresponding edge permutation.",
            ),
            param("idx", BuiltinParamType::Any, "Original edge row indices."),
        ],
    )],
    BuiltinOutputMode::ByRequestedOutputCount,
);
