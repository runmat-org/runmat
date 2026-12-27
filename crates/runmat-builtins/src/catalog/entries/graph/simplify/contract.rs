use super::super::shared::{descriptor, param, signature};
use crate::*;
pub const SIMPLIFY_DESCRIPTOR: BuiltinDescriptor = descriptor(
    &[
        signature(
            "y = simplify(expr)",
            &[param("expr", BuiltinParamType::Any, "Symbolic expression.")],
            &[param("y", BuiltinParamType::Any, "Simplified expression.")],
        ),
        signature(
            "[out, idx, count] = simplify(G, options...)",
            &[
                param("G", BuiltinParamType::Any, "Graph or digraph."),
                BuiltinParamDescriptor::optional("method", "Edge selection or aggregation."),
                BuiltinParamDescriptor::optional("selfloops", "Self-loop policy."),
                BuiltinParamDescriptor::options(1, "Edge variable selection."),
            ],
            &[
                param(
                    "out",
                    BuiltinParamType::Any,
                    "Combine parallel edges and optionally keep self-loops.",
                ),
                param(
                    "idx",
                    BuiltinParamType::Any,
                    "Output row for each edge, or zero for removed loops.",
                ),
                param(
                    "count",
                    BuiltinParamType::Any,
                    "Input edge count per output row.",
                ),
            ],
        ),
    ],
    BuiltinOutputMode::ByRequestedOutputCount,
);
