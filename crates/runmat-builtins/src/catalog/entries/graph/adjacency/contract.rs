use super::super::shared::{descriptor, param, signature};
use crate::*;

pub const ADJACENCY_DESCRIPTOR: BuiltinDescriptor = descriptor(
    &[signature(
        "A = adjacency(G)",
        &[
            param("G", BuiltinParamType::Any, "Graph or digraph object."),
            signature(
                "A = adjacency(G, weights)",
                &[
                    param("G", BuiltinParamType::Any, "Graph or digraph object."),
                    param(
                        "weights",
                        BuiltinParamType::Any,
                        "The word weighted or one numeric weight per edge.",
                    ),
                ],
                &[param(
                    "A",
                    BuiltinParamType::NumericArray,
                    "Sparse weighted adjacency matrix.",
                )],
            ),
        ],
        &[param("A", BuiltinParamType::NumericArray, "Graph result.")],
    )],
    BuiltinOutputMode::Fixed,
);
