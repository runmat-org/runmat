use super::super::shared::{descriptor, param, signature};
use crate::*;
const G: BuiltinParamDescriptor = param("G", BuiltinParamType::Any, "Graph or digraph object.");
const ENDPOINTS: &[BuiltinParamDescriptor] = &[
    param("sOut", BuiltinParamType::Any, "Source indices."),
    param("tOut", BuiltinParamType::Any, "Target indices."),
];
pub const FINDEDGE_DESCRIPTOR: BuiltinDescriptor = descriptor(
    &[
        signature("[sOut, tOut] = findedge(G)", &[G], ENDPOINTS),
        signature(
            "[sOut, tOut] = findedge(G, idx)",
            &[G, param("idx", BuiltinParamType::Any, "Edge indices.")],
            ENDPOINTS,
        ),
        signature(
            "[idx,m] = findedge(G,s,t)",
            &[
                G,
                param("s", BuiltinParamType::Any, "Source nodes."),
                param("t", BuiltinParamType::Any, "Target nodes."),
            ],
            &[
                param(
                    "idx",
                    BuiltinParamType::Any,
                    "Matching edge indices, or zero for a missing edge.",
                ),
                param("m", BuiltinParamType::Any, "Input pair for each result."),
            ],
        ),
    ],
    BuiltinOutputMode::ByRequestedOutputCount,
);
