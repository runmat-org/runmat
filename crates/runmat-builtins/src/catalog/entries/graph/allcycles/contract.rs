use super::super::shared::{descriptor, param, signature};
use crate::*;
const INPUTS: &[BuiltinParamDescriptor] = &[
    param("G", BuiltinParamType::Any, "Graph or digraph."),
    BuiltinParamDescriptor {
        arity: BuiltinParamArity::Variadic,
        ..param(
            "options",
            BuiltinParamType::NameValuePairs,
            "Name-value pairs controlling cycle count and length.",
        )
    },
];
const CYCLES: BuiltinParamDescriptor = param(
    "cycles",
    BuiltinParamType::Any,
    "Node sequences in lexicographic order.",
);
pub const ALLCYCLES_DESCRIPTOR: BuiltinDescriptor = descriptor(
    &[
        signature("cycles = allcycles(G, ...)", INPUTS, &[CYCLES]),
        signature(
            "[cycles, edgecycles] = allcycles(G, ...)",
            INPUTS,
            &[
                CYCLES,
                param(
                    "edgecycles",
                    BuiltinParamType::Any,
                    "Matching edge index sequences.",
                ),
            ],
        ),
    ],
    BuiltinOutputMode::ByRequestedOutputCount,
);
