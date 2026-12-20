use super::super::shared::{descriptor, param, signature};
use crate::*;
pub const INCIDENCE_DESCRIPTOR: BuiltinDescriptor = descriptor(
    &[signature(
        "out = incidence(G)",
        &[param("G", BuiltinParamType::Any, "Graph or digraph.")],
        &[param(
            "out",
            BuiltinParamType::Any,
            "Build a sparse signed incidence matrix.",
        )],
    )],
    BuiltinOutputMode::Fixed,
);
