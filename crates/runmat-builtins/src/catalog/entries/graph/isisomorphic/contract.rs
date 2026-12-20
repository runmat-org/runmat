use super::super::shared::{descriptor, param, signature};
use crate::*;
pub const ISISOMORPHIC_DESCRIPTOR: BuiltinDescriptor = descriptor(
    &[
        signature(
            "tf = isisomorphic(G1, G2)",
            &[
                param("G1", BuiltinParamType::Any, "First graph."),
                param("G2", BuiltinParamType::Any, "Second graph."),
            ],
            &[param("tf", BuiltinParamType::Any, "Logical scalar.")],
        ),
        signature(
            "tf = isisomorphic(G1, G2, option, names)",
            &[
                param("G1", BuiltinParamType::Any, "First graph."),
                param("G2", BuiltinParamType::Any, "Second graph."),
                param(
                    "option",
                    BuiltinParamType::Any,
                    "NodeVariables or EdgeVariables.",
                ),
                param(
                    "names",
                    BuiltinParamType::Any,
                    "Names of variables to compare.",
                ),
            ],
            &[param("tf", BuiltinParamType::Any, "Logical scalar.")],
        ),
        signature(
            "tf = isisomorphic(G1, G2, option, names, otherOption, otherNames)",
            &[
                param("G1", BuiltinParamType::Any, "First graph."),
                param("G2", BuiltinParamType::Any, "Second graph."),
                param(
                    "option",
                    BuiltinParamType::Any,
                    "NodeVariables or EdgeVariables.",
                ),
                param(
                    "names",
                    BuiltinParamType::Any,
                    "Names of variables to compare.",
                ),
                param(
                    "otherOption",
                    BuiltinParamType::Any,
                    "Remaining node or edge option.",
                ),
                param(
                    "otherNames",
                    BuiltinParamType::Any,
                    "Additional variable names.",
                ),
            ],
            &[param("tf", BuiltinParamType::Any, "Logical scalar.")],
        ),
    ],
    BuiltinOutputMode::Fixed,
);
