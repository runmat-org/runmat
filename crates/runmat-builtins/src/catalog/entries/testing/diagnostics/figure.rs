use super::OBJECT_OUTPUT;
use crate::*;

const FIGURE_DIAGNOSTIC_INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "figure",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "A live Figure from figure or uifigure.",
    },
    BuiltinParamDescriptor::option_name(
        "name1",
        "Formats or Prefix. Defaults to FIG and PNG with prefix Figure_.",
    ),
    BuiltinParamDescriptor::option_value("value1"),
    BuiltinParamDescriptor::option_name(
        "name2",
        "Formats or Prefix. Defaults to FIG and PNG with prefix Figure_.",
    ),
    BuiltinParamDescriptor::option_value("value2"),
];
pub const FIGURE_DIAGNOSTIC_OUTPUT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TESTING.FIGURE_DIAGNOSTIC_OUTPUT",
    identifier: Some("RunMat:Testing:TooManyFigureDiagnosticOutputs"),
    when: "The caller requests more than one output.",
    message: "FigureDiagnostic returns at most one diagnostic handle",
};
const FIGURE_DIAGNOSTIC_UNAVAILABLE: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TESTING.FIGURE_DIAGNOSTIC_UNAVAILABLE",
    identifier: Some("RunMat:Testing:FigureDiagnosticUnavailable"),
    when: "The Runtime was built without plotting support.",
    message: "FigureDiagnostic requires the plot-core runtime feature",
};
pub const FIGURE_DIAGNOSTIC_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "diagnostic = matlab.unittest.diagnostics.FigureDiagnostic(figure)",
            inputs: FIGURE_DIAGNOSTIC_INPUTS.split_at(1).0,
            outputs: OBJECT_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "diagnostic = matlab.unittest.diagnostics.FigureDiagnostic(figure, Name, Value)",
            inputs: FIGURE_DIAGNOSTIC_INPUTS.split_at(3).0,
            outputs: OBJECT_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "diagnostic = matlab.unittest.diagnostics.FigureDiagnostic(figure, Name1, Value1, Name2, Value2)",
            inputs: FIGURE_DIAGNOSTIC_INPUTS.split_at(5).0,
            outputs: OBJECT_OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.TESTING.FIGURE_DIAGNOSTIC_INPUT",
            identifier: Some("RunMat:Testing:InvalidFigureDiagnostic"),
            when: "The input is not a live Figure, options are invalid, or no invocation owns the diagnostic.",
            message: "FigureDiagnostic requires one live Figure and valid format and prefix options",
        },
        FIGURE_DIAGNOSTIC_OUTPUT_ERROR,
        FIGURE_DIAGNOSTIC_UNAVAILABLE,
    ],
};
pub const DIAGNOSE_FIGURE_OUTPUT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TESTING.DIAGNOSE_OUTPUT",
    identifier: Some("RunMat:Testing:TooManyDiagnoseOutputs"),
    when: "The caller requests an explicit result.",
    message: "diagnose updates its handle and does not return a value",
};
pub const DIAGNOSE_FIGURE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "diagnose(diagnostic)",
        inputs: &[BuiltinParamDescriptor {
            name: "diagnostic",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "A live FigureDiagnostic handle.",
        }],
        outputs: &[],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[DIAGNOSE_FIGURE_OUTPUT_ERROR, FIGURE_DIAGNOSTIC_UNAVAILABLE],
};
