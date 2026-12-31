use crate::*;
const YYAXIS_INPUT_AX: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "ax",
    ty: BuiltinParamType::AxesHandle,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Target axes.",
};

const SIDE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "side",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Select 'left' or 'right'.",
};
const YYAXIS_SIGNATURES: [BuiltinSignatureDescriptor; 2] = [
    BuiltinSignatureDescriptor {
        label: "yyaxis(side)",
        inputs: &[SIDE],
        outputs: &[],
    },
    BuiltinSignatureDescriptor {
        label: "yyaxis(ax, side)",
        inputs: &[YYAXIS_INPUT_AX, SIDE],
        outputs: &[],
    },
];
const YYAXIS_ERROR_INVALID_ARGUMENT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.YYAXIS.INVALID_ARGUMENT",
    identifier: Some("RunMat:yyaxis:InvalidArgument"),
    when: "Expected an optional axes target followed by left or right.",
    message: "yyaxis: invalid argument",
};

const YYAXIS_ERRORS: [BuiltinErrorDescriptor; 2] =
    [YYAXIS_ERROR_INVALID_ARGUMENT, YYAXIS_ERROR_TOO_MANY_OUTPUTS];

pub const YYAXIS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &YYAXIS_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &YYAXIS_ERRORS,
};

pub const YYAXIS_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.YYAXIS.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:yyaxis:TooManyOutputs"),
    when: "Any output is explicitly requested.",
    message: "yyaxis: too many output arguments",
};
