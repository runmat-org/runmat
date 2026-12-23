use crate::*;
const OUTPUT: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "names",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Identifiers in the input text container.",
    },
    BuiltinParamDescriptor {
        name: "modified",
        ty: BuiltinParamType::LogicalArray,
        arity: BuiltinParamArity::Optional,
        default: None,
        description: "True for each changed name.",
    },
];
const INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "text",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Character vector, cell array of character vectors or string array.",
    },
    BuiltinParamDescriptor {
        name: "options",
        ty: BuiltinParamType::NameValuePairs,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "ReplacementStyle and Prefix name-value pairs.",
    },
];
const SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "[names, modified] = matlab.lang.makeValidName(text, Name, Value, ...)",
    inputs: INPUTS,
    outputs: OUTPUT,
}];
pub const MAKE_VALID_NAME_ERROR_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.MAKE_VALID_NAME.INVALID_INPUT",
    identifier: Some("RunMat:makeValidName:InvalidInput"),
    when: "Input is not text-compatible or cell elements are not text scalars.",
    message: "matlab.lang.makeValidName: input must be text or a cell array of text",
};

pub const MAKE_VALID_NAME_ERROR_INVALID_OPTION: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.MAKE_VALID_NAME.INVALID_OPTION",
    identifier: Some("RunMat:makeValidName:InvalidOption"),
    when: "A name-value option is missing or invalid.",
    message: "matlab.lang.makeValidName: invalid name-value option",
};

pub const MAKE_VALID_NAME_ERROR_INTERNAL: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.MAKE_VALID_NAME.INTERNAL",
    identifier: Some("RunMat:makeValidName:Internal"),
    when: "Internal string, cell, or character array construction failed.",
    message: "matlab.lang.makeValidName: internal error",
};

const ERRORS: [BuiltinErrorDescriptor; 4] = [
    MAKE_VALID_NAME_ERROR_INVALID_INPUT,
    MAKE_VALID_NAME_ERROR_INVALID_OPTION,
    MAKE_VALID_NAME_ERROR_INTERNAL,
    MAKE_VALID_NAME_ERROR_TOO_MANY_OUTPUTS,
];

pub const MAKE_VALID_NAME_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: SIGNATURES,
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &ERRORS,
};

pub const MAKE_VALID_NAME_INTEGER_AUDIT: BuiltinIntegerAuditDescriptor =
    BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "matlab.lang.makeValidName accepts host text names and options only. All eight integer classes and provider-resident numeric values reject without implicit text conversion, gather, or provider access.",
    };

pub const MAKE_VALID_NAME_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.MAKE_VALID_NAME.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:makeValidName:TooManyOutputs"),
    when: "More than two outputs are requested.",
    message: "matlab.lang.makeValidName: too many output arguments",
};
