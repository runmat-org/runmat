use crate::*;
pub const VALIDATE_STRING_INTEGER_CAPABILITIES: [BuiltinIntegerCapabilityDescriptor; 0] = [];
pub const VALIDATE_STRING_ERROR_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.VALIDATE_STRING.OUTPUTS",
    identifier: Some("RunMat:validatestring:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "validatestring: too many output arguments",
};
pub const VALIDATE_STRING_ERROR_USAGE: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.VALIDATE_STRING.USAGE",
    identifier: Some("MATLAB:validatestring:invalidArgument"),
    when: "validStrings, funcName, varName or argIdx is malformed, or there are too few or too many inputs.",
    message: "validatestring: invalid argument",
};
pub const VALIDATE_STRING_ERROR_UNRECOGNIZED: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.VALIDATE_STRING.UNRECOGNIZED",
    identifier: Some("MATLAB:unrecognizedStringChoice"),
    when: "The text matches no valid value. With funcName the identifier is MATLAB:<funcName>:unrecognizedStringChoice.",
    message: "Expected input to match one of these values:\n\n'cm', 'm'\n\nThe input, 'mi', did not match any of the valid values.",
};
pub const VALIDATE_STRING_ERROR_AMBIGUOUS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.VALIDATE_STRING.AMBIGUOUS",
    identifier: Some("MATLAB:ambiguousStringChoice"),
    when: "The text partly matches several valid values and they are not all extensions of the shortest.",
    message: "Expected input to match one of these values:\n\n'showcase', 'show up'\n\nThe input, show, matched more than one valid value.",
};
pub const VALIDATE_STRING_ERROR_TYPE: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.VALIDATE_STRING.INVALID_TYPE",
    identifier: Some("MATLAB:invalidType"),
    when: "str is not a character vector or string scalar.",
    message:
        "Expected input to be one of these types:\n\nchar, string\n\nInstead its type was double.",
};
const TEXT_CONTROL: BuiltinParamType = BuiltinParamType::Any;
pub const VALIDATE_STRING_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "matchedStr = validatestring(str, validStrings, funcName, varName, argIdx)",
        inputs: &[
            BuiltinParamDescriptor {
                name: "str",
                ty: TEXT_CONTROL,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "Text to validate: a string scalar or character vector.",
            },
            BuiltinParamDescriptor {
                name: "validStrings",
                ty: TEXT_CONTROL,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "Valid values: a string array or a cell array of character vectors.",
            },
            BuiltinParamDescriptor {
                name: "funcName",
                ty: TEXT_CONTROL,
                arity: BuiltinParamArity::Optional,
                default: None,
                description: "Function name for the error identifier, or argIdx when it is the only trailing input.",
            },
            BuiltinParamDescriptor {
                name: "varName",
                ty: TEXT_CONTROL,
                arity: BuiltinParamArity::Optional,
                default: None,
                description: "Input name used in error messages.",
            },
            BuiltinParamDescriptor {
                name: "argIdx",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Optional,
                default: None,
                description: "Position of the input in the argument list, a positive integer.",
            },
        ],
        outputs: &[BuiltinParamDescriptor {
            name: "matchedStr",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "The matched valid value: a string scalar for a string array of valid values, otherwise a character vector.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        VALIDATE_STRING_ERROR_OUTPUTS,
        VALIDATE_STRING_ERROR_USAGE,
        VALIDATE_STRING_ERROR_UNRECOGNIZED,
        VALIDATE_STRING_ERROR_AMBIGUOUS,
        VALIDATE_STRING_ERROR_TYPE,
    ],
};
