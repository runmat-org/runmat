use crate::*;
const OUTPUT: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "names",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Distinct names in the input text container.",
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
        name: "excludedOrSelected",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Optional,
        default: None,
        description: "Names to reserve or positions to change.",
    },
    BuiltinParamDescriptor {
        name: "maxStringLength",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Optional,
        default: None,
        description: "Maximum length in UTF-16 code units.",
    },
];
const SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "[names, modified] = matlab.lang.makeUniqueStrings(text, excludedOrSelected, maxStringLength)",
    inputs: INPUTS,
    outputs: OUTPUT,
}];
pub const MAKE_UNIQUE_STRINGS_ERROR_INVALID_INPUT: BuiltinErrorDescriptor =
    BuiltinErrorDescriptor {
        code: "RM.MAKE_UNIQUE_STRINGS.INVALID_INPUT",
        identifier: Some("RunMat:makeUniqueStrings:InvalidInput"),
        when: "Input is not text-compatible or cell elements are not text scalars.",
        message: "matlab.lang.makeUniqueStrings: input must be text or a cell array of text",
    };

pub const MAKE_UNIQUE_STRINGS_ERROR_INVALID_OPTION: BuiltinErrorDescriptor =
    BuiltinErrorDescriptor {
        code: "RM.MAKE_UNIQUE_STRINGS.INVALID_OPTION",
        identifier: Some("RunMat:makeUniqueStrings:InvalidOption"),
        when: "The selection or length is invalid, or a suffix cannot fit.",
        message: "matlab.lang.makeUniqueStrings: invalid selection or length limit",
    };

pub const MAKE_UNIQUE_STRINGS_ERROR_INTERNAL: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.MAKE_UNIQUE_STRINGS.INTERNAL",
    identifier: Some("RunMat:makeUniqueStrings:Internal"),
    when: "Internal string, cell, or character array construction failed.",
    message: "matlab.lang.makeUniqueStrings: internal error",
};

const ERRORS: [BuiltinErrorDescriptor; 4] = [
    MAKE_UNIQUE_STRINGS_ERROR_INVALID_INPUT,
    MAKE_UNIQUE_STRINGS_ERROR_INVALID_OPTION,
    MAKE_UNIQUE_STRINGS_ERROR_INTERNAL,
    MAKE_UNIQUE_STRINGS_ERROR_TOO_MANY_OUTPUTS,
];

pub const MAKE_UNIQUE_STRINGS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: SIGNATURES,
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &ERRORS,
};

pub const MAKE_UNIQUE_STRINGS_INTEGER_AUDIT: BuiltinIntegerAuditDescriptor =
    BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "Text transformation. Host integers can specify positions and length limits. The names themselves must be text.",
    };

pub const MAKE_UNIQUE_STRINGS_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor =
    BuiltinErrorDescriptor {
        code: "RM.MAKE_UNIQUE_STRINGS.TOO_MANY_OUTPUTS",
        identifier: Some("RunMat:makeUniqueStrings:TooManyOutputs"),
        when: "More than two outputs are requested.",
        message: "matlab.lang.makeUniqueStrings: too many output arguments",
    };
