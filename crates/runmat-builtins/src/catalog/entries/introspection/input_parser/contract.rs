use crate::*;

const INPUT_PARSER_OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "p",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "inputParser handle object.",
}];

const INPUT_PARSER_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "p = inputParser()",
    inputs: &[],
    outputs: &INPUT_PARSER_OUTPUT,
}];

const ADD_PARAMETER_OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "p",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Updated inputParser handle object.",
}];

const PARSER_INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "p",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "inputParser handle object.",
};
const NAME_INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "name",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Parameter name.",
};
const DEFAULT_INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "default",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Default value for the parameter.",
};
const VALIDATOR_INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "validationFcn",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Optional,
    default: None,
    description: "Function handle that accepts a supplied parameter value.",
};
const ADD_PARAMETER_INPUTS: [BuiltinParamDescriptor; 4] =
    [PARSER_INPUT, NAME_INPUT, DEFAULT_INPUT, VALIDATOR_INPUT];

const ADD_PARAMETER_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "p = addParameter(p, name, default, [validationFcn])",
    inputs: &ADD_PARAMETER_INPUTS,
    outputs: &ADD_PARAMETER_OUTPUT,
}];

const OPTIONAL_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "addOptional(p, name, default, [validationFcn])",
    inputs: &ADD_PARAMETER_INPUTS,
    outputs: &ADD_PARAMETER_OUTPUT,
}];

const REQUIRED_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "addRequired(p, name, [validationFcn])",
    inputs: &[PARSER_INPUT, NAME_INPUT, VALIDATOR_INPUT],
    outputs: &ADD_PARAMETER_OUTPUT,
}];

const PARSE_OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "p",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Updated inputParser handle object.",
}];

const PARSE_INPUTS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "p",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "inputParser handle object.",
    },
    BuiltinParamDescriptor {
        name: "nameValue",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Required arguments in registration order, followed by name-value pairs.",
    },
];

const PARSE_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "p = parse(p, arguments...)",
    inputs: &PARSE_INPUTS,
    outputs: &PARSE_OUTPUT,
}];

pub const INPUT_PARSER_ERROR_INVALID_PARSER: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.INPUTPARSER.INVALID_PARSER",
    identifier: Some("RunMat:inputParser:InvalidParser"),
    when: "The parser argument is not a valid inputParser handle.",
    message: "inputParser: expected a valid inputParser handle",
};

pub const INPUT_PARSER_ERROR_PARAMETER_NAME: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.INPUTPARSER.PARAMETER_NAME",
    identifier: Some("RunMat:inputParser:InvalidParameterName"),
    when: "A parameter name is not a character vector or string scalar.",
    message: "inputParser: parameter names must be text scalars",
};

pub const INPUT_PARSER_ERROR_DUPLICATE_PARAMETER: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.INPUTPARSER.DUPLICATE_PARAMETER",
    identifier: Some("RunMat:inputParser:DuplicateParameter"),
    when: "The same parameter name is registered more than once.",
    message: "inputParser: duplicate parameter name",
};

pub const INPUT_PARSER_ERROR_NAME_VALUE_PAIRS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.INPUTPARSER.NAME_VALUE_PAIRS",
    identifier: Some("RunMat:inputParser:NameValuePairs"),
    when: "The parse argument list does not contain complete name-value pairs.",
    message: "inputParser: expected name-value pairs",
};

pub const INPUT_PARSER_ERROR_UNKNOWN_PARAMETER: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.INPUTPARSER.UNKNOWN_PARAMETER",
    identifier: Some("RunMat:inputParser:UnknownParameter"),
    when: "A parsed name does not match any registered parameter.",
    message: "inputParser: unknown parameter name",
};

pub const INPUT_PARSER_ERROR_VALIDATION: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.INPUTPARSER.VALIDATION",
    identifier: Some("RunMat:inputParser:ValidationFailed"),
    when: "The validator is invalid or rejects the supplied parameter.",
    message: "inputParser: parameter validation failed",
};

const INPUT_PARSER_ERRORS: [BuiltinErrorDescriptor; 0] = [];
const ADD_PARAMETER_ERRORS: [BuiltinErrorDescriptor; 4] = [
    INPUT_PARSER_ERROR_VALIDATION,
    INPUT_PARSER_ERROR_INVALID_PARSER,
    INPUT_PARSER_ERROR_PARAMETER_NAME,
    INPUT_PARSER_ERROR_DUPLICATE_PARAMETER,
];
pub const INPUT_PARSER_ERROR_MISSING_REQUIRED: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.INPUTPARSER.MISSING_REQUIRED",
    identifier: Some("RunMat:inputParser:MissingRequired"),
    when: "A required positional value is missing.",
    message: "inputParser: missing required argument",
};

const PARSE_ERRORS: [BuiltinErrorDescriptor; 6] = [
    INPUT_PARSER_ERROR_MISSING_REQUIRED,
    INPUT_PARSER_ERROR_VALIDATION,
    INPUT_PARSER_ERROR_INVALID_PARSER,
    INPUT_PARSER_ERROR_PARAMETER_NAME,
    INPUT_PARSER_ERROR_NAME_VALUE_PAIRS,
    INPUT_PARSER_ERROR_UNKNOWN_PARAMETER,
];

pub const INPUT_PARSER_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &INPUT_PARSER_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &INPUT_PARSER_ERRORS,
};

pub const ADD_PARAMETER_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &ADD_PARAMETER_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &ADD_PARAMETER_ERRORS,
};

pub const ADD_OPTIONAL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &OPTIONAL_SIGNATURES,
    ..ADD_PARAMETER_DESCRIPTOR
};

pub const ADD_REQUIRED_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &REQUIRED_SIGNATURES,
    ..ADD_PARAMETER_DESCRIPTOR
};

pub const PARSE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &PARSE_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &PARSE_ERRORS,
};
