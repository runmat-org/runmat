use crate::*;
pub const VALIDATE_ATTRIBUTES_INTEGER_CAPABILITIES: [BuiltinIntegerCapabilityDescriptor; 1] =
    [BuiltinIntegerCapabilityDescriptor {
        form: "validateattributes(integer_A, classes, attributes, ...)",
        inputs: &super::super::support::VALIDATOR_INTEGER_VALUE,
        computation_domain: BuiltinIntegerComputationDomain::Predicate,
        output_class: BuiltinIntegerOutputClassRule::NotApplicable,
        overflow: BuiltinIntegerOverflowRule::NotApplicable,
        backend: BuiltinIntegerBackendRule::GatherFallback,
        overload: BuiltinIntegerOverloadKind::FunctionSpecific,
        notes: "Class checks use the underlying integer class; sign, zero, range and integer-valued checks compare integer storage exactly.",
    }];
pub const VALIDATE_ATTRIBUTES_ERROR_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.VALIDATE_ATTRIBUTES.OUTPUTS",
    identifier: Some("RunMat:validateattributes:TooManyOutputs"),
    when: "An output is explicitly requested.",
    message: "validateattributes: too many output arguments",
};
pub const VALIDATE_ATTRIBUTES_ERROR_USAGE: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.VALIDATE_ATTRIBUTES.USAGE",
    identifier: Some("MATLAB:validateattributes:invalidArgument"),
    when: "The classes, attributes, funcName, varName or argIndex argument is malformed, an attribute name is unknown, or an attribute value is missing or invalid.",
    message: "validateattributes: invalid argument",
};
pub const VALIDATE_ATTRIBUTES_ERROR_TYPE: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.VALIDATE_ATTRIBUTES.INVALID_TYPE",
    identifier: Some("MATLAB:invalidType"),
    when: "A is not of any listed class. With funcName the identifier is MATLAB:<funcName>:invalidType.",
    message: "Expected input to be one of these types:\n\ndouble\n\nInstead its type was char.",
};
pub const VALIDATE_ATTRIBUTES_ERROR_ATTRIBUTE: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.VALIDATE_ATTRIBUTES.ATTRIBUTE",
    identifier: Some("MATLAB:expectedPositive"),
    when: "A fails an attribute. The identifier names the attribute (MATLAB:expectedScalar, MATLAB:incorrectSize, MATLAB:notLess, ...); with funcName it is MATLAB:<funcName>:<key>.",
    message: "Expected input to be positive.",
};
const TEXT_CONTROL: BuiltinParamType = BuiltinParamType::Any;
pub const VALIDATE_ATTRIBUTES_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "validateattributes(A, classes, attributes, funcName, varName, argIndex)",
        inputs: &[
            super::super::support::VALUE,
            BuiltinParamDescriptor {
                name: "classes",
                ty: TEXT_CONTROL,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "Valid classes: a character vector, cell array of character vectors or string array; empty accepts any class.",
            },
            BuiltinParamDescriptor {
                name: "attributes",
                ty: TEXT_CONTROL,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "Attributes: a cell array (names with their numeric values) or a string array of names.",
            },
            BuiltinParamDescriptor {
                name: "funcName",
                ty: TEXT_CONTROL,
                arity: BuiltinParamArity::Optional,
                default: None,
                description: "Function name for the error identifier, or argIndex when it is the only trailing input.",
            },
            BuiltinParamDescriptor {
                name: "varName",
                ty: TEXT_CONTROL,
                arity: BuiltinParamArity::Optional,
                default: None,
                description: "Input name used in error messages.",
            },
            BuiltinParamDescriptor {
                name: "argIndex",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Optional,
                default: None,
                description: "Position of the input in the argument list, a positive integer.",
            },
        ],
        outputs: &[],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        VALIDATE_ATTRIBUTES_ERROR_OUTPUTS,
        VALIDATE_ATTRIBUTES_ERROR_USAGE,
        VALIDATE_ATTRIBUTES_ERROR_TYPE,
        VALIDATE_ATTRIBUTES_ERROR_ATTRIBUTE,
        super::super::support::VALIDATION_ERROR_DOWNLOAD,
        super::super::support::VALIDATION_ERROR_DOWNLOAD_PAYLOAD,
    ],
};
