use crate::*;
const OUTPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "pat",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Host Unicode whitespace pattern.",
}];
const N: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "N",
    ty: BuiltinParamType::NumericScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Exact nonnegative whitespace count.",
}];
const RANGE: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "minCharacters",
        ty: BuiltinParamType::NumericScalar,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Inclusive nonnegative minimum.",
    },
    BuiltinParamDescriptor {
        name: "maxCharacters",
        ty: BuiltinParamType::NumericScalar,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Inclusive nonnegative maximum, or positive infinity.",
    },
];
const SIGNATURES: [BuiltinSignatureDescriptor; 3] = [
    BuiltinSignatureDescriptor {
        label: "pat = whitespacePattern",
        inputs: &[],
        outputs: &OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "pat = whitespacePattern(N)",
        inputs: &N,
        outputs: &OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "pat = whitespacePattern(minCharacters, maxCharacters)",
        inputs: &RANGE,
        outputs: &OUTPUTS,
    },
];
pub const WHITESPACE_PATTERN_ERROR_ARGUMENT_COUNT: BuiltinErrorDescriptor =
    BuiltinErrorDescriptor {
        code: "RM.WHITESPACE_PATTERN.ARGUMENT_COUNT",
        identifier: Some("RunMat:whitespacePattern:ArgumentCount"),
        when: "More than two count arguments are supplied.",
        message: "whitespacePattern: expected zero, one, or two input arguments",
    };
pub const WHITESPACE_PATTERN_ERROR_INVALID_COUNT: BuiltinErrorDescriptor = BuiltinErrorDescriptor { code: "RM.WHITESPACE_PATTERN.INVALID_COUNT",
 identifier: Some("RunMat:whitespacePattern:InvalidCount"),
 when: "A count is not a supported nonnegative integer-valued scalar, or an explicit GPU count is supplied.",
 message: "whitespacePattern: invalid character count" };
pub const WHITESPACE_PATTERN_ERROR_INVALID_RANGE: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.WHITESPACE_PATTERN.INVALID_RANGE",
    identifier: Some("RunMat:whitespacePattern:InvalidRange"),
    when: "The minimum exceeds the maximum.",
    message: "whitespacePattern: minCharacters must not exceed maxCharacters",
};
pub const WHITESPACE_PATTERN_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor =
    BuiltinErrorDescriptor {
        code: "RM.WHITESPACE_PATTERN.TOO_MANY_OUTPUTS",
        identifier: Some("RunMat:whitespacePattern:TooManyOutputs"),
        when: "More than one output is requested.",
        message: "whitespacePattern: too many output arguments",
    };
pub const WHITESPACE_PATTERN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        WHITESPACE_PATTERN_ERROR_ARGUMENT_COUNT,
        WHITESPACE_PATTERN_ERROR_INVALID_COUNT,
        WHITESPACE_PATTERN_ERROR_INVALID_RANGE,
        WHITESPACE_PATTERN_ERROR_TOO_MANY_OUTPUTS,
    ],
};
const N_INTEGER: [BuiltinIntegerInputCapability; 1] = [BuiltinIntegerInputCapability {
    name: "N",
    classes: &ALL_INTEGER_CLASSES,
    availability: BuiltinIntegerInputAvailability::Documented,
    scalar_double: BuiltinIntegerScalarDoubleRule::Allowed,
    notes:
        "Every native integer class and integer-valued single/double scalar is accepted exactly.",
}];
const RANGE_INTEGER: [BuiltinIntegerInputCapability; 2] = [
    BuiltinIntegerInputCapability { name: "minCharacters",
 classes: &ALL_INTEGER_CLASSES,
 availability: BuiltinIntegerInputAvailability::Documented,
 scalar_double: BuiltinIntegerScalarDoubleRule::Allowed,
 notes: "Inclusive minimum is decoded exactly." },
    BuiltinIntegerInputCapability { name: "maxCharacters",
 classes: &ALL_INTEGER_CLASSES,
 availability: BuiltinIntegerInputAvailability::Documented,
 scalar_double: BuiltinIntegerScalarDoubleRule::Allowed,
 notes: "Inclusive maximum is decoded exactly. Positive host floating infinity separately means unbounded." },
];
pub const WHITESPACE_PATTERN_INTEGER_CAPABILITIES: [BuiltinIntegerCapabilityDescriptor; 2] = [
    BuiltinIntegerCapabilityDescriptor { form: "pat = whitespacePattern(integer_N)",
 inputs: &N_INTEGER,
 computation_domain: BuiltinIntegerComputationDomain::Structural,
 output_class: BuiltinIntegerOutputClassRule::NotApplicable,
 overflow: BuiltinIntegerOverflowRule::Error,
 backend: BuiltinIntegerBackendRule::HostOnly,
 overload: BuiltinIntegerOverloadKind::StructuralParameter,
 notes: "Exact count controls the host pattern. Automatic resident controls may gather. Explicit gpuArray controls reject." },
    BuiltinIntegerCapabilityDescriptor { form: "pat = whitespacePattern(integer_minCharacters, integer_maxCharacters)",
 inputs: &RANGE_INTEGER,
 computation_domain: BuiltinIntegerComputationDomain::Structural,
 output_class: BuiltinIntegerOutputClassRule::NotApplicable,
 overflow: BuiltinIntegerOverflowRule::Error,
 backend: BuiltinIntegerBackendRule::HostOnly,
 overload: BuiltinIntegerOverloadKind::StructuralParameter,
 notes: "Inclusive bounds are exact and ordered. Whitespace matching is greedy toward the maximum." },
];
