use crate::*;

pub const SYMAMD_INTEGER_INPUTS: [BuiltinIntegerInputCapability; 1] =
    [BuiltinIntegerInputCapability {
        name: "A",
        classes: &crate::catalog::integer::ALL_INTEGER_CLASSES,
        availability: BuiltinIntegerInputAvailability::Documented,
        scalar_double: BuiltinIntegerScalarDoubleRule::NotApplicable,
        notes:
            "Integer matrices contribute their exact zero/nonzero structure to the graph ordering.",
    }];
pub const SYMAMD_INTEGER_CAPABILITIES: [BuiltinIntegerCapabilityDescriptor; 1] =
    [BuiltinIntegerCapabilityDescriptor {
        form: "p = symamd(integer_A)",
        inputs: &SYMAMD_INTEGER_INPUTS,
        computation_domain: BuiltinIntegerComputationDomain::Structural,
        output_class: BuiltinIntegerOutputClassRule::Double,
        overflow: BuiltinIntegerOverflowRule::NotApplicable,
        backend: BuiltinIntegerBackendRule::GatherFallback,
        overload: BuiltinIntegerOverloadKind::FunctionSpecific,
        notes: "Adjacency is derived with exact integer zero tests and the result is a one-based double permutation vector. Resident inputs are gathered for host ordering.",
    }];

pub const SYMAMD_OUTPUT: [BuiltinParamDescriptor; 2] = [BuiltinParamDescriptor {
    name: "p",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Permutation row vector (1-based indices) from symmetric approximate minimum degree ordering.",
}, BuiltinParamDescriptor {
    name: "stats", ty: BuiltinParamType::NumericArray, arity: BuiltinParamArity::Optional,
    default: None, description: "Ordering and input statistics.",
}];

pub const SYMAMD_INPUTS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "A",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Input matrix.",
    },
    BuiltinParamDescriptor {
        name: "knobs",
        ty: BuiltinParamType::NumericScalar,
        arity: BuiltinParamArity::Optional,
        default: None,
        description: "Dense vertex threshold as a fraction of matrix order.",
    },
];

pub const SYMAMD_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "[p, stats] = symamd(A, knobs)",
    inputs: &SYMAMD_INPUTS,
    outputs: &SYMAMD_OUTPUT,
}];

pub const SYMAMD_ERROR_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.SYMAMD.INVALID_INPUT",
    identifier: Some("RunMat:symamd:InvalidInput"),
    when: "Input shape/type cannot be interpreted as a numeric or logical square matrix.",
    message: "symamd: invalid input",
};

pub const SYMAMD_ERROR_INTERNAL: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.SYMAMD.INTERNAL",
    identifier: Some("RunMat:symamd:Internal"),
    when: "Runtime fails while constructing intermediate tensors or adjacency structures.",
    message: "symamd: internal runtime failure",
};

pub const SYMAMD_ERRORS: [BuiltinErrorDescriptor; 2] =
    [SYMAMD_ERROR_INVALID_INPUT, SYMAMD_ERROR_INTERNAL];

pub const SYMAMD_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &SYMAMD_SIGNATURES,
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &SYMAMD_ERRORS,
};
