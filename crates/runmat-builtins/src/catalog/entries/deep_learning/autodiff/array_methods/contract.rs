use crate::*;

const BINARY_INPUTS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "lhs",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Host dlarray or admitted numeric/logical left operand.",
    },
    BuiltinParamDescriptor {
        name: "rhs",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Host dlarray or admitted numeric/logical right operand.",
    },
];
const SUM_INPUTS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "X",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Host or provider-resident real single or double dlarray. Host logical data convert to double.",
    },
    BuiltinParamDescriptor {
        name: "dim",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Optional,
        default: None,
        description: "Positive integer dimension to reduce, or 'all' to reduce every element. Without it, the first non-singleton dimension is reduced. Provider-resident data with multiple nonsingleton dimensions require 'all'.",
    },
];
const OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "Y",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Host dlarray retaining the admitted result class, shape, Format, and Labels.",
}];

pub const INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DEEP_LEARNING.INVALID_INPUT",
    identifier: Some("RunMat:deepLearning:InvalidInput"),
    when: "An operand has unsupported class/storage, its shapes are incompatible, a sum selector is unsupported, or more than one output is requested.",
    message: "dlarray method received invalid input",
};
pub const UNSUPPORTED: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DEEP_LEARNING.UNSUPPORTED",
    identifier: Some("RunMat:deepLearning:Unsupported"),
    when: "The method is asked to operate on provider-resident dlarray Data without resident tape kernels.",
    message: "provider-resident dlarray arithmetic is not available in this host tape",
};
const ERRORS: [BuiltinErrorDescriptor; 2] = [INVALID_INPUT, UNSUPPORTED];

macro_rules! method_descriptor {
    ($constant:ident, $label:literal, $inputs:expr) => {
        pub const $constant: BuiltinDescriptor = BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor {
                label: $label,
                inputs: $inputs,
                outputs: &OUTPUT,
            }],
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::MethodOnly,
            errors: &ERRORS,
        };
    };
}
method_descriptor!(
    DLARRAY_PLUS_DESCRIPTOR,
    "Y = dlarray.plus(lhs, rhs)",
    &BINARY_INPUTS
);
method_descriptor!(
    DLARRAY_MINUS_DESCRIPTOR,
    "Y = dlarray.minus(lhs, rhs)",
    &BINARY_INPUTS
);
method_descriptor!(
    DLARRAY_TIMES_DESCRIPTOR,
    "Y = dlarray.times(lhs, rhs)",
    &BINARY_INPUTS
);
method_descriptor!(
    DLARRAY_RDIVIDE_DESCRIPTOR,
    "Y = dlarray.rdivide(lhs, rhs)",
    &BINARY_INPUTS
);
method_descriptor!(
    DLARRAY_MTIMES_DESCRIPTOR,
    "Y = dlarray.mtimes(lhs, rhs)",
    &BINARY_INPUTS
);
const DLARRAY_INPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "X",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "dlarray.",
}];
pub const DLARRAY_DIMS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "dimLabels = dims(X)",
        inputs: &DLARRAY_INPUT,
        outputs: &[BuiltinParamDescriptor {
            name: "dimLabels",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Character vector of dimension labels; empty for an unformatted dlarray.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[INVALID_INPUT],
};
pub const DLARRAY_EXTRACTDATA_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "Y = extractdata(X)",
        inputs: &DLARRAY_INPUT,
        outputs: &[BuiltinParamDescriptor {
            name: "Y",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Numeric array with the class and size of the dlarray data.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[INVALID_INPUT],
};
pub const DLARRAY_SUM_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "Y = sum(X, dim)",
        inputs: &SUM_INPUTS,
        outputs: &[BuiltinParamDescriptor {
            name: "Y",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "dlarray with extent 1 along the reduced dimension (scalar for 'all'), retaining the real floating class, Format and residency.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[
        INVALID_INPUT,
        BuiltinErrorDescriptor {
            when: "The resident input requires 'all' or its provider does not support native reduction.",
            message: "The resident dlarray does not support this reduction",
            ..UNSUPPORTED
        },
    ],
};

const INTEGER_OPERAND: [BuiltinIntegerInputCapability; 1] = [BuiltinIntegerInputCapability {
    name: "operand",
    classes: &ALL_INTEGER_CLASSES,
    availability: BuiltinIntegerInputAvailability::Rejected,
    scalar_double: BuiltinIntegerScalarDoubleRule::NotApplicable,
    notes: "Native integer payloads are rejected before any f64 arithmetic conversion; explicit double or single conversion is required. Logical payloads are admitted separately as 0/1 double data.",
}];
pub const INTEGER_CAPABILITIES: [BuiltinIntegerCapabilityDescriptor; 1] =
    [BuiltinIntegerCapabilityDescriptor {
        form: "dlarray.method(integer_operand)",
        inputs: &INTEGER_OPERAND,
        computation_domain: BuiltinIntegerComputationDomain::FunctionSpecific,
        output_class: BuiltinIntegerOutputClassRule::FunctionSpecific,
        overflow: BuiltinIntegerOverflowRule::NotApplicable,
        backend: BuiltinIntegerBackendRule::HostOnly,
        overload: BuiltinIntegerOverloadKind::Multiple,
        notes: "All six current host autodiff methods reject native integer operands; no exact integer array is silently widened.",
    }];
