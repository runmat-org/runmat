use crate::*;

const INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "X",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Value to display in the Command Window.",
};
const SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "disp(X)",
    inputs: &[INPUT],
    outputs: &[],
}];
pub const DISP_ERROR_ARG_CONFIG: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DISP.ARG_CONFIG",
    identifier: None,
    when: "Too many input arguments are passed to disp.",
    message: "disp: too many input arguments",
};
pub const DISP_ERROR_GATHER: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DISP.GATHER",
    identifier: None,
    when: "Input value cannot be gathered onto the host for rendering.",
    message: "disp: failed to gather value for display",
};
pub const DISP_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DISP.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:disp:TooManyOutputs"),
    when: "An output is requested from disp.",
    message: "disp does not return output arguments",
};
pub const DISP_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        DISP_ERROR_ARG_CONFIG,
        DISP_ERROR_GATHER,
        DISP_ERROR_TOO_MANY_OUTPUTS,
    ],
};

/// Staged input validation for the unregistered `details` command.
#[doc(hidden)]
pub const DETAILS_ERROR_ARGUMENTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DETAILS.ARGUMENTS",
    identifier: Some("RunMat:details:ArgumentCount"),
    when: "The call does not supply exactly one value.",
    message: "details requires exactly one input argument",
};
#[doc(hidden)]
pub const DETAILS_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DETAILS.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:details:TooManyOutputs"),
    when: "The call requests one or more output values.",
    message: "details does not return output arguments",
};

/// The staged descriptor is compiled for the private Runtime binding witness.
/// It is not in the catalog entry table, name resolver, or completion data.
#[doc(hidden)]
pub const DETAILS_STAGED_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "details(A)",
        inputs: &[BuiltinParamDescriptor {
            name: "A",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Array whose details are displayed.",
        }],
        outputs: &[],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::HiddenInternal,
    errors: &[DETAILS_ERROR_ARGUMENTS, DETAILS_ERROR_TOO_MANY_OUTPUTS],
};

const INTEGER_INPUTS: [BuiltinIntegerInputCapability; 1] = [BuiltinIntegerInputCapability {
    name: "X", classes: &ALL_INTEGER_CLASSES,
    availability: BuiltinIntegerInputAvailability::Documented,
    scalar_double: BuiltinIntegerScalarDoubleRule::NotApplicable,
    notes: "Every integer class is formatted from exact authoritative storage, including 64-bit extrema and integer members nested in supported containers.",
}];
pub const DISP_INTEGER_CAPABILITIES: [BuiltinIntegerCapabilityDescriptor; 1] = [BuiltinIntegerCapabilityDescriptor {
    form: "disp(X)", inputs: &INTEGER_INPUTS,
    computation_domain: BuiltinIntegerComputationDomain::Structural,
    output_class: BuiltinIntegerOutputClassRule::NotApplicable,
    overflow: BuiltinIntegerOverflowRule::NotApplicable,
    backend: BuiltinIntegerBackendRule::GatherFallback,
    overload: BuiltinIntegerOverloadKind::FunctionSpecific,
    notes: "No-output host rendering sink. Resident integer values gather exactly through the provider before decimal formatting; no provider output is created.",
}];
