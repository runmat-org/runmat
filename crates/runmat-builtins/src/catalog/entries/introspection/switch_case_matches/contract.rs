use crate::*;

const SWITCH_CASE_MATCHES_OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "tf",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Match result; the executor branches when it is nonempty and all nonzero.",
}];

const SWITCH_CASE_MATCHES_INPUTS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "switchValue",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Value of the switch expression.",
    },
    BuiltinParamDescriptor {
        name: "caseValue",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Value of one case expression; a cell array matches when any element matches.",
    },
];

const SWITCH_CASE_MATCHES_SIGNATURES: [BuiltinSignatureDescriptor; 1] =
    [BuiltinSignatureDescriptor {
        label: "tf = __runmat_switch_case_matches__(switchValue, caseValue)",
        inputs: &SWITCH_CASE_MATCHES_INPUTS,
        outputs: &SWITCH_CASE_MATCHES_OUTPUT,
    }];

pub const SWITCH_CASE_MATCHES_ERRORS: [BuiltinErrorDescriptor; 0] = [];

pub const SWITCH_CASE_MATCHES_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &SWITCH_CASE_MATCHES_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::HiddenInternal,
    errors: &SWITCH_CASE_MATCHES_ERRORS,
};
