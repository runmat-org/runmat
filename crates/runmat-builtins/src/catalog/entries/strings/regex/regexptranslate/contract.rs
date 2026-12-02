use crate::*;
const OP: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "op",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Operation: 'escape', 'wildcard' or 'flexible'.",
};
const STR: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "str",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Text to translate: a character vector, a cell array of character vectors or a string array.",
};
const INPUTS: [BuiltinParamDescriptor; 2] = [OP, STR];
const FLEXIBLE_INPUTS: [BuiltinParamDescriptor; 3] = [
    OP,
    STR,
    BuiltinParamDescriptor {
        name: "expression",
        ty: BuiltinParamType::StringScalar,
        arity: BuiltinParamArity::Required,
        default: None,
        description:
            "Regular expression whose matches in str are replaced with the expression text.",
    },
];
const OUTPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "newStr",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Translated text with the class and size of str.",
}];
const SIGNATURES: [BuiltinSignatureDescriptor; 2] = [
    BuiltinSignatureDescriptor {
        label: "newStr = regexptranslate(op, str)",
        inputs: &INPUTS,
        outputs: &OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "newStr = regexptranslate('flexible', str, expression)",
        inputs: &FLEXIBLE_INPUTS,
        outputs: &OUTPUTS,
    },
];
pub const REGEXPTRANSLATE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};
pub const REGEXPTRANSLATE_EXTENSIONS: [BuiltinExtensionDescriptor; 0] = [];
const INTEGER_TEXT_INPUTS: [BuiltinIntegerInputCapability; 1] = [BuiltinIntegerInputCapability {
    name: "op/str/expression",
    classes: &[],
    availability: BuiltinIntegerInputAvailability::Rejected,
    scalar_double: BuiltinIntegerScalarDoubleRule::NotApplicable,
    notes: "Every input is text; integer values are rejected.",
}];
pub const REGEXPTRANSLATE_INTEGER_CAPABILITIES: [BuiltinIntegerCapabilityDescriptor; 1] =
    [BuiltinIntegerCapabilityDescriptor {
        form: "newStr = regexptranslate(op, str)",
        inputs: &INTEGER_TEXT_INPUTS,
        computation_domain: BuiltinIntegerComputationDomain::Structural,
        output_class: BuiltinIntegerOutputClassRule::NotApplicable,
        overflow: BuiltinIntegerOverflowRule::NotApplicable,
        backend: BuiltinIntegerBackendRule::HostOnly,
        overload: BuiltinIntegerOverloadKind::FunctionSpecific,
        notes: "Text translation only; no integer input form.",
    }];
