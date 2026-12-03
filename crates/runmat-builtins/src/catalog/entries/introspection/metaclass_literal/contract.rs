use crate::*;
const METACLASS_LITERAL_OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "mc",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "meta.class value of the named class, or an empty 0x0 meta.class array when no such class exists.",
}];
const METACLASS_LITERAL_INPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "class_name",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Class name.",
}];
const METACLASS_LITERAL_SIGNATURES: [BuiltinSignatureDescriptor; 1] =
    [BuiltinSignatureDescriptor {
        label: "mc = metaclass_literal(class_name)",
        inputs: &METACLASS_LITERAL_INPUTS,
        outputs: &METACLASS_LITERAL_OUTPUT,
    }];
pub const METACLASS_LITERAL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &METACLASS_LITERAL_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::HiddenInternal,
    errors: &[
        METACLASS_LITERAL_ERROR_ARITY,
        METACLASS_LITERAL_ERROR_OUTPUTS,
    ],
};
pub const METACLASS_LITERAL_ERROR_ARITY: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.METACLASS_LITERAL.ARITY",
    identifier: Some("RunMat:METACLASS_LITERAL:Arity"),
    when: "The number of inputs does not match the fixed signature.",
    message: "metaclass_literal: expected 1 input arguments",
};
pub const METACLASS_LITERAL_ERROR_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.METACLASS_LITERAL.OUTPUTS",
    identifier: Some("RunMat:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "metaclass_literal: at most one output is supported",
};
pub const METACLASS_LITERAL_INTEGER_CAPABILITIES: [BuiltinIntegerCapabilityDescriptor; 1] = [
    BuiltinIntegerCapabilityDescriptor {
        form: "scalar integer textual controls",
        inputs: &[
            BuiltinIntegerInputCapability {
                name: "textual controls",
                classes: &ALL_INTEGER_CLASSES,
                availability: BuiltinIntegerInputAvailability::RunMatOnly,
                scalar_double: BuiltinIntegerScalarDoubleRule::Allowed,
                notes: "Existing scalar Value::Int controls are formatted using exact decimal_string, without f64 conversion. Integer arrays and device storage are rejected."
            }
        ],
        computation_domain: BuiltinIntegerComputationDomain::Structural,
        output_class: BuiltinIntegerOutputClassRule::NotApplicable,
        overflow: BuiltinIntegerOverflowRule::NotApplicable,
        backend: BuiltinIntegerBackendRule::HostOnly,
        overload: BuiltinIntegerOverloadKind::ScalarOnly,
        notes: "Preserves the legacy scalar-to-text conversion; no integer numerical result or gather fallback."
    }
];
