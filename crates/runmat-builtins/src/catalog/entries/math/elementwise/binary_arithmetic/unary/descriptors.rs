use crate::*;

pub(super) const INPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "A",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Numeric, logical, character, symbolic or overloaded object operand.",
}];
pub(super) const OUTPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "C", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None,
    description: "Unary arithmetic result; numeric inputs preserve size and class, logical and character inputs promote to double.",
}];

pub const UPLUS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "C = uplus(A)",
        inputs: INPUTS,
        outputs: OUTPUTS,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.UPLUS.UNSUPPORTED_INPUT",
            identifier: Some("RunMat:uplus:UnsupportedInput"),
            when: "Input has no numeric fallback or registered unary method.",
            message: "uplus: input has no supported unary arithmetic implementation",
        },
        BuiltinErrorDescriptor {
            code: "RM.UPLUS.TOO_MANY_OUTPUTS",
            identifier: Some("RunMat:uplus:TooManyOutputs"),
            when: "More than one output is requested.",
            message: "uplus: expected at most one output",
        },
    ],
};
pub const UMINUS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "C = uminus(A)",
        inputs: INPUTS,
        outputs: OUTPUTS,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.UMINUS.UNSUPPORTED_INPUT",
            identifier: Some("RunMat:uminus:UnsupportedInput"),
            when: "Input has no numeric fallback or registered unary method.",
            message: "uminus: input has no supported unary arithmetic implementation",
        },
        BuiltinErrorDescriptor {
            code: "RM.UMINUS.TOO_MANY_OUTPUTS",
            identifier: Some("RunMat:uminus:TooManyOutputs"),
            when: "More than one output is requested.",
            message: "uminus: expected at most one output",
        },
    ],
};
