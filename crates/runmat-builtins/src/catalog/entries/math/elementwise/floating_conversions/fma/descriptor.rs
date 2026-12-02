use super::*;

pub(super) const OPERAND: &str =
    "Real single, double or half scalar, vector, matrix or N-D array, on the host or a GPU.";

pub(super) const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "X = fma(A, B, C)",
        inputs: &[
            BuiltinParamDescriptor {
                name: "A",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: OPERAND,
            },
            BuiltinParamDescriptor {
                name: "B",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: OPERAND,
            },
            BuiltinParamDescriptor {
                name: "C",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: OPERAND,
            },
        ],
        outputs: &[BuiltinParamDescriptor {
            name: "X",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "A.*B+C rounded once, half if any operand is half, otherwise single if any operand is single, otherwise double.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.FMA.INVALID_INPUT",
            identifier: Some("RunMat:fma:InvalidInput"),
            when: "An operand is not a real single, double or half array (logical, char, integer, complex, sparse or another class).",
            message: "Operands must be real single, double or half arrays.",
        },
        BuiltinErrorDescriptor {
            code: "RM.FMA.SIZE_MISMATCH",
            identifier: Some("RunMat:fma:SizeMismatch"),
            when: "The operand sizes are not compatible for implicit expansion.",
            message: "Operand sizes must be compatible.",
        },
        BuiltinErrorDescriptor {
            code: "RM.FMA.TOO_MANY_OUTPUTS",
            identifier: Some("RunMat:fma:TooManyOutputs"),
            when: "More than one output is requested.",
            message: "fma returns one output.",
        },
    ],
};
