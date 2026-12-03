use super::*;

pub(super) const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "B = cast(A, newtype)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "A",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Numeric, logical, char or half array, real or complex, on the host, a GPU or a distributed owner.",
                },
                BuiltinParamDescriptor {
                    name: "newtype",
                    ty: BuiltinParamType::StringScalar,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Lowercase class name: \"double\", \"single\", \"half\", \"int8\", \"int16\", \"int32\", \"int64\", \"uint8\", \"uint16\", \"uint32\", \"uint64\", \"logical\" or \"char\".",
                },
            ],
            outputs: &[BuiltinParamDescriptor {
                name: "B",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "A converted to newtype, with the size, residency and complexity of A.",
            }],
        },
        BuiltinSignatureDescriptor {
            label: "B = cast(A, \"like\", p)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "A",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Numeric, logical, char or half array, real or complex.",
                },
                BuiltinParamDescriptor {
                    name: "like",
                    ty: BuiltinParamType::StringScalar,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "The keyword \"like\". The name-value form cast(A, like=p) is the same call.",
                },
                BuiltinParamDescriptor {
                    name: "p",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Prototype whose class, sparsity, complexity, GPU residency and distribution B takes.",
                },
            ],
            outputs: &[BuiltinParamDescriptor {
                name: "B",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "A with the class and sparsity of p; complex unless both A and p are real.",
            }],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.CAST.INVALID_ARGUMENT",
            identifier: Some("RunMat:cast:InvalidArgument"),
            when: "The call is not cast(A, newtype) or cast(A, \"like\", p).",
            message: "Expected cast(A, newtype) or cast(A, \"like\", p).",
        },
        BuiltinErrorDescriptor {
            code: "RM.CAST.INVALID_CLASS_NAME",
            identifier: Some("RunMat:cast:InvalidClassName"),
            when: "newtype is not a character vector or string scalar.",
            message: "newtype must be text naming a class.",
        },
        BuiltinErrorDescriptor {
            code: "RM.CAST.UNSUPPORTED_CLASS",
            identifier: Some("RunMat:cast:UnsupportedClass"),
            when: "newtype is not one of the supported lowercase class names.",
            message: "Unsupported data type.",
        },
        BuiltinErrorDescriptor {
            code: "RM.CAST.INVALID_INPUT",
            identifier: Some("RunMat:cast:InvalidInput"),
            when: "A is not numeric, logical, char or half.",
            message: "A must be numeric, logical, char or half.",
        },
        BuiltinErrorDescriptor {
            code: "RM.CAST.INVALID_PROTOTYPE",
            identifier: Some("RunMat:cast:InvalidPrototype"),
            when: "p is not numeric, logical, char or half.",
            message: "p must be numeric, logical, char or half.",
        },
        BuiltinErrorDescriptor {
            code: "RM.CAST.DISTRIBUTED_PROTOTYPE",
            identifier: Some("RunMat:cast:DistributedPrototype"),
            when: "p is distributed and A is not.",
            message: "Converting a non-distributed A to a distributed prototype requires distributed construction.",
        },
        BuiltinErrorDescriptor {
            code: "RM.CAST.RUNTIME_CONTEXT",
            identifier: Some("RunMat:cast:RuntimeContextUnavailable"),
            when: "No runtime context is selected.",
            message: "cast requires a selected runtime context.",
        },
    ],
};
