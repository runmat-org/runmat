use crate::*;

const IMPORT_FROM_OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "values",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "The whole design or module, or one value per name.",
}];

const IMPORT_FROM_INPUTS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "from",
        ty: BuiltinParamType::StringScalar,
        arity: BuiltinParamArity::Required,
        default: None,
        description:
            "The `.module`, `.part` or `.assembly` path, relative to the importing script.",
    },
    BuiltinParamDescriptor {
        name: "names",
        ty: BuiltinParamType::StringScalar,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "The exported names to read; none reads the whole file.",
    },
];

const IMPORT_FROM_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "[values] = __runmat_import_from(from, names)",
    inputs: &IMPORT_FROM_INPUTS,
    outputs: &IMPORT_FROM_OUTPUT,
}];

pub const IMPORT_FROM_ERRORS: [BuiltinErrorDescriptor; 1] = [BuiltinErrorDescriptor {
    code: "RM.IMPORT_FROM.NOT_RESOLVED",
    identifier: Some("RunMat:import:NotResolved"),
    when: "The file is missing or not a module, part or assembly, or a name is not one it exports or has no value in .m code.",
    message: "import: `<from>` has no `<name>`",
}];

pub const IMPORT_FROM_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &IMPORT_FROM_SIGNATURES,
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::HiddenInternal,
    errors: &IMPORT_FROM_ERRORS,
};

pub const DESIGN_RUN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "result = design_run(design, overrides)",
        inputs: &[
            BuiltinParamDescriptor {
                name: "design",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "An imported design.",
            },
            BuiltinParamDescriptor {
                name: "overrides",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Variadic,
                default: None,
                description: "Alternating public input names and literal values.",
            },
        ],
        outputs: &[BuiltinParamDescriptor {
            name: "result",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "A fresh design evaluated with these inputs.",
        }],
    }],
    completion_policy: BuiltinCompletionPolicy::Public,
    output_mode: BuiltinOutputMode::Fixed,
    errors: &IMPORT_FROM_ERRORS,
};
