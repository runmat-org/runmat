use crate::*;
pub const ZIP_INTEGER_AUDIT: BuiltinIntegerAuditDescriptor = BuiltinIntegerAuditDescriptor {
    kind: BuiltinIntegerAuditKind::NotApplicable, canonical_builtin: None,
    notes: "Text inputs and controls reject numeric host/resident values before filesystem, network, or accelerator access.",
};
pub const ZIP_ERROR_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.ZIP.OUTPUTS",
    identifier: Some("RunMat:zip:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "zip: too many output arguments",
};
pub const ZIP_ERROR_RUNTIME: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.ZIP.RUNTIME",
    identifier: Some("RunMat:zip:RuntimeError"),
    when: "Input admission, filesystem, codec, or transport execution fails.",
    message: "zip: operation failed",
};

pub const ZIP_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "value = zip(zipfilename, filenames, rootfolder)",
        inputs: &[
            BuiltinParamDescriptor {
                name: "zipfilename",
                ty: BuiltinParamType::StringScalar,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "Archive to create.",
            },
            BuiltinParamDescriptor {
                name: "filenames",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "File paths, folder, or wildcard pattern.",
            },
            BuiltinParamDescriptor {
                name: "rootfolder",
                ty: BuiltinParamType::StringScalar,
                arity: BuiltinParamArity::Optional,
                default: None,
                description: "Base folder for relative input paths.",
            },
        ],
        outputs: &[BuiltinParamDescriptor {
            name: "value",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Column cell array of character paths.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[ZIP_ERROR_OUTPUTS, ZIP_ERROR_RUNTIME],
};
