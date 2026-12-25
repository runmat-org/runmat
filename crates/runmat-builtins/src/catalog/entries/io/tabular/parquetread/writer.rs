use crate::*;
use runmat_types::{CapabilityRequirement, EffectKind, ExecutionStackRequirement};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ParquetWriteControl {
    VariableCompression,
    VariableEncoding,
    VariableNames,
    RowGroupHeights,
    Version,
}

impl ParquetWriteControl {
    pub fn parse(text: &str) -> Option<Self> {
        use ParquetWriteControl::*;
        [
            ("VariableCompression", VariableCompression),
            ("VariableEncoding", VariableEncoding),
            ("VariableNames", VariableNames),
            ("RowGroupHeights", RowGroupHeights),
            ("Version", Version),
        ]
        .into_iter()
        .find_map(|(label, control)| text.eq_ignore_ascii_case(label).then_some(control))
    }
}

const FILE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "filename",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Destination Parquet file.",
};
const TABLE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "T",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Table or timetable to encode.",
};
const NAME: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "name",
    ty: BuiltinParamType::PropertyName,
    arity: BuiltinParamArity::Required,
    default: None,
    description:
        "VariableCompression, VariableEncoding, VariableNames, RowGroupHeights, or Version.",
};
const VALUE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "value",
    ty: BuiltinParamType::PropertyValue,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Setting for the selected option.",
};

pub const PARQUETWRITE_IO_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PARQUETWRITE.IO",
    identifier: Some("RunMat:parquetwrite:WriteFailed"),
    when: "The selected filesystem refuses to stage or publish the output.",
    message: "parquetwrite: selected table file write failed",
};
const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "parquetwrite(filename, T)",
            inputs: &[FILE, TABLE],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "parquetwrite(filename, T, Name, Value, ...)",
            inputs: &[
                FILE,
                TABLE,
                NAME,
                VALUE,
                BuiltinParamDescriptor {
                    name: "options",
                    ty: BuiltinParamType::NameValuePairs,
                    arity: BuiltinParamArity::Variadic,
                    default: None,
                    description: "Additional name-value pairs.",
                },
            ],
            outputs: &[],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        PARQUETWRITE_IO_ERROR,
        BuiltinErrorDescriptor {
            code: "RM.PARQUETWRITE.ARGUMENT",
            identifier: Some("RunMat:parquetwrite:InvalidArgument"),
            when: "Input data, options, or the requested output count is not supported.",
            message: "parquetwrite: invalid argument",
        },
        BuiltinErrorDescriptor {
            code: "RM.PARQUETWRITE.ENCODE",
            identifier: Some("RunMat:parquetwrite:EncodeFailed"),
            when: "The Parquet encoder cannot serialize a batch.",
            message: "parquetwrite: Parquet encoding failed",
        },
    ],
};

pub const PARQUETWRITE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "parquetwrite",
    },
    category: "io/tabular",
    documentation: documentation::DOCUMENTATION,
    descriptor: &DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::Filesystem,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::EnvironmentRead,
            EffectKind::FilesystemWrite,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        capabilities: &[CapabilityRequirement::Filesystem],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::Host,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};

fn infer(
    request: &runmat_types::CallRequest,
    entry: &BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    use crate::catalog::inference::argument_error;
    use runmat_types::*;
    let count = request.arguments.len();
    let mut diagnostics = Vec::new();
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-PARQUETWRITE-ARITY",
            "parquetwrite requires a filename, table, and complete name-value pairs",
            0,
        ));
    }
    for index in (2..count).step_by(2) {
        if request
            .literals
            .literal_string_at(index)
            .is_some_and(|name| ParquetWriteControl::parse(&name).is_none())
        {
            diagnostics.push(argument_error(
                "RM-CATALOG-PARQUETWRITE-OPTION",
                "unsupported parquetwrite option",
                index,
            ));
        }
    }
    let mut contract = CallContract::fixed(Vec::new());
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut inferred = infer_call(&contract, request);
    inferred.diagnostics.extend(diagnostics);
    inferred
}

#[path = "write_documentation.rs"]
mod documentation;
