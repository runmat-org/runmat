use super::WriteStructOption;
use super::{XmlDiagnosticKind, XmlOperation};
use crate::*;
use runmat_types::{CapabilityRequirement, EffectKind, ExecutionStackRequirement};

const STRUCTURE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "S",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Structure to serialize.",
};
const FILE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "filename",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Destination in the active filesystem provider.",
};
const NAME: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "name",
    ty: BuiltinParamType::PropertyName,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "FileType, PrettyPrint, StructNodeName, AttributeSuffix, or PreserveInfAndNaN.",
};
const VALUE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "value",
    ty: BuiltinParamType::PropertyValue,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A format, scalar text, or logical option value.",
};
const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "writestruct(S, filename)",
            inputs: &[STRUCTURE, FILE],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "writestruct(S, filename, Name, Value, ...)",
            inputs: &[STRUCTURE, FILE, NAME, VALUE],
            outputs: &[],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        error(
            "RM.WRITESTRUCT.ARGUMENT",
            XmlDiagnosticKind::InvalidArgument,
            "The structure, filename, input count, or output count is invalid.",
        ),
        error(
            "RM.WRITESTRUCT.OPTION",
            XmlDiagnosticKind::InvalidOption,
            "A name-value option or format is invalid.",
        ),
        error(
            "RM.WRITESTRUCT.PROJECTION",
            XmlDiagnosticKind::Projection,
            "A field cannot be serialized in the selected format.",
        ),
        error(
            "RM.WRITESTRUCT.IO",
            XmlDiagnosticKind::Io,
            "The selected filesystem refuses the write or its authority is revoked.",
        ),
        error(
            "RM.WRITESTRUCT.CANCELLED",
            XmlDiagnosticKind::Cancelled,
            "The session cancels serialization or I/O.",
        ),
        error(
            "RM.WRITESTRUCT.EXECUTION",
            XmlDiagnosticKind::Execution,
            "The execution service fails during cooperation.",
        ),
    ],
};

const fn error(
    code: &'static str,
    kind: XmlDiagnosticKind,
    when: &'static str,
) -> BuiltinErrorDescriptor {
    super::diagnostics::error(
        code,
        XmlOperation::WriteStruct.identifier(kind),
        when,
        "writestruct: export failed",
    )
}

pub const WRITESTRUCT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "writestruct",
    },
    category: "io/repl_fs",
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
    if count < 2 || !count.is_multiple_of(2) {
        diagnostics.push(argument_error(
            "RM-CATALOG-WRITESTRUCT-ARITY",
            "writestruct requires a structure, filename, and complete name-value pairs",
            0,
        ));
    }
    if request
        .arguments
        .first()
        .is_some_and(|fact| !matches!(fact.kind, ValueKindFact::Unknown | ValueKindFact::Struct(_)))
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-WRITESTRUCT-STRUCT",
            "first input must be a structure",
            0,
        ));
    }
    super::inference::input(request, 1, &mut diagnostics);
    for index in (2..count).step_by(2) {
        super::inference::input(request, index, &mut diagnostics);
        if request
            .literals
            .literal_string_at(index)
            .is_some_and(|name| WriteStructOption::from_name(&name).is_none())
        {
            diagnostics.push(argument_error(
                "RM-CATALOG-WRITESTRUCT-OPTION",
                "unsupported writestruct option",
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

mod documentation;
