use crate::*;
use runmat_types::{CallInference, CallRequest, CapabilityRequirement, EffectKind};

mod documentation;

const FIGURE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "fig",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The Figure to move.",
};
const LOCATION: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "location",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A predefined position or a real two-element pixel offset.",
};
const INTEGER_OFFSET: BuiltinIntegerInputCapability = BuiltinIntegerInputCapability {
    name: "location",
    classes: &ALL_INTEGER_CLASSES,
    availability: BuiltinIntegerInputAvailability::Documented,
    scalar_double: BuiltinIntegerScalarDoubleRule::NotApplicable,
    notes: "Both elements must fit the signed 32-bit native coordinate range.",
};
const INTEGER_CAPABILITIES: &[BuiltinIntegerCapabilityDescriptor] = &[
    integer_offset_capability("movegui(integer_location)"),
    integer_offset_capability("movegui(fig, integer_location)"),
];

const fn integer_offset_capability(form: &'static str) -> BuiltinIntegerCapabilityDescriptor {
    BuiltinIntegerCapabilityDescriptor {
        form,
        inputs: &[INTEGER_OFFSET],
        computation_domain: BuiltinIntegerComputationDomain::Structural,
        output_class: BuiltinIntegerOutputClassRule::NotApplicable,
        overflow: BuiltinIntegerOverflowRule::Error,
        backend: BuiltinIntegerBackendRule::HostOnly,
        overload: BuiltinIntegerOverloadKind::StructuralParameter,
        notes: "RunMat checks the native coordinate range before converting the elements.",
    }
}
pub const MOVEGUI_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.MOVEGUI.INVALID_INPUT",
    identifier: Some("RunMat:movegui:InvalidInput"),
    when: "The call accepts at most two inputs and an explicit target must select a Figure.",
    message: "movegui: invalid inputs",
};
pub const MOVEGUI_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.MOVEGUI.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:movegui:TooManyOutputs"),
    when: "The caller requests an output.",
    message: "movegui returns no outputs",
};
const ERRORS: &[BuiltinErrorDescriptor] = &[
    MOVEGUI_INVALID_INPUT,
    MOVEGUI_TOO_MANY_OUTPUTS,
    BuiltinErrorDescriptor {
        code: "RM.MOVEGUI.INVALID_LOCATION",
        identifier: Some("RunMat:movegui:InvalidLocation"),
        when: "The name is unknown or the offset is not a finite real two-element vector.",
        message: "movegui: invalid location",
    },
    BuiltinErrorDescriptor {
        code: "RM.MOVEGUI.UNAVAILABLE",
        identifier: Some("RunMat:graphics:NativeWindowPlacementUnavailable"),
        when: "The selected host does not offer native Figure placement.",
        message: "The selected graphics host does not support native Figure placement.",
    },
    BuiltinErrorDescriptor {
        code: "RM.MOVEGUI.PLACEMENT",
        identifier: Some("RunMat:graphics:NativeWindowPlacement"),
        when: "The window owner cannot apply or confirm the move.",
        message: "Could not confirm native Figure placement.",
    },
];
pub const MOVEGUI_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "movegui",
            inputs: &[],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "movegui(fig)",
            inputs: &[FIGURE],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "movegui(location)",
            inputs: &[LOCATION],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "movegui(fig, location)",
            inputs: &[FIGURE, LOCATION],
            outputs: &[],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: ERRORS,
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    use crate::catalog::inference::{argument_error, finish_fixed_outputs};
    let mut diagnostics = Vec::new();
    if request.arguments.len() > 2 {
        diagnostics.push(argument_error(
            "RM-CATALOG-MOVEGUI-ARITY",
            "movegui accepts at most two inputs",
            2,
        ));
    }
    if request
        .outputs
        .requested
        .known_count()
        .is_some_and(|count| count != 0)
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-MOVEGUI-OUTPUT",
            "movegui returns no outputs",
            0,
        ));
    }
    finish_fixed_outputs(entry, request, Vec::new(), diagnostics)
}

pub const MOVEGUI_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "movegui" },
    category: "plotting",
    documentation: documentation::DOCUMENTATION,
    descriptor: &MOVEGUI_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::UserInterface,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        capabilities: &[CapabilityRequirement::UserInterface],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeOnly,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::Host,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: runmat_types::ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: true,
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&MOVEGUI_CATALOG_ENTRY];
