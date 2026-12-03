use crate::*;
use runmat_types::{CallInference, CallRequest, CapabilityRequirement, EffectKind};

mod documentation;

const OBJECT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "obj",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A Figure, Axes, app control or handle object.",
};
const PROPERTY: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "propname",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The property to observe, such as 'Value', 'Text' or 'Visible'.",
};
const VALUE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "propvalue",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The value that ends the wait.",
};
const ERRORS: &[BuiltinErrorDescriptor] = &[
    BuiltinErrorDescriptor {
        code: "RM.WAITFOR.ARGUMENTS",
        identifier: Some("RunMat:waitfor:InvalidArguments"),
        when: "The call has no inputs, more than three inputs, or a first input that is neither a graphics handle nor a handle object.",
        message: "waitfor: invalid arguments",
    },
    BuiltinErrorDescriptor {
        code: "RM.WAITFOR.OUTPUTS",
        identifier: Some("RunMat:waitfor:TooManyOutputs"),
        when: "The caller requests an output.",
        message: "waitfor returns no outputs",
    },
    BuiltinErrorDescriptor {
        code: "RM.WAITFOR.PROPERTY",
        identifier: Some("RunMat:waitfor:PropertyUnavailable"),
        when: "An Axes property value that the wait compares, such as a limit or tick label, cannot be read from a committed scene. An invalid property name does not raise this error: the wait stays blocked until the object is deleted or the run is cancelled.",
        message: "waitfor: property unavailable",
    },
    BuiltinErrorDescriptor {
        code: "RM.WAITFOR.OBJECT",
        identifier: Some("RunMat:waitfor:UnsupportedObject"),
        when: "The object is a menu or grid layout option, which waitfor cannot observe yet.",
        message: "waitfor: object type cannot be observed",
    },
];
const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "waitfor(obj)",
            inputs: &[OBJECT],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "waitfor(obj, propname)",
            inputs: &[OBJECT, PROPERTY],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "waitfor(obj, propname, propvalue)",
            inputs: &[OBJECT, PROPERTY, VALUE],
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
    if !(1..=3).contains(&request.arguments.len()) {
        diagnostics.push(argument_error(
            "RM-CATALOG-WAITFOR-ARITY",
            "waitfor accepts an object and an optional property and value",
            0,
        ));
    }
    if request
        .outputs
        .requested
        .known_count()
        .is_some_and(|count| count != 0)
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-WAITFOR-OUTPUT",
            "waitfor returns no outputs",
            0,
        ));
    }
    finish_fixed_outputs(entry, request, Vec::new(), diagnostics)
}

pub const WAITFOR_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "waitfor" },
    category: "plotting",
    documentation: documentation::DOCUMENTATION,
    descriptor: &DESCRIPTOR,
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
            EffectKind::HostCallback,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        capabilities: &[CapabilityRequirement::UserInterface],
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
        execution_stack: runmat_types::ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&WAITFOR_CATALOG_ENTRY];
