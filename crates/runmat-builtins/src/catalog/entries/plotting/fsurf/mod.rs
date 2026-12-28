use crate::*;
mod contract;
mod documentation;
mod inference;
pub use contract::*;
pub const FSURF_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "fsurf" },
    category: "plotting",
    documentation: documentation::DOCUMENTATION,
    descriptor: &FSURF_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            runmat_types::EffectKind::UserInterface,
            runmat_types::EffectKind::HostCallback,
            runmat_types::EffectKind::MaySuspend,
            runmat_types::EffectKind::MayThrow,
            runmat_types::EffectKind::Unknown,
        ],
        capabilities: &[runmat_types::CapabilityRequirement::UserInterface],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Optional,
        residency: BuiltinResidencyPolicy::Dynamic,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Dynamic,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: runmat_types::ExecutionStackRequirement::Process,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &FSURF_EXTENSIONS,
    integer_capabilities: &FSURF_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: true,
};
pub const FMESH_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "h = fmesh(f)",
            ..FSURF_DESCRIPTOR.signatures[0]
        },
        BuiltinSignatureDescriptor {
            label: "h = fmesh(f, xyinterval)",
            ..FSURF_DESCRIPTOR.signatures[1]
        },
        BuiltinSignatureDescriptor {
            label: "h = fmesh(fx, fy, fz)",
            ..FSURF_DESCRIPTOR.signatures[2]
        },
        BuiltinSignatureDescriptor {
            label: "h = fmesh(fx, fy, fz, uvinterval)",
            ..FSURF_DESCRIPTOR.signatures[3]
        },
        BuiltinSignatureDescriptor {
            label: "h = fmesh(___, Name, Value, ...)",
            ..FSURF_DESCRIPTOR.signatures[4]
        },
        BuiltinSignatureDescriptor {
            label: "h = fmesh(ax, ___)",
            ..FSURF_DESCRIPTOR.signatures[5]
        },
    ],
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.FMESH.INVALID_ARGUMENT",
            identifier: Some("RunMat:fmesh:InvalidArgument"),
            message: "fmesh: invalid argument",
            ..FSURF_ERROR_INVALID_ARGUMENT
        },
        BuiltinErrorDescriptor {
            code: "RM.FMESH.EVALUATION",
            identifier: Some("RunMat:fmesh:EvaluationFailed"),
            message: "fmesh: function evaluation failed",
            ..FSURF_ERROR_EVALUATION
        },
        BuiltinErrorDescriptor {
            code: "RM.FMESH.INTERNAL",
            identifier: Some("RunMat:fmesh:Internal"),
            message: "fmesh: internal operation failed",
            ..FSURF_ERROR_INTERNAL
        },
        COORDINATE_ERROR_TOO_MANY_OUTPUTS,
    ],
    ..FSURF_DESCRIPTOR
};

pub const FMESH_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "fmesh" },
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("fmesh"),
        slug: Some("fmesh"),
        keywords: &["wireframe", "parametric surface", "function mesh"],
        related: &["fsurf", "mesh"],
        summary: "Draw a wireframe by sampling a function of two variables.",
        description: "Pass one function for height or three functions for the x, y and z coordinates. The default grid spans −5 to 5 on both axes. Supply two bounds for both axes or four bounds for separate intervals. MeshDensity sets the number of samples per direction from 2 through 400. RunMat evaluates scalar samples on a fixed grid.",
        examples: &[BuiltinExample::checked("Plot a saddle", "h = fmesh(@(x,y) x.^2-y.^2, [-1 1], 'MeshDensity', 9);", "assert(get(h,'MeshDensity') == 9);", BuiltinExampleHarness::BrowserGraphics)],
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &FMESH_DESCRIPTOR,
    integer_capabilities: &[
        BuiltinIntegerCapabilityDescriptor { form: "h = fmesh(f, integer_xyinterval)", ..FSURF_INTEGER_CAPABILITIES[0] },
        BuiltinIntegerCapabilityDescriptor { form: "h = fmesh(..., 'MeshDensity', integer_density)", ..FSURF_INTEGER_CAPABILITIES[1] },
        BuiltinIntegerCapabilityDescriptor { form: "h = fmesh(integer_ax, ...)", ..FSURF_INTEGER_CAPABILITIES[2] },
        BuiltinIntegerCapabilityDescriptor { form: "h = fmesh(f_returning_integer, ...)", ..FSURF_INTEGER_CAPABILITIES[3] },
        BuiltinIntegerCapabilityDescriptor { form: "h = fmesh(..., property_name, integer_property_value)", ..FSURF_INTEGER_CAPABILITIES[4] },
    ],
    ..FSURF_CATALOG_ENTRY
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&FMESH_CATALOG_ENTRY, &FSURF_CATALOG_ENTRY];
