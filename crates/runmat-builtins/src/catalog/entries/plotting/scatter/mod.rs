use crate::*;
mod contract;
mod documentation;
mod inference;
pub use contract::*;
pub const SCATTER_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "scatter" },
    category: "plotting",
    documentation: documentation::DOCUMENTATION,
    descriptor: &SCATTER_DESCRIPTOR,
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
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: runmat_types::ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &SCATTER_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: true,
};
pub const SWARMCHART_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity {name: "swarmchart"},
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("swarmchart"),
        keywords: &["scatter","density","jitter"],examples: &[crate::BuiltinExample::checked("Spread repeated samples","h = swarmchart([1 1 1],[2 2 3]);","assert(isgraphics(h,'scatter'));",crate::BuiltinExampleHarness::BrowserGraphics)],

        summary: "Spread points horizontally according to the distribution of Y at each X.",
        description: "Pass equal-length numeric vectors and optional scatter marker sizes, colors and styles. RunMat groups finite samples by X and estimates density on the host. The returned Scatter object retains the input coordinates. Table inputs, multiple series and custom jitter settings are not supported.",
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &SWARMCHART_DESCRIPTOR,
    integer_capabilities: &[BuiltinIntegerCapabilityDescriptor{
        form:"h = swarmchart(integer_X, integer_Y [, integer_S, integer_C], ...)",
        notes:"Coordinates keep their native storage. Density and marker positions use floating-point values on the host.",
        ..SCATTER_INTEGER_CAPABILITIES[0]
    }],
    ..SCATTER_CATALOG_ENTRY
};
pub const BUBBLECHART_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity {name: "bubblechart"},
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("bubblechart"),
        keywords: &["scatter","size","area"],examples: &[crate::BuiltinExample::checked("Scale bubbles by area","h = bubblechart([1 2 3],[3 4 9],[2 5 8]);","assert(isequal(h.SizeData(:),[2;5;8]));",crate::BuiltinExampleHarness::BrowserGraphics)],

        summary: "Plot a numeric series with bubble areas scaled by a third variable.",
        description: "Supply X and Y vectors and a finite scalar or vector of sizes. Areas vary linearly between diameters of 3 and 50 points within the series. Read or replace SizeData on the BubbleChart handle to inspect or change the original sizes. Table inputs, multiple series and axis-wide size limits are not supported.",
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &BUBBLECHART_DESCRIPTOR,
    integer_capabilities: &[BuiltinIntegerCapabilityDescriptor{
        form:"h = bubblechart(integer_X, integer_Y, integer_S, ...)",
        notes:"Coordinates keep their native storage. Bubble areas use floating-point values on the host.",
        ..SCATTER_INTEGER_CAPABILITIES[0]
    }],
    ..SCATTER_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &SCATTER_CATALOG_ENTRY,
    &SWARMCHART_CATALOG_ENTRY,
    &BUBBLECHART_CATALOG_ENTRY,
];
