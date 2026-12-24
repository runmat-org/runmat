use crate::*;

mod contract;
mod documentation;
mod inference;

pub use contract::*;

pub const HEATMAP_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "heatmap" },
    category: "plotting",
    documentation: documentation::DOCUMENTATION,
    descriptor: &HEATMAP_DESCRIPTOR,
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
            runmat_types::EffectKind::EnvironmentRead,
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
        residency: BuiltinResidencyPolicy::GatherToHost,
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
    extensions: &HEATMAP_EXTENSIONS,
    integer_capabilities: &HEATMAP_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: true,
};

pub const CONFUSIONCHART_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity {
        name: "confusionchart",
    },
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("confusionchart"),
        keywords: &["classification", "confusion matrix", "normalization"],
        summary: "Display counts by true class and predicted class.",
        description: concat!(
    "Pass two label vectors or a square matrix of counts with optional class labels. ",
    "Rows represent true classes. Columns represent predictions. ",
    "Set Normalization to absolute, row-normalized, column-normalized or total-normalized. ",
    "Read NormalizedValues to inspect the displayed matrix. ",
    "Pass a figure first or set Parent when creating the chart. ",
    "RowSummary and ColumnSummary show correct and incorrect predictions by class. ",
    "Both accept off, absolute or total-normalized. Use row-normalized for RowSummary or column-normalized for ColumnSummary to show percentages within each class.",
 ),
        examples: &[BuiltinExample::checked(
            "Compare counts with row fractions",
            "cm = confusionchart([2 1;0 4]); cm.Normalization = 'row-normalized';",
            "assert(isequal(cm.NormalizedValues,[2/3 1/3;0 1]));",
            BuiltinExampleHarness::BrowserGraphics,
        )],
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &CONFUSIONCHART_DESCRIPTOR,
    extensions: &[],
    integer_capabilities: &[],
    ..HEATMAP_CATALOG_ENTRY
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] =
    &[&HEATMAP_CATALOG_ENTRY, &CONFUSIONCHART_CATALOG_ENTRY];
