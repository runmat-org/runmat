use crate::*;
mod contract;
mod documentation;
mod inference;
#[cfg(test)]
mod tests;
pub use contract::*;
pub const ISGRAPHICS_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "isgraphics" },
    category: "plotting",
    documentation: documentation::DOCUMENTATION,
    descriptor: &ISGRAPHICS_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            runmat_types::EffectKind::UserInterface,
            runmat_types::EffectKind::MayThrow,
        ],
        capabilities: &[runmat_types::CapabilityRequirement::UserInterface],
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
    extensions: &ISGRAPHICS_EXTENSIONS,
    integer_capabilities: &ISGRAPHICS_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: true,
};
pub const ISHGHANDLE_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
    identity:BuiltinCatalogIdentity{name:"ishghandle"},
    provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
    descriptor:&ISHGHANDLE_DESCRIPTOR,

    documentation:BuiltinDocumentation{
        authority:BuiltinDocumentationAuthority::Catalog,title:Some("ishghandle"),
        keywords: &["graphics","handle","validity"],examples: &[crate::BuiltinExample::checked("Check a figure handle","f = figure; ok = ishghandle(f);","assert(ok);",crate::BuiltinExampleHarness::BrowserGraphics)],

        summary:"Test whether graphics handles are valid.",
        description:"Return a logical mask with one result for each numeric handle. Deleted graphics handles return false.",
        status:Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    ..ISGRAPHICS_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] =
    &[&ISHGHANDLE_CATALOG_ENTRY, &ISGRAPHICS_CATALOG_ENTRY];
