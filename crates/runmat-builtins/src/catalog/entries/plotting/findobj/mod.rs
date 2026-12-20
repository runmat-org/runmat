use crate::*;

mod contract;
mod documentation;
mod inference;
#[cfg(test)]
mod tests;

pub use contract::*;

pub const FINDOBJ_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "findobj" },
    category: "plotting",
    documentation: documentation::DOCUMENTATION,
    descriptor: &FINDOBJ_DESCRIPTOR,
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
    extensions: &FINDOBJ_EXTENSIONS,
    integer_capabilities: &FINDOBJ_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: true,
};

pub const FINDALL_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
    identity:BuiltinCatalogIdentity{name:"findall"},
    provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
    descriptor:&FINDALL_DESCRIPTOR,
    documentation:BuiltinDocumentation{
        authority:BuiltinDocumentationAuthority::Catalog,title:Some("findall"),
        summary:"Search graphics objects including lines with hidden handles.",
        description:"Use the same roots, depth controls and property filters as findobj. The search includes line handles whose HandleVisibility is off or callback. App control searches use the same discovery rules as findobj.",
        status:Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    ..FINDOBJ_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] =
    &[&FINDOBJ_CATALOG_ENTRY, &FINDALL_CATALOG_ENTRY];
