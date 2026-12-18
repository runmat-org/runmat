use crate::*;
mod contract;
mod documentation;
mod inference;
mod selectors;
#[cfg(test)]
mod tests;
pub use contract::*;
pub use selectors::*;
pub const TESTSUITE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "testsuite" },
    category: "testing",
    documentation: documentation::DOCUMENTATION,
    descriptor: &TESTSUITE_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer,
        )),
        compatibility: BuiltinCompatibility::RunMat,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            runmat_types::EffectKind::EnvironmentRead,
            runmat_types::EffectKind::FilesystemRead,
            runmat_types::EffectKind::HostCallback,
            runmat_types::EffectKind::MaySuspend,
            runmat_types::EffectKind::MayThrow,
            runmat_types::EffectKind::Unknown,
        ],
        capabilities: &[
            runmat_types::CapabilityRequirement::HostRuntime,
            runmat_types::CapabilityRequirement::Filesystem,
        ],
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
    integer_capabilities: &TESTSUITE_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: false,
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &TESTSUITE_CATALOG_ENTRY,
    &HAS_NAME_CATALOG_ENTRY,
    &HAS_PROCEDURE_NAME_CATALOG_ENTRY,
    &HAS_BASE_FOLDER_CATALOG_ENTRY,
    &HAS_TAG_CATALOG_ENTRY,
    &SELECTOR_AND_CATALOG_ENTRY,
    &SELECTOR_OR_CATALOG_ENTRY,
    &SELECTOR_NOT_CATALOG_ENTRY,
    &SELECT_IF_CATALOG_ENTRY,
    &FROM_FOLDER_CATALOG_ENTRY,
    &FROM_FILE_CATALOG_ENTRY,
    &FROM_CLASS_CATALOG_ENTRY,
    &CONTAINS_SUBSTRING_CATALOG_ENTRY,
    &STARTS_WITH_SUBSTRING_CATALOG_ENTRY,
    &ENDS_WITH_SUBSTRING_CATALOG_ENTRY,
    &MATCHES_CONSTRAINT_CATALOG_ENTRY,
    &IS_SUBSET_OF_CATALOG_ENTRY,
    &TEST_RESULT_TABLE_CATALOG_ENTRY,
    &ASSUME_FAIL_CATALOG_ENTRY,
    &VERIFY_FAIL_CATALOG_ENTRY,
];
