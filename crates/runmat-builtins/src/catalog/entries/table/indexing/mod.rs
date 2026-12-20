use crate::*;
use runmat_types::{CallInference, CallRequest};

mod categorical;
mod categories;
pub use categories::CategoryOperation;
mod descriptor;
mod dictionary_subsasgn;
mod dictionary_subsref;
mod inference;
mod integer;
mod nominal;
mod object_functions;
mod table_subsasgn;
mod table_subsref;
#[cfg(test)]
mod tests;

pub use descriptor::*;
pub use integer::*;

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &dictionary_subsasgn::ENTRY,
    &dictionary_subsref::ENTRY,
    &table_subsasgn::ENTRY,
    &table_subsref::ENTRY,
    &nominal::ADDLEVELS_ENTRY,
    &nominal::DROPLEVELS_ENTRY,
    &nominal::GETLABELS_ENTRY,
    &nominal::GETLEVELS_ENTRY,
    &nominal::ISLEVEL_ENTRY,
    &nominal::ISUNDEFINED_ENTRY,
    &nominal::LEVELCOUNTS_ENTRY,
    &nominal::MERGELEVELS_ENTRY,
    &nominal::REORDERLEVELS_ENTRY,
    &nominal::SETLABELS_ENTRY,
    &nominal::SUBSREF_ENTRY,
    &categorical::NOMINAL_SUBSASGN_ENTRY,
    &categorical::CATEGORICAL_SUBSREF_ENTRY,
    &categorical::CATEGORICAL_SUBSASGN_ENTRY,
    &categorical::CATEGORIES_ENTRY,
    &categories::COUNTCATS_ENTRY,
    &categories::REORDERCATS_ENTRY,
    &categories::RENAMECATS_ENTRY,
    &categories::MERGECATS_ENTRY,
    &categories::REMOVECATS_ENTRY,
    &categories::ADDCATS_ENTRY,
    &object_functions::CONFIGURE_ENTRY,
    &object_functions::CONFIGURED_ENTRY,
    &object_functions::TYPES_ENTRY,
    &object_functions::KEYS_ENTRY,
    &object_functions::VALUES_ENTRY,
    &object_functions::LOOKUP_ENTRY,
    &object_functions::INSERT_ENTRY,
    &object_functions::REMOVE_ENTRY,
    &object_functions::ENTRIES_ENTRY,
    &object_functions::ISKEY_ENTRY,
    &object_functions::NUMENTRIES_ENTRY,
    &object_functions::ISUNDEFINED_ENTRY,
];

const fn entry(
    provenance: BuiltinCatalogProvenance,
    name: &'static str,
    documentation: BuiltinDocumentation,
    descriptor: &'static BuiltinDescriptor,
    inference: fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
    assignment: bool,
    integer_capabilities: &'static [BuiltinIntegerCapabilityDescriptor],
) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry {
        audience: crate::BuiltinCatalogAudience::Public,
        provenance,
        identity: BuiltinCatalogIdentity { name },
        category: "table/indexing",
        documentation,
        descriptor,
        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::Complete,
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(inference)),
            compatibility: BuiltinCompatibility::Matlab,
            async_behavior: BuiltinAsyncBehavior::MaySuspend,
            purity: if assignment {
                BuiltinPurity::Impure
            } else {
                BuiltinPurity::DeterministicReadOnly
            },
            semantic_kind: BuiltinSemanticKind::General,
            workspace_effect: None,
            environment_effect: None,
            effects: &[
                runmat_types::EffectKind::MaySuspend,
                runmat_types::EffectKind::MayThrow,
            ],
            capabilities: &[],
        },
        placement: BuiltinPlacementContract {
            preparation: BuiltinOperandPreparation::RuntimeOwned,
            portability: BuiltinPortability::NativeAndWasm,
            accelerator: BuiltinAcceleratorPolicy::Forbidden,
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
        integer_capabilities,
        integer_audit: None,
        suppress_auto_output: false,
    }
}
