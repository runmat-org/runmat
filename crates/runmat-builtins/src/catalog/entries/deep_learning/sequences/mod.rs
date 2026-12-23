//! Cartesian combinations and host sequence padding.

use crate::*;
use runmat_types::{CallInference, CallRequest, EffectKind, ExecutionStackRequirement};

mod contract;
mod documentation;
mod inference;
mod minibatch_queue;
mod options;
mod pad_inference_options;
mod progress_monitor;
#[cfg(test)]
mod tests;

pub use contract::{
    COMBVEC_DESCRIPTOR, COMBVEC_EXTENSIONS, COMBVEC_INTEGER_CAPABILITIES,
    COMBVEC_INTEGER_EXTENSION, PADSEQUENCES_DESCRIPTOR, PADSEQUENCES_INTEGER_CAPABILITIES,
    SEQUENCE_INVALID_INPUT,
};
pub use minibatch_queue::MINIBATCHQUEUE_CLASS;
pub use options::{PadBooleanKeyword, PadDirection, PadLengthKeyword, PadOptionKey};
pub use progress_monitor::{TRAINING_MONITOR_OPTIONS, TRAINING_PROGRESS_MONITOR_CLASS};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &COMBVEC_CATALOG_ENTRY,
    &PADSEQUENCES_CATALOG_ENTRY,
    &minibatch_queue::QUEUE,
    &minibatch_queue::HASDATA,
    &minibatch_queue::NEXT,
    &minibatch_queue::RESET,
    &minibatch_queue::SHUFFLE,
    &minibatch_queue::PARTITION,
    &progress_monitor::MONITOR_ENTRY,
    &progress_monitor::RECORD_METRICS,
    &progress_monitor::UPDATE_INFO,
    &progress_monitor::GROUP_SUB_PLOT,
    &progress_monitor::MONITOR_YSCALE,
    &progress_monitor::EXPORT_PLOT,
    &progress_monitor::SET_METRICS,
    &progress_monitor::SET_INFO,
    &progress_monitor::SET_VISIBLE,
    &progress_monitor::SET_PROGRESS,
    &progress_monitor::SET_STATUS,
    &progress_monitor::SET_XLABEL,
    &progress_monitor::STOP_CALLBACK,
    &progress_monitor::DIGIT_TRAIN,
];

pub const COMBVEC_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "combvec" },
    category: "deep_learning",
    documentation: documentation::COMBVEC,
    descriptor: &COMBVEC_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::combvec as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
        capabilities: &[],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::GatherToHost,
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
    extensions: &COMBVEC_EXTENSIONS,
    integer_capabilities: &COMBVEC_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: false,
};

pub const PADSEQUENCES_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "padsequences",
    },
    category: "deep_learning",
    documentation: documentation::PADSEQUENCES,
    descriptor: &PADSEQUENCES_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::padsequences as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
        capabilities: &[],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::GatherToHost,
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
    integer_capabilities: &PADSEQUENCES_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: false,
};
