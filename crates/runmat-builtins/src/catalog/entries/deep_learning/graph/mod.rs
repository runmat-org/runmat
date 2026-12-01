//! Layer-graph construction and non-UI network metadata analysis.

use crate::*;
use runmat_types::{CallInference, CallRequest, EffectKind, ExecutionStackRequirement};

mod contract;
mod documentation;
mod inference;
#[cfg(test)]
mod tests;

pub use contract::{
    ADD_LAYERS_DESCRIPTOR, ANALYZE_NETWORK_DESCRIPTOR, ASSEMBLE_NETWORK_DESCRIPTOR,
    CONNECT_LAYERS_DESCRIPTOR, FIND_PLACEHOLDER_LAYERS_DESCRIPTOR, GRAPH_INVALID_INPUT, INITIALIZE_DESCRIPTOR, LAYER_GRAPH_DESCRIPTOR,
    REPLACE_LAYER_DESCRIPTOR,
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &LAYER_GRAPH_CATALOG_ENTRY,
    &ANALYZE_NETWORK_CATALOG_ENTRY,
    &REPLACE_LAYER_CATALOG_ENTRY,
    &ASSEMBLE_NETWORK_CATALOG_ENTRY,
    &FIND_PLACEHOLDER_LAYERS_CATALOG_ENTRY,
    &ADD_LAYERS_CATALOG_ENTRY,
    &CONNECT_LAYERS_CATALOG_ENTRY,
    &INITIALIZE_CATALOG_ENTRY,
];

pub const INITIALIZE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "initialize" },
    documentation: documentation::INITIALIZE,
    descriptor: &INITIALIZE_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::edit_graph as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        ..LAYER_GRAPH_CATALOG_ENTRY.contract
    },
    ..LAYER_GRAPH_CATALOG_ENTRY
};

pub const ADD_LAYERS_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "addLayers" },
    documentation: documentation::ADD_LAYERS,
    descriptor: &ADD_LAYERS_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::edit_graph as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        ..LAYER_GRAPH_CATALOG_ENTRY.contract
    },
    ..LAYER_GRAPH_CATALOG_ENTRY
};

pub const CONNECT_LAYERS_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity {
        name: "connectLayers",
    },
    documentation: documentation::CONNECT_LAYERS,
    descriptor: &CONNECT_LAYERS_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::edit_graph as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        ..LAYER_GRAPH_CATALOG_ENTRY.contract
    },
    ..LAYER_GRAPH_CATALOG_ENTRY
};

pub const ASSEMBLE_NETWORK_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity {
        name: "assembleNetwork",
    },
    documentation: documentation::ASSEMBLE_NETWORK,
    descriptor: &ASSEMBLE_NETWORK_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::assemble_network as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        ..LAYER_GRAPH_CATALOG_ENTRY.contract
    },
    ..LAYER_GRAPH_CATALOG_ENTRY
};

pub const FIND_PLACEHOLDER_LAYERS_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity {
        name: "findPlaceholderLayers",
    },
    documentation: documentation::FIND_PLACEHOLDER_LAYERS,
    descriptor: &FIND_PLACEHOLDER_LAYERS_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::find_placeholder_layers
                as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        ..LAYER_GRAPH_CATALOG_ENTRY.contract
    },
    ..LAYER_GRAPH_CATALOG_ENTRY
};

pub const REPLACE_LAYER_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity {
        name: "replaceLayer",
    },
    documentation: documentation::REPLACE_LAYER,
    descriptor: &REPLACE_LAYER_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::replace_layer as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        ..LAYER_GRAPH_CATALOG_ENTRY.contract
    },
    ..LAYER_GRAPH_CATALOG_ENTRY
};

pub const LAYER_GRAPH_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "layerGraph" },
    category: "deep_learning",
    documentation: documentation::LAYER_GRAPH,
    descriptor: &LAYER_GRAPH_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::layer_graph as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[EffectKind::MayThrow],
        capabilities: &[],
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
        execution_stack: ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: false,
};

pub const ANALYZE_NETWORK_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "analyzeNetwork",
    },
    category: "deep_learning",
    documentation: documentation::ANALYZE_NETWORK,
    descriptor: &ANALYZE_NETWORK_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::analyze_network as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[EffectKind::MayThrow],
        capabilities: &[],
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
        execution_stack: ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: false,
};
