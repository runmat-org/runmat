use crate::*;
mod contract;
mod documentation;
mod inference;
#[cfg(test)]
mod tests;
pub use contract::*;
pub const ISMETHOD_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "ismethod" },
    category: "introspection",
    documentation: documentation::DOCUMENTATION,
    descriptor: &ISMETHOD_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::DeterministicReadOnly,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            runmat_types::EffectKind::EnvironmentRead,
            runmat_types::EffectKind::MayThrow,
        ],
        capabilities: &[runmat_types::CapabilityRequirement::HostRuntime],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Optional,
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
    integer_audit: Some(&ISMETHOD_INTEGER_AUDIT),
    suppress_auto_output: false,
};

pub const ISPROP_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "isprop" },
    descriptor: &ISPROP_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(inference::infer_property)),
        ..ISMETHOD_CATALOG_ENTRY.contract
    },
    documentation: BuiltinDocumentation {
        title: Some("isprop"),
        slug: Some("isprop"),
        summary: "Check whether an object defines a property.",
        description: "Check property names without reading values or invoking getters. Each element of the result corresponds to the object in the same position.",
        keywords: &["isprop", "property", "classdef"],
        related: &["properties", "ismethod"],
        sections: &[BuiltinDocumentationSection {
            heading: "Property visibility",
            paragraphs: &["Inherited and private properties count. Access restrictions still apply when reading or writing their values."],
        }],
        examples: &[BuiltinExample {
            id: "property",
            title: "Check a property before reading it",
            program: "tf = isprop(MException('example:err','message'), 'identifier');",
            display_output: None,
            verification: BuiltinExampleVerification::Assertions { source: "assert(tf);" },
            ..documentation::DOCUMENTATION.examples[0]
        }],
        faqs: &[],
        links: &[BuiltinDocumentationLink { label: "MATLAB isprop", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/isprop.html") }],
        ..documentation::DOCUMENTATION
    },
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        notes: "The result describes property existence and does not convert integer values.",
        ..ISMETHOD_INTEGER_AUDIT
    }),
    ..ISMETHOD_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] =
    &[&ISMETHOD_CATALOG_ENTRY, &ISPROP_CATALOG_ENTRY];
