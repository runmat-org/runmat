use crate::*;
mod contract;
mod inference;
mod documentation;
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

const ISPROP_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "isprop" },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "tf = isprop(obj, property_name)",
            ..ISMETHOD_DESCRIPTOR.signatures[0]
        }],
        ..ISMETHOD_DESCRIPTOR
    },
    documentation: BuiltinDocumentation {
        title: Some("isprop"),
        slug: Some("isprop"),
        summary: "Test whether an object has a named property.",
        description: "Test whether an object has a named property.",
        sections: &[BuiltinDocumentationSection {
            heading: "Usage",
            paragraphs: &["Test whether an object has a named property."],
        }],
        keywords: &["isprop"],
        related: &["ismethod"],
        links: &[],
        faqs: &[],
        examples: &[BuiltinExample {
            id: "example",
            title: "Test whether an object has a named property.",
            program: "tf = isprop(MException('demo:test','detail'),'message');",
            display_output: None,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(tf);",
            },
            ..ISMETHOD_CATALOG_ENTRY.documentation.examples[0]
        }],
        ..ISMETHOD_CATALOG_ENTRY.documentation
    },
    ..ISMETHOD_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] =
    &[&ISMETHOD_CATALOG_ENTRY, &ISPROP_CATALOG_ENTRY];
