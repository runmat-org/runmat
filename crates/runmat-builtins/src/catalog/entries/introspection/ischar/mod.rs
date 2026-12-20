use crate::*;
mod contract;
mod documentation;
mod inference;
#[cfg(test)]
mod tests;
pub use contract::*;

pub const ISCHAR_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "ischar" },
    category: "introspection",
    documentation: documentation::DOCUMENTATION,
    descriptor: &ISCHAR_DESCRIPTOR,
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
        effects: &[],
        capabilities: &[],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Optional,
        residency: BuiltinResidencyPolicy::Host,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::InspectHandles,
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
    integer_audit: Some(&ISCHAR_INTEGER_AUDIT),
    suppress_auto_output: false,
};

const ISFLOAT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "isfloat" },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "tf = isfloat(A)",
            ..ISCHAR_DESCRIPTOR.signatures[0]
        }],
        ..ISCHAR_DESCRIPTOR
    },
    documentation: BuiltinDocumentation {
        title: Some("isfloat"),
        slug: Some("isfloat"),
        summary: "Test whether an array has a floating-point type.",
        description: "Test whether an array has a floating-point type.",
        sections: &[BuiltinDocumentationSection {
            heading: "Usage",
            paragraphs: &["Test whether an array has a floating-point type."],
        }],
        keywords: &["isfloat"],
        related: &["ischar"],
        links: &[],
        faqs: &[],
        examples: &[BuiltinExample {
            id: "example",
            title: "Test whether an array has a floating-point type.",
            program: "tf = isfloat(single(2));",
            display_output: None,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(tf && ~isfloat(int32(2)));",
            },
            ..ISCHAR_CATALOG_ENTRY.documentation.examples[0]
        }],
        ..ISCHAR_CATALOG_ENTRY.documentation
    },
    ..ISCHAR_CATALOG_ENTRY
};
const ISINTEGER_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "isinteger" },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "tf = isinteger(A)",
            ..ISCHAR_DESCRIPTOR.signatures[0]
        }],
        ..ISCHAR_DESCRIPTOR
    },
    documentation: BuiltinDocumentation {
        title: Some("isinteger"),
        slug: Some("isinteger"),
        summary: "Test whether an array has an integer type.",
        description: "Test whether an array has an integer type.",
        sections: &[BuiltinDocumentationSection {
            heading: "Usage",
            paragraphs: &["Test whether an array has an integer type."],
        }],
        keywords: &["isinteger"],
        related: &["ischar"],
        links: &[],
        faqs: &[],
        examples: &[BuiltinExample {
            id: "example",
            title: "Test whether an array has an integer type.",
            program: "tf = isinteger(int32(2));",
            display_output: None,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(tf && ~isinteger(single(2)) && ~isinteger(2) && ~isinteger(true));",
            },
            ..ISCHAR_CATALOG_ENTRY.documentation.examples[0]
        }],
        ..ISCHAR_CATALOG_ENTRY.documentation
    },
    ..ISCHAR_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &ISCHAR_CATALOG_ENTRY,
    &ISFLOAT_CATALOG_ENTRY,
    &ISINTEGER_CATALOG_ENTRY,
];
