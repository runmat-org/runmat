use crate::*;

mod contract;
mod documentation;
mod inference;

pub use contract::*;

pub const CHAR_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "char" },
    category: "strings/core",
    documentation: documentation::DOCUMENTATION,
    descriptor: &CHAR_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Pure,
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
    extensions: &CHAR_EXTENSIONS,
    integer_capabilities: &CHAR_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: false,
};

const STRVCAT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "strvcat" },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "C = strvcat(X...)",
            ..CHAR_DESCRIPTOR.signatures[2]
        }],
        ..CHAR_DESCRIPTOR
    },
    documentation: BuiltinDocumentation {
        title: Some("strvcat"),
        slug: Some("strvcat"),
        summary: "Stack nonempty text rows and pad shorter rows with spaces.",
        description: "Stack nonempty text rows and pad shorter rows with spaces.",
        sections: &[BuiltinDocumentationSection {
            heading: "Usage",
            paragraphs: &["Stack nonempty text rows and pad shorter rows with spaces."],
        }],
        keywords: &["strvcat"],
        related: &["char"],
        links: &[],
        faqs: &[],
        examples: &[BuiltinExample {
            id: "example",
            title: "Stack nonempty text rows and pad shorter rows with spaces.",
            program: "C = strvcat('a','','bc');",
            display_output: None,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isequal(C,['a ';'bc']));",
            },
            ..CHAR_CATALOG_ENTRY.documentation.examples[0]
        }],
        ..CHAR_CATALOG_ENTRY.documentation
    },
    ..CHAR_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&CHAR_CATALOG_ENTRY, &STRVCAT_CATALOG_ENTRY];
