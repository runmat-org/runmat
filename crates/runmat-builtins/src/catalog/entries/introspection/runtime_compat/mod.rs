use crate::*;
mod contract;
mod documentation_isdeployed;
mod documentation_ver_less_than;
mod documentation_version;
mod inference;
mod release;
#[cfg(test)]
mod tests;
pub use contract::*;
pub use release::*;

pub const ISDEPLOYED_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "isdeployed" },
    category: "introspection",
    documentation: documentation_isdeployed::ISDEPLOYED_DOCUMENTATION,
    descriptor: &ISDEPLOYED_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer_isdeployed,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::DeterministicReadOnly,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[runmat_types::EffectKind::MayThrow],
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
        execution_stack: runmat_types::ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: Some(&ISDEPLOYED_INTEGER_AUDIT),
    suppress_auto_output: false,
};

pub const VER_LESS_THAN_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "verLessThan",
    },
    category: "introspection",
    documentation: documentation_ver_less_than::VERLESSTHAN_DOCUMENTATION,
    descriptor: &VER_LESS_THAN_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer_ver_less_than,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::DeterministicReadOnly,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[runmat_types::EffectKind::MayThrow],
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
        execution_stack: runmat_types::ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: Some(&VER_LESS_THAN_INTEGER_AUDIT),
    suppress_auto_output: false,
};

pub const VERSION_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "version" },
    category: "introspection",
    documentation: documentation_version::VERSION_DOCUMENTATION,
    descriptor: &VERSION_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer_version,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::DeterministicReadOnly,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[runmat_types::EffectKind::MayThrow],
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
        execution_stack: runmat_types::ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: Some(&VERSION_INTEGER_AUDIT),
    suppress_auto_output: false,
};

macro_rules! platform_predicate {
    ($entry:ident, $name:literal, $code:literal, $summary:literal) => {
        const $entry: BuiltinCatalogEntry = BuiltinCatalogEntry {
            identity: BuiltinCatalogIdentity { name: $name },
            descriptor: &BuiltinDescriptor {
                signatures: &[BuiltinSignatureDescriptor {
                    label: concat!("tf = ", $name),
                    ..ISDEPLOYED_DESCRIPTOR.signatures[0]
                }],
                errors: &[BuiltinErrorDescriptor {
                    code: concat!("RM.", $code, ".INVALID_INPUT"),
                    message: concat!($name, ": expected no input arguments"),
                    ..ISDEPLOYED_INVALID_INPUT
                }],
                ..ISDEPLOYED_DESCRIPTOR
            },
            documentation: BuiltinDocumentation {
                title: Some($name),
                slug: Some($name),
                summary: $summary,
                description: $summary,
                keywords: &[$name, "platform"],
                related: &["computer"],
                sections: &[BuiltinDocumentationSection {
                    heading: "Execution platform",
                    paragraphs: &["The result describes the target that runs the code. A browser running WebAssembly reports false regardless of the host operating system."],
                }],
                examples: &[BuiltinExample {
                    id: "platform",
                    title: "Check the execution platform",
                    program: concat!("tf = ", $name, "();"),
                    verification: BuiltinExampleVerification::Assertions { source: "assert(islogical(tf) && isscalar(tf));" },
                    ..documentation_isdeployed::ISDEPLOYED_DOCUMENTATION.examples[0]
                }],
                faqs: &[],
                links: &[],
                ..documentation_isdeployed::ISDEPLOYED_DOCUMENTATION
            },
            ..ISDEPLOYED_CATALOG_ENTRY
        };
    };
}
platform_predicate!(ISPC, "ispc", "ISPC", "Return true on Windows.");
platform_predicate!(ISMAC, "ismac", "ISMAC", "Return true on macOS.");
platform_predicate!(
    ISUNIX,
    "isunix",
    "ISUNIX",
    "Return true on Unix systems, including Linux and macOS."
);

const COMPUTER: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "computer" },
    descriptor: &contract::COMPUTER_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(inference::computer)),
        ..ISDEPLOYED_CATALOG_ENTRY.contract
    },
    documentation: BuiltinDocumentation {
        title: Some("computer"),
        slug: Some("computer"),
        summary: "Identify the execution platform and architecture.",
        description: "Use computer('arch') for the lowercase architecture name. With no option, computer returns a platform code and optionally the compatibility element limit and byte order.",
        keywords: &["computer", "platform", "architecture"],
        related: &["ispc", "ismac", "isunix"],
        sections: &[BuiltinDocumentationSection {
            heading: "Array limits",
            paragraphs: &["The element limit describes the target address width and MATLAB compatibility ceiling. Available memory can impose a smaller limit."],
        }],
        examples: &[BuiltinExample {
            id: "architecture",
            title: "Query the architecture",
            program: "arch = computer('arch');",
            verification: BuiltinExampleVerification::Assertions { source: "assert(ischar(arch));" },
            ..documentation_version::VERSION_DOCUMENTATION.examples[0]
        }],
        faqs: &[],
        links: &[],
        ..documentation_version::VERSION_DOCUMENTATION
    },
    integer_audit: Some(&VERSION_INTEGER_AUDIT),
    ..ISDEPLOYED_CATALOG_ENTRY
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &ISDEPLOYED_CATALOG_ENTRY,
    &ISPC,
    &ISMAC,
    &ISUNIX,
    &COMPUTER,
    &VER_LESS_THAN_CATALOG_ENTRY,
    &VERSION_CATALOG_ENTRY,
    &MATLAB_RELEASE_CATALOG_ENTRY,
    &IS_MATLAB_RELEASE_OLDER_THAN_CATALOG_ENTRY,
];
