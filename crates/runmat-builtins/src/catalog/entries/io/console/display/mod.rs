mod contract;
mod documentation;
mod inference;
#[cfg(test)]
mod tests;

use crate::*;
use runmat_types::{EffectKind, ExecutionStackRequirement};

pub use contract::*;

pub const DISPLAY_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "display" },
    category: "io",
    documentation: documentation::DOCUMENTATION,
    descriptor: &DISPLAY_DESCRIPTOR,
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
            EffectKind::FilesystemWrite,
            EffectKind::UserInterface,
            EffectKind::HostCallback,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
            EffectKind::Unknown,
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
        execution_stack: ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &DISPLAY_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: true,
};

pub const PLAIN_TEXT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity {
        name: "matlab.display.PlainTextRepresentation",
    },
    descriptor: &PLAIN_TEXT_DESCRIPTOR,
    suppress_auto_output: false,
    documentation: BuiltinDocumentation {
        title: Some("matlab.display.PlainTextRepresentation"),
        slug: Some("matlab-display-plaintextrepresentation"),
        summary: "Create plain text for compact object display.",
        description: "Use this result to customize text in a cell or struct.",
        sections: &[],
        keywords: &["compact", "display"],
        faqs: &[],
        links: &[],
        examples: &[BuiltinExample {
            id: "constructor",
            title: "Find the compact representation constructor",
            program: "f = @matlab.display.PlainTextRepresentation;",
            display_output: None,
            ..documentation::DOCUMENTATION.examples[0]
        }],
        ..documentation::DOCUMENTATION
    },
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::plain_text,
        )),
        effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
        ..DISPLAY_CATALOG_ENTRY.contract
    },
    ..DISPLAY_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] =
    &[&DISPLAY_CATALOG_ENTRY, &PLAIN_TEXT_CATALOG_ENTRY];
