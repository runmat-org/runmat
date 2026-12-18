mod contract;
mod documentation;
mod inference;

#[cfg(test)]
mod tests;

pub use contract::{
    INTEGER_ARRAY_FORMATTING_EXTENSION, WARNING_DESCRIPTOR, WARNING_ERROR_INVALID_INPUT,
    WARNING_ERROR_PROMOTED_TO_ERROR, WARNING_EXTENSIONS, WARNING_INTEGER_CAPABILITIES,
};

use crate::*;
use runmat_types::{EffectKind, ExecutionStackRequirement};

pub(crate) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &WARNING_CATALOG_ENTRY,
    &LASTWARN_CATALOG_ENTRY,
    &LASTERR_CATALOG_ENTRY,
];

pub const WARNING_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "warning" },
    category: "diagnostics",
    documentation: documentation::DOCUMENTATION,
    descriptor: &WARNING_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::EnvironmentRead,
            EffectKind::EnvironmentWrite,
            EffectKind::UserInterface,
            EffectKind::MayThrow,
        ],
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
    extensions: &WARNING_EXTENSIONS,
    integer_capabilities: &WARNING_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: true,
};

const LASTWARN_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "lastwarn" },
    descriptor: &contract::LASTWARN_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(inference::lastwarn)),
        effects: &[EffectKind::EnvironmentRead, EffectKind::EnvironmentWrite, EffectKind::MayThrow],
        ..WARNING_CATALOG_ENTRY.contract
    },
    documentation: BuiltinDocumentation {
        title: Some("lastwarn"),
        slug: Some("lastwarn"),
        summary: "Read or replace the latest warning message and identifier.",
        description: "Read a warning even when its display is disabled. Supply replacement text to change the stored warning without displaying it.",
        keywords: &["lastwarn", "warning"],
        related: &["warning"],
        sections: &[BuiltinDocumentationSection {
            heading: "Return values",
            paragraphs: &["The outputs describe the previous warning. Passing only a message clears the identifier."],
        }],
        examples: &[BuiltinExample {
            id: "replace",
            title: "Read a stored warning",
            program: "lastwarn('sample','demo:sample'); [msg,id] = lastwarn();",
            verification: BuiltinExampleVerification::Assertions { source: "assert(strcmp(msg,'sample') && strcmp(id,'demo:sample'));" },
            ..documentation::DOCUMENTATION.examples[0]
        }],
        links: &[BuiltinDocumentationLink { label:"warning", target:BuiltinDocumentationLinkTarget::Builtin("warning") }],
        faqs: &[],
        ..documentation::DOCUMENTATION
    },
    extensions: &[],
    integer_capabilities: &[],
    suppress_auto_output: false,
    ..WARNING_CATALOG_ENTRY
};

const LASTERR_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
 identity:BuiltinCatalogIdentity{name:"lasterr"},
 descriptor:&contract::LASTERR_DESCRIPTOR,
 documentation:BuiltinDocumentation{
 title:Some("lasterr"),slug:Some("lasterr"),
 summary:"Read or replace the last error message and identifier.",
 description:"Use [message,id] = lasterr() to read the last error in the session. Supplying a new message and optional identifier replaces the stored pair and returns the previous values.",
 keywords:&["lasterr","error"],related:&["error","MException"],
 examples:&[BuiltinExample{
 id:"replace",title:"Read the stored error",
 program:"lasterr('sample','demo:sample'); [msg,id] = lasterr();",
 verification:BuiltinExampleVerification::Assertions{source:"assert(strcmp(msg,'sample') && strcmp(id,'demo:sample'));"},
 ..documentation::DOCUMENTATION.examples[0]
 }],
 links:&[],sections:&[],
 ..LASTWARN_CATALOG_ENTRY.documentation
 },
 ..LASTWARN_CATALOG_ENTRY
};
