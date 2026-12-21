use crate::*;
mod contract;
mod documentation;
mod inference;
pub use contract::*;
pub const WHITESPACE_PATTERN_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "whitespacePattern",
    },
    category: "strings/pattern",
    documentation: documentation::DOCUMENTATION,
    descriptor: &WHITESPACE_PATTERN_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Complete,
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
    integer_capabilities: &WHITESPACE_PATTERN_INTEGER_CAPABILITIES,
    ..super::letters_pattern::LETTERS_PATTERN_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&WHITESPACE_PATTERN_CATALOG_ENTRY];
