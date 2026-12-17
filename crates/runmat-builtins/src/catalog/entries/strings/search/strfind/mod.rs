use crate::*;
mod contract;
mod documentation;
mod inference;
pub use contract::*;

pub const STRFIND_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "strfind" },
    category: "strings/search",
    documentation: documentation::DOCUMENTATION,
    descriptor: &STRFIND_DESCRIPTOR,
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
    extensions: &STRFIND_EXTENSIONS,
    integer_capabilities: &STRFIND_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: false,
};

macro_rules! legacy_search {
    ($entry:ident, $name:literal, $usage:literal, $program:literal, $check:literal, $signatures:expr) => {
        const $entry: BuiltinCatalogEntry = BuiltinCatalogEntry {
            identity: BuiltinCatalogIdentity { name: $name },
            descriptor: &BuiltinDescriptor {
                signatures: $signatures,
                errors: &[BuiltinErrorDescriptor {
                    code: concat!("RM.", $name, ".INPUT"),
                    identifier: Some(concat!("RunMat:", $name, ":InvalidInput")),
                    when: "Invalid search inputs.",
                    message: "Expected text search arguments.",
                }],
                ..STRFIND_DESCRIPTOR
            },
            contract: BuiltinContractDeclaration {
                inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
                    inference::legacy_indices,
                )),
                ..STRFIND_CATALOG_ENTRY.contract
            },
            documentation: BuiltinDocumentation {
                title: Some($name),
                slug: Some($name),
                summary: $usage,
                description: $usage,
                sections: &[BuiltinDocumentationSection {
                    heading: "Usage",
                    paragraphs: &[$usage],
                }],
                keywords: &[$name, "text"],
                related: &["strfind"],
                links: &[],
                faqs: &[],
                examples: &[BuiltinExample {
                    id: "matches",
                    title: "Locate matching indices",
                    program: $program,
                    display_output: None,
                    verification: BuiltinExampleVerification::Assertions { source: $check },
                    ..documentation::DOCUMENTATION.examples[0]
                }],
                ..documentation::DOCUMENTATION
            },
            extensions: &[],
            integer_capabilities: &[],
            integer_audit: Some(&BuiltinIntegerAuditDescriptor {
                kind: BuiltinIntegerAuditKind::NotApplicable,
                canonical_builtin: None,
                notes: "Text matching returns double indices.",
            }),
            ..STRFIND_CATALOG_ENTRY
        };
    };
}
const fn search_arg(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
    }
}
const MATCH_INPUTS: [BuiltinParamDescriptor; 2] = [
    search_arg("prefix", "Text to match."),
    search_arg("list", "Character matrix or list of text values."),
];
const INDEX_OUTPUT: &[BuiltinParamDescriptor] = &[search_arg("idx", "One-based match positions.")];
legacy_search!(STRMATCH,"strmatch","Return the row indices of text values starting with the supplied prefix. Use 'exact' to match whole rows. Trailing spaces are ignored.","idx = strmatch('ab', {'abc','b','ab'});","assert(isequal(idx,[1;3]));",&[
    BuiltinSignatureDescriptor{label:"idx = strmatch(prefix,list)",inputs:&MATCH_INPUTS,outputs:INDEX_OUTPUT},
    BuiltinSignatureDescriptor{label:"idx = strmatch(prefix,list,'exact')",inputs:&[search_arg("prefix","Text to match."),search_arg("list","Rows to search."),search_arg("mode","Use 'exact' for whole rows.")],outputs:INDEX_OUTPUT}
]);
legacy_search!(FINDSTR,"findstr","Return all starting positions of the shorter character vector in the longer one, including overlapping matches.","idx = findstr('aa','aaaa');","assert(isequal(idx,[1 2 3]));",&[
    BuiltinSignatureDescriptor{label:"idx = findstr(a,b)",inputs:&[search_arg("a","First text vector."),search_arg("b","Second text vector.")],outputs:INDEX_OUTPUT}
]);
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&STRFIND_CATALOG_ENTRY, &STRMATCH, &FINDSTR];
