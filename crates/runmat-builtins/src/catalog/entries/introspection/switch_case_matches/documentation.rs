use crate::*;

pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("__runmat_switch_case_matches__"),
    slug: Some("__runmat_switch_case_matches__"),
    summary: "Test one switch case against the switch value.",
    description: "`__runmat_switch_case_matches__(switchValue, caseValue)` is the hidden case test that the bytecode and native executors run for each `case` of a `switch` statement, following the MATLAB switch reference page.",
    keywords: &["switch", "case", "control flow", "internal"],
    related: &["strcmp", "eq"],
    sections: &[
        BuiltinDocumentationSection { heading: "Matching rules", paragraphs: &[
            "When the switch value or the case value is text (a character vector or a string), the case matches when `strcmp(caseValue, switchValue)` is true. Character vectors of different lengths do not match and raise no size error. A number never matches text.",
            "Otherwise the case matches when `caseValue == switchValue` is nonempty and all true. Objects use their `eq` method.",
            "A cell array case matches when any of its elements matches by those rules; nested cell elements never match.",
        ] },
    ],
    examples: &[],
    example_exemption: Some("Hidden switch helper; switch statement examples and executor tests exercise this route."),
    faqs: &[],
    links: &[
        BuiltinDocumentationLink { label: "strcmp", target: BuiltinDocumentationLinkTarget::Builtin("strcmp") },
    ],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "Runtime switch case test", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/introspection/switch_case_matches.rs") }],
        verification: &[],
        notes: &["Rules follow the MATLAB switch, case, otherwise reference page (R2026a)."],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
