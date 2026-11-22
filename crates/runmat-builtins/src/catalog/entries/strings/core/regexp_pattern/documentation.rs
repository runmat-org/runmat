use crate::*;
const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection { heading: "Create a regular-expression pattern", paragraphs: &["Pass a string scalar or character vector as the expression. The host Pattern stores the source and its options; matching interprets the expression without escaping it. At most one output is available."] },
    BuiltinDocumentationSection { heading: "Choose matching options", paragraphs: &["Dot matches newlines by default. Set `DotExceptNewline=true` to exclude them. `FreeSpacing=true` ignores unescaped whitespace and comments, and `IgnoreCase=true` ignores case. Set `Anchors=\"line\"` to match `^` and `$` at line boundaries; the default is `\"text\"`.", "Options accept name-value syntax or quoted name-value pairs. The three flags take logical values or scalar double 0 and 1. Each option applies to the expression it was authored with, including when you concatenate Patterns."] },
    BuiltinDocumentationSection { heading: "Use and limits", paragraphs: &["Use the result with Pattern-aware matching functions or for table-variable selection in `clip`. Literal and single-wildcard whole-name forms with case-sensitive, non-free-spacing options can use finite-memory selection directly. General regex compilation uses an unrestricted host workspace. Lookaround, atomic and possessive expressions, array-valued expressions, and resident execution remain unsupported."] },
];
const EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "digit-regex",
    title: "Match a regular expression",
    program: "p = regexpPattern(\"A\\d+\"); tf = contains(\"A12\", p)",
    display_output: Some("tf = logical 1"),
    compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isequal(tf, true)); assert(isequal(contains(\"AB\", p), false));",
    },
}];
pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog, title: Some("regexpPattern"), slug: Some("regexpPattern"),
    summary: "Create a regular expression string pattern.", description: "Create a pattern object backed by regular-expression text.",
    keywords: &["regexpPattern", "regex", "strings", "pattern", "matlab", "compatibility"], related: &["string", "char", "pattern"],
    sections: SECTIONS, examples: EXAMPLES, example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MathWorks R2026a regexpPattern reference", target: BuiltinDocumentationLinkTarget::Source("https://jp.mathworks.com/help/matlab/ref/regexppattern.html") }, BuiltinDocumentationLink { label: "string", target: BuiltinDocumentationLinkTarget::Builtin("string") }, BuiltinDocumentationLink { label: "char", target: BuiltinDocumentationLinkTarget::Builtin("char") }, BuiltinDocumentationLink { label: "Implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/strings/core/regexp_pattern.rs") }], media: &[],
    evidence: BuiltinDocumentationEvidence { implementation: &[BuiltinDocumentationLink { label: "Implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/strings/core/regexp_pattern.rs") }], verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Selected regex options, composition, and MAT restoration", location: "builtins::strings::core::pattern::tests" }], notes: &["The Pattern stores checked option values. Syntax compilation occurs when a consumer or composition needs a regex program. General finite compilation still needs an allocation-aware shared engine."] },
    introduced: None, status: Some(BuiltinDocumentationStatus::Stable),
};
