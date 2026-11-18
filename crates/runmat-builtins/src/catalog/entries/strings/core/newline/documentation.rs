use crate::*;
const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection { heading: "Behavior", paragraphs: &["`newline` returns a 1-by-1 character array equivalent to `char(10)`. It takes no inputs and returns at most one output. Use square brackets to join it to character vectors or `+` to join it to strings."] },
];
const EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "legacy-example",
    title: "Separate two lines of text",
    program: "c = newline;\ntext = ['First line' c 'Second line'];\ndisp(text)",
    display_output: Some("First line\nSecond line"),
    compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(ischar(c)); assert(isequal(size(c), [1 1])); assert(isequal(c, char(10))); assert(ischar(text)); assert(isequal(text(11), c));",
    },
}];
pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog, title: Some("newline"), slug: Some("newline"),
    summary: "Return a line-feed character.", description: "`newline` returns one `char` value containing a line feed.",
    keywords: &["newline", "strings", "core", "matlab", "compatibility"], related: &["string", "char"],
    sections: SECTIONS, examples: EXAMPLES, example_exemption: None, faqs: &[],
    links: &[
        BuiltinDocumentationLink { label: "string", target: BuiltinDocumentationLinkTarget::Builtin("string") },
        BuiltinDocumentationLink { label: "char", target: BuiltinDocumentationLinkTarget::Builtin("char") },
        BuiltinDocumentationLink { label: "Implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/strings/core/newline.rs") },
    ], media: &[],
    evidence: BuiltinDocumentationEvidence { implementation: &[BuiltinDocumentationLink { label: "Implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/strings/core/newline.rs") }], verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "newline construction and output limit", location: "builtins::strings::core::newline::tests::returns_one_character_and_rejects_excess_outputs" }], notes: &[] },
    introduced: None, status: Some(BuiltinDocumentationStatus::Stable),
};
