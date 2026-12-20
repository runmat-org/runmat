use crate::*;
const SECTIONS: &[BuiltinDocumentationSection] = &[BuiltinDocumentationSection {heading:"Behavior", paragraphs:&[
"RunMat keeps distinct names and adds numeric suffixes to duplicates. Pass a list of names to reserve them, or select the entries to edit with linear indices or a logical mask.",
"The third argument limits the length of each edited name. RunMat shortens the base name to fit the suffix and reports an error if the suffix alone exceeds the limit.",
"Pass a character vector, a cell array of character vectors or a string array. The second output flags the names that changed."
]}];
const EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "example-1",
    title: "Disambiguate repeated names",
    program: "[v, changed] = matlab.lang.makeUniqueStrings({'east','west','east'})",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source:
            "assert(isequal(v, {'east','west','east_1'})); assert(isequal(changed,[false false true]));",
    },
}];
pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
 authority: BuiltinDocumentationAuthority::Catalog, title: Some("matlab.lang.makeUniqueStrings"), slug: Some("matlab-lang-makeuniquestrings"),

summary:"Make text entries unique.", description:"Use matlab.lang.makeUniqueStrings to distinguish repeated labels and track which labels changed.",
keywords:&["identifier","names"],related:&["isvarname","genvarname"],sections:SECTIONS, examples:EXAMPLES,example_exemption:None,faqs:&[],
 links: &[BuiltinDocumentationLink { label: "isvarname", target: BuiltinDocumentationLinkTarget::Builtin("isvarname") },
BuiltinDocumentationLink { label: "cellstr", target: BuiltinDocumentationLinkTarget::Builtin("cellstr") },
BuiltinDocumentationLink { label: "string", target: BuiltinDocumentationLinkTarget::Builtin("string") },
BuiltinDocumentationLink { label: "Implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/strings/core/make_unique_strings.rs") }], media: &[],
 evidence: BuiltinDocumentationEvidence {
 implementation: &[BuiltinDocumentationLink { label: "Implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/strings/core/make_unique_strings.rs") }], verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "unit", location: "builtins::strings::core::make_unique_strings::tests" },
], notes:&[],
}, introduced:None,status:Some(BuiltinDocumentationStatus::Stable),
};
