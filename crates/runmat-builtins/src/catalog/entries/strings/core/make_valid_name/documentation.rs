use crate::*;
const SECTIONS: &[BuiltinDocumentationSection] = &[BuiltinDocumentationSection {heading:"Behavior", paragraphs:&[
"RunMat removes whitespace and capitalizes a lowercase letter immediately after it. ReplacementStyle controls other invalid characters. Use underscore (default), hex or delete.",
"Prefix supplies a valid identifier to prepend when the result needs a leading letter. The default is x. Names are limited to namelengthmax characters. Duplicate inputs can produce duplicate names.",
"Pass a character vector, a cell array of character vectors or a string array. The second output flags the names that changed."
]}];
const EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "example-1",
    title: "Clean column names",
    program: "[v, changed] = matlab.lang.makeValidName({'A B','AB','2/c'})",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source:
            "assert(isequal(v, {'AB','AB','x2_c'})); assert(isequal(changed,[true false true]));",
    },
}];
pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
 authority: BuiltinDocumentationAuthority::Catalog, title: Some("matlab.lang.makeValidName"), slug: Some("matlab-lang-makevalidname"),

summary:"Convert text to valid MATLAB identifiers.", description:"Use matlab.lang.makeValidName to convert labels into identifiers and track which labels changed.",
keywords:&["identifier","names"],related:&["isvarname","genvarname"],sections:SECTIONS, examples:EXAMPLES,example_exemption:None,faqs:&[],
 links: &[BuiltinDocumentationLink { label: "isvarname", target: BuiltinDocumentationLinkTarget::Builtin("isvarname") },
BuiltinDocumentationLink { label: "cellstr", target: BuiltinDocumentationLinkTarget::Builtin("cellstr") },
BuiltinDocumentationLink { label: "string", target: BuiltinDocumentationLinkTarget::Builtin("string") },
BuiltinDocumentationLink { label: "Implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/strings/core/make_valid_name.rs") }], media: &[],
 evidence: BuiltinDocumentationEvidence {
 implementation: &[BuiltinDocumentationLink { label: "Implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/strings/core/make_valid_name.rs") }], verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "unit", location: "builtins::strings::core::make_valid_name::tests" },
], notes:&[],
}, introduced:None,status:Some(BuiltinDocumentationStatus::Stable),
};
