use crate::*;
const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection { heading: "Behavior", paragraphs: &[
        "`regexptranslate('escape', str)` puts a backslash before each regular-expression special character in str (`[ ] ( ) { } . * + ? ^ $ |` and the backslash), so `regexp`, `regexpi` and `regexprep` match those characters literally. Use it on replacement text too: `regexprep` then inserts `$` and `\\` literally.",
        "`regexptranslate('wildcard', str)` turns a file-name wildcard into a regular expression: `*` becomes `.*`, `?` becomes `.` and `.` becomes `\\.`.",
        "`regexptranslate('flexible', str, expression)` replaces every match of expression in str with the text of expression, so the result matches str with any text that expression matches in those places. It is the same as `regexprep(str, expression, regexptranslate('escape', expression))`.",
        "str can be a character vector, a cell array of character vectors or a string array; newStr has the same class and size. The operation name is a character vector or string scalar.",
    ] },
];
const EXAMPLES: &[BuiltinExample] = &[
    BuiltinExample {
        id: "escape-backslash",
        title: "Match a literal backslash sequence",
        program: "chr = 'The sequence \\n generates a new line.';\npattern = regexptranslate('escape', '\\n');\nidx = regexp(chr, pattern)",
        display_output: Some("idx = 14"),
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(pattern, '\\\\n')); assert(isequal(idx, 14));",
        },
    },
    BuiltinExample {
        id: "escape-replacement",
        title: "Escape special characters in replacement text",
        program: "str = \"Put your money in.\";\nr = regexptranslate('escape', '$0.02');\nnewStr = regexprep(str, 'money', r)",
        display_output: Some("newStr = \"Put your $0.02 in.\""),
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(r, '\\$0\\.02')); assert(newStr == \"Put your $0.02 in.\");",
        },
    },
    BuiltinExample {
        id: "wildcard",
        title: "Translate wildcard characters",
        program: "files = [\"test1.mat\", \"myfile.mat\", \"my-matlab-script.m\", \"jan30.mat\", \"table3.xls\"];\npattern = regexptranslate('wildcard', '*.mat');\nmatches = ~cellfun(@isempty, regexp(files, pattern, 'once', 'match'))",
        display_output: Some("matches = 1 1 0 1 0"),
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(pattern, '.*\\.mat'));",
        },
    },
    BuiltinExample {
        id: "flexible",
        title: "Replace whitespace with a regular expression",
        program: "chr = sprintf('Whose woods these are I think I know.\\nHis house is in the village though');\nnewChr = regexptranslate('flexible', chr, '\\s')",
        display_output: Some("newChr = 'Whose\\swoods\\sthese\\sare\\sI\\sthink\\sI\\sknow.\\sHis\\shouse\\sis\\sin\\sthe\\svillage\\sthough'"),
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(startsWith(newChr, 'Whose\\swoods\\sthese')); assert(~contains(newChr, newline));",
        },
    },
];
const IMPLEMENTATION: BuiltinDocumentationLink = BuiltinDocumentationLink { label: "Implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/strings/regex/regexptranslate.rs") };
pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog, title: Some("regexptranslate"), slug: Some("regexptranslate"),
    summary: "Translate text into a regular expression.", description: "`newStr = regexptranslate(op, str)` translates str into a regular expression: 'escape' makes special characters literal, 'wildcard' turns `*`, `?` and `.` into their regular-expression forms, and 'flexible' replaces the matches of a given expression with that expression.",
    keywords: &["regexptranslate", "regular expression", "escape", "wildcard", "regexp", "regexprep"], related: &["regexp", "regexpi", "regexprep"],
    sections: SECTIONS, examples: EXAMPLES, example_exemption: None,
    faqs: &[],
    links: &[
        BuiltinDocumentationLink { label: "regexprep", target: BuiltinDocumentationLinkTarget::Builtin("regexprep") },
        BuiltinDocumentationLink { label: "regexp", target: BuiltinDocumentationLinkTarget::Builtin("regexp") },
        IMPLEMENTATION,
    ], media: &[],
    evidence: BuiltinDocumentationEvidence { implementation: &[IMPLEMENTATION], verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "documented examples", location: "builtins::strings::regex::regexptranslate::tests" }], notes: &["Operations and examples follow the MATLAB R2026a regexptranslate reference."] },
    introduced: None, status: Some(BuiltinDocumentationStatus::Stable),
};
