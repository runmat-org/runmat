use crate::*;
pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("validatestring"),
    slug: Some("validatestring"),
    summary: "Check that text matches one of a set of valid values and return the matched value.",
    description: "`matchedStr = validatestring(str, validStrings)` returns the element of `validStrings` that `str` matches, ignoring case and accepting a leading part of the value (`\"WON\"` matches `\"wonder\"`). The optional `funcName`, `varName` and `argIdx` inputs name the caller and the input in the error identifier and message.",
    keywords: &["validatestring", "input validation", "partial matching", "option names", "MATLAB compatibility"],
    related: &["validateattributes", "mustBeMember", "inputParser"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Call forms",
            paragraphs: &[
                "`validatestring(str,validStrings)`, `validatestring(str,validStrings,argIdx)`, `validatestring(str,validStrings,funcName)`, `validatestring(str,validStrings,funcName,varName)` and `validatestring(str,validStrings,funcName,varName,argIdx)`.",
                "`str` is a string scalar or character vector. `validStrings` is a string array or a cell array of character vectors. `funcName` and `varName` are character vectors or string scalars; '' and a missing string are ignored. `argIdx` is a positive integer.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Matching",
            paragraphs: &[
                "Matching ignores case. An exact match is returned. Otherwise `str` matches every valid value that begins with it: one such value is returned; when there are several and each contains the shortest, the shortest is returned (`\"rig\"` against `[\"righteously\",\"right\",\"righteous\"]` returns `\"right\"`); otherwise the match is ambiguous and an error is raised.",
                "`matchedStr` is a string scalar when `validStrings` is a string array and a character vector when it is a cell array of character vectors.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Errors",
            paragraphs: &[
                "No match reads `Expected input to match one of these values:`, a blank line, the valid values in single quotes separated by commas, a blank line and `The input, 'mi', did not match any of the valid values.` (character input is shown in quotes, string input without). Its identifier is `MATLAB:unrecognizedStringChoice`. An ambiguous match ends `matched more than one valid value.` with identifier `MATLAB:ambiguousStringChoice`.",
                "`argIdx` and `varName` change the subject: `Expected input number 1 to match ...` or `Expected input number 4, units, to match ...`. `funcName` becomes part of the identifier: `MATLAB:findArea:unrecognizedStringChoice`.",
            ],
        },
    ],
    examples: &[
        BuiltinExample {
            id: "partial",
            title: "Matching part of a valid value",
            program: "validStrings = [\"wind\",\"wonder\",\"when\"];\nvalidStr = validatestring(\"WON\", validStrings)",
            display_output: Some("validStr = \"wonder\""),
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(validStr == \"wonder\");",
            },
        },
        BuiltinExample {
            id: "function-input",
            title: "Reporting an unknown option name",
            program: "try\n    validatestring('mi', {'cm','m','in','ft','yds'}, 'findArea', 'units', 4);\ncatch err\n    id = err.identifier;\nend",
            display_output: Some("id = 'MATLAB:findArea:unrecognizedStringChoice'"),
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(strcmp(id, 'MATLAB:findArea:unrecognizedStringChoice'));\nassert(strcmp(err.message, sprintf('Expected input number 4, units, to match one of these values:\\n\\n''cm'', ''m'', ''in'', ''ft'', ''yds''\\n\\nThe input, ''mi'', did not match any of the valid values.')));",
            },
        },
    ],
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "validateattributes",
        target: BuiltinDocumentationLinkTarget::Builtin("validateattributes"),
    }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Implementation",
            target: BuiltinDocumentationLinkTarget::Source(
                "crates/runmat-runtime/src/builtins/common/validation/validate_string.rs",
            ),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "validatestring tests",
            location: "builtins::common::validation::validate_string::tests",
        }],
        notes: &["Reference: www.mathworks.com/help/matlab/ref/validatestring.html"],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Stable),
};
