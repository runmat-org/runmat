use crate::*;
pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("dbstatus"),
    slug: Some("dbstatus"),
    summary: "List file breakpoints in the current session.",
    description: "Use `dbstatus` to show each file breakpoint. Assign its output to a variable to save the selected files, lines, and conditions.",
    keywords: &["dbstatus",
        "debug",
        "breakpoints"],
    related: &["dbclear",
        "dbstack"],
    sections: &[BuiltinDocumentationSection {
            heading: "List or save breakpoints",
            paragraphs: &["Run `dbstatus` to print all file breakpoints, or `dbstatus file` to list only the selected file's breakpoints.",
                "Add `-completenames` to show absolute paths and nested function names. `b = dbstatus('-completenames')` returns a column structure array you can pass to `dbstop(b)` later.",
                "An empty registry returns a 0-by-1 structure array with the same fields as a populated result. An unfiltered list includes configured warning and unsuppressed-output stops."]
        },
    ],
    examples: &[BuiltinExample {
            id: "example-1",
            title: "Query breakpoint state",
            program: "b = dbstatus;",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::RunMat,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isstruct(b) && isequal(size(b),[0 1]));"
            }
        }
    ],
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink {
            label: "dbclear",
            target: BuiltinDocumentationLinkTarget::Documentation("./dbclear")
        },
        BuiltinDocumentationLink {
            label: "dbstack",
            target: BuiltinDocumentationLinkTarget::Documentation("./dbstack")
        }
    ],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
                label: "`crates/runmat-runtime/src/builtins/introspection/debugging.rs`",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/introspection/debugging.rs")
            }
        ],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Runtime semantic tests",
            location: "crates/runmat-runtime/src/builtins/introspection/debugging.rs::tests",
        }],
        notes: &[]
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial)
}
;
