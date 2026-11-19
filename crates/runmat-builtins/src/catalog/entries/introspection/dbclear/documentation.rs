use crate::*;
pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("dbclear"),
    slug: Some("dbclear"),
    summary: "Remove breakpoints in the current session.",
    description: "Clear a breakpoint by location or event, remove all stops in one file, or reset the session's breakpoint list.",
    keywords: &["dbclear",
        "debug",
        "breakpoints"],
    related: &["dbstatus"],
    sections: &[BuiltinDocumentationSection {
            heading: "Clear recorded stops",
            paragraphs: &["Run `dbclear all` to clear the session's file and event breakpoints.",
                "Run `dbclear in file` to clear all stops in a file. Use `dbclear in file at location` to remove the stop selected by that location in the saved revision.",
                "Use `dbclear if unsuppressed output` or `dbclear if naninf` to clear the corresponding event. Use `dbclear if warning`, `dbclear if error`, or `dbclear if caught error` to clear all stops of that kind. Add an identifier to clear a stop for a specific message. Run `dbstatus` to see which stops remain."]
        },
    ],
    examples: &[BuiltinExample {
            id: "example-1",
            title: "Clear all breakpoint state",
            program: "dbclear all",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::RunMat,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "b=dbstatus; assert(isstruct(b) && isempty(b));"
            }
        }
    ],
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink {
            label: "dbstatus",
            target: BuiltinDocumentationLinkTarget::Documentation("./dbstatus")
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
