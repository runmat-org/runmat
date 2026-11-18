use crate::*;

pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("writestruct"),
    slug: Some("writestruct"),
    summary: "Write structured data to JSON or XML.",
    description: "Call `writestruct(S, filename)` to write a structure through the active filesystem. Use a `.json` or `.xml` extension, or choose a format with `FileType`. The command overwrites an existing destination and returns no output.",
    keywords: &["writestruct", "json", "xml", "export", "struct"],
    related: &["readstruct", "jsonencode", "xmlwrite"],
    sections: &[
        BuiltinDocumentationSection { heading: "Format and indentation", paragraphs: &[
            "Set FileType to 'json' or 'xml' to override the extension. The file uses UTF-8. PrettyPrint defaults to true and indents by four spaces. Set it to false for compact output.",
        ] },
        BuiltinDocumentationSection { heading: "JSON", paragraphs: &[
            "A scalar structure becomes a JSON object. A structure array becomes an array of objects. Missing values become null. Set PreserveInfAndNaN to false to write non-finite numbers as null for strict JSON readers. The default preserves NaN, Infinity, and -Infinity as bare literals.",
        ] },
        BuiltinDocumentationSection { heading: "XML", paragraphs: &[
            "Pass a scalar root structure. Fields become child elements; nested structures become branches. Set StructNodeName to rename the default struct root. A field such as revisionAttribute becomes a revision attribute. Set AttributeSuffix to select a different suffix. Missing scalar text and NaN produce empty element content.",
        ] },
        BuiltinDocumentationSection { heading: "Filesystem and limits", paragraphs: &[
            "The writer uses the filesystem provider selected for the running session. Support depends on that provider; writestruct does not open a cloud connection. Serialization uses host memory and requires an unbounded workspace. XML root arrays and nonscalar primitive fields are not supported yet.",
        ] },
    ],
    examples: &[BuiltinExample {
        id: "write-xml", title: "Export a configuration",
        program: "S = struct('speed', 12, 'unitAttribute', 'm/s');\nwritestruct(S, 'config.xml', StructNodeName='config');",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::NativeFilesystem,
        fixture: BuiltinExampleFixture::Filesystem(BuiltinFilesystemFixture {
            id: BuiltinExampleFixtureId { local_name: "writestruct-xml" },
            root: BuiltinFilesystemRoot::IsolatedWorkspace,
            entries: &[],
        }),
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "doc = xmlread('config.xml'); assert(strcmp(doc.DocumentElement.TagName, 'config'));" },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[
        BuiltinDocumentationLink { label: "JSON encoding", target: BuiltinDocumentationLinkTarget::Builtin("jsonencode") },
        BuiltinDocumentationLink { label: "Read XML structure", target: BuiltinDocumentationLinkTarget::Builtin("readstruct") },
    ],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Structure writer",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/io/repl_fs/xml/writestruct.rs"),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Filesystem publication and options",
            location: "builtins::io::repl_fs::xml::writestruct::tests::writestruct_uses_selected_provider_for_xml_and_json",
        }],
        notes: &[],
    },
    introduced: None,
    status: None,
};
