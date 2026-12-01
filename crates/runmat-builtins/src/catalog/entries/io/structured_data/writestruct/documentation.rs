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
            "A scalar structure becomes a JSON object. A row or column structure vector becomes a single list of objects, including when it is stored in a field. Structure matrices use nested arrays. Whole double and single values keep a decimal point, so 5 is written as 5.0; integer classes are written without one. Missing values become null. Set PreserveInfAndNaN to false to write non-finite numbers as null for strict JSON readers. The default preserves NaN, Infinity, and -Infinity as bare literals.",
        ] },
        BuiltinDocumentationSection { heading: "XML", paragraphs: &[
            "Pass a scalar root structure. Fields become child elements. Nested structure arrays, cell arrays, and nonscalar arrays of strings, logicals, integers, or real single- or double-precision values produce one repeated element per value with the field name, in column-major order. Repeated elements preserve order but not shape, so `readstruct` reads a matrix field back as a vector. An empty array produces an element with empty content. Integers retain their exact decimal value. Missing text and NaN produce empty content.",
            "Set StructNodeName to rename the default struct root. A field such as revisionAttribute becomes a revision attribute. Set AttributeSuffix to use a different suffix. Attribute fields must contain scalar values. Tabs, newlines, and carriage returns in attribute values are written as character references so an XML reader can recover them.",
        ] },
        BuiltinDocumentationSection { heading: "Filesystem and limits", paragraphs: &[
            "The filename is a path in the filesystem selected for the running session, or a remote location: `s3://bucket/path/file.json`, `wasbs://container@account/path/file.xml`, `gs://bucket/path/file.json`, `hdfs:///path/file.xml` or `hdfs://host:port/path/file.xml`, or `runmat-server://org/project/path/file.json` for a file in a RunMat server project. Give the full path; folders are created as needed. Credentials come from the environment variables MATLAB documents in Work with Remote Data (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_DEFAULT_REGION`; `MW_WASB_SAS_TOKEN` or `MW_WASB_SECRET_KEY`; the Hadoop installation variables), plus `GOOGLE_APPLICATION_CREDENTIALS` for `gs://` and `RUNMAT_SERVER_URL` and `RUNMAT_API_KEY` for `runmat-server://`. Remote locations are not yet available in the browser. Serialization uses host memory and requires an unbounded workspace.",
            "XML does not support nonscalar roots or typed complex, datetime, or duration values.",
        ] },
    ],
    examples: &[BuiltinExample {
        id: "write-xml", title: "Export a configuration",
        program: "S = struct('speed', 12, 'unitAttribute', 'm/s');\nwritestruct(S, 'config.xml', StructNodeName='config');",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::NativeFilesystem,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "doc = xmlread('config.xml'); assert(strcmp(doc.DocumentElement.TagName, 'config'));" },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[
        BuiltinDocumentationLink { label: "JSON encoding", target: BuiltinDocumentationLinkTarget::Builtin("jsonencode") },
        BuiltinDocumentationLink { label: "Read XML structure", target: BuiltinDocumentationLinkTarget::Builtin("readstruct") },
        BuiltinDocumentationLink { label: "MathWorks writestruct reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2025a/matlab/ref/writestruct.html") },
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
    status: Some(BuiltinDocumentationStatus::Partial),
};
