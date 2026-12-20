use crate::*;
pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog, title: Some("zip"), slug: Some("zip"),
    summary:"Compress files and folders into a ZIP archive.",
    description:"Relative input paths retain their folder structure. Supply a root folder to resolve relative paths from that location. Absolute files use only their final name.",
    keywords:&["zip","archive"],related:&["unzip","gzip"],
    sections:&[BuiltinDocumentationSection{heading:"File selection",paragraphs:&["Pass a path, a list of paths or a wildcard. RunMat includes nested folders and adds .zip to the archive name if necessary. Symbolic links and duplicate member names cause errors."]}],
    examples: &[BuiltinExample {
        id: "example-1", title: "Use isolated filesystem inputs",
        program: "files = zip(\"packed.zip\", \"input.txt\");\nrestored = unzip(\"packed.zip\", \"restored\");\ntext = fileread(restored{1});", display_output: Some("The output preserves file content and the documented result shape."),
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::NativeFilesystem,
        fixture: BuiltinExampleFixture::Filesystem(BuiltinFilesystemFixture {
            id: BuiltinExampleFixtureId { local_name: "text-files" },
            root: BuiltinFilesystemRoot::IsolatedWorkspace,
            entries: &[BuiltinFilesystemEntry::File { relative_path: "input.txt", content: BuiltinFixtureContent::Utf8("alpha\nbeta\n") }],
        }),
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(iscell(files)); assert(isequal(size(files), [1 1])); assert(ischar(files{1})); assert(strcmp(text, sprintf(\"alpha\\nbeta\\n\")));" },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "Runtime domain", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/io/archive/gzip/zip_writer.rs") }],
        verification:&[BuiltinEvidenceReference{kind:BuiltinEvidenceKind::UnitTest,label:"Nested binary member round trip",location:"builtins::io::archive::gzip::tests::gzip_and_gunzip_round_trip_file"}],
        notes:&[],
    },
    introduced: None, status: Some(BuiltinDocumentationStatus::Stable),
};
