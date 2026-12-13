//! STEP files with external references, for the tests that check every STEP read refuses them.
//! Included with `#[path]` by `step_import_kernel.rs` (design imports) and
//! `step_external_references.rs` (exchange imports), and by the runtime's geometry tests; each
//! uses part of it.
#![allow(dead_code)]

/// The bracket every external-reference case starts from.
pub fn bracket() -> String {
    // Relative to this file, so the runtime's tests can include it too.
    include_str!("../../../../../docs/simulation/examples/geometry/bracket.step").to_string()
}

const BRACKET_PRODUCT: &str = "#1840=PRODUCT_DEFINITION('','',#1842,#1841);";

/// `text` with `entities` appended to its DATA section.
fn with_entities(text: &str, entities: &str) -> String {
    let end = text.rfind("ENDSEC;").unwrap();
    format!("{}{entities}{}", &text[..end], &text[end..])
}

/// The bracket with an external reference to `file` (a product definition with an associated
/// document file), which OCCT's transfer would open from disk.
pub fn with_external_reference(file: &str) -> String {
    let text = bracket();
    assert!(text.contains(BRACKET_PRODUCT));
    let text = text.replace(
        BRACKET_PRODUCT,
        "#1840=PRODUCT_DEFINITION_WITH_ASSOCIATED_DOCUMENTS('','',#1842,#1841,(#9001));",
    );
    with_entities(
        &text,
        &format!("#9000=DOCUMENT_TYPE('');\n#9001=DOCUMENT_FILE('{file}','',$,#9000,'',$);\n"),
    )
}

/// The bracket with an external document reference to `file` (an applied document reference
/// on its product definition, the AP214 form), which OCCT's transfer would also open.
pub fn with_external_document_reference(file: &str) -> String {
    let text = bracket();
    assert!(text.contains(BRACKET_PRODUCT));
    with_entities(
        &text,
        &format!(
            "#9000=DOCUMENT_TYPE('');\n#9001=DOCUMENT_FILE('{file}','',$,#9000,'',$);\n\
             #9002=APPLIED_DOCUMENT_REFERENCE(#9001,'',(#1840));\n"
        ),
    )
}

/// A copy of the bracket outside the test's files, for an external reference to name. If a
/// STEP read followed the reference, the import would succeed with the bracket's shapes.
pub struct OutsideFile {
    dir: std::path::PathBuf,
    pub absolute: String,
    pub traversal: String,
}

impl OutsideFile {
    pub fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("runmat-import-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("secret.step");
        std::fs::write(&file, bracket()).unwrap();
        let file = std::fs::canonicalize(file).unwrap();
        let absolute = file.to_string_lossy().into_owned();
        let cwd = std::env::current_dir().unwrap();
        let up = "../".repeat(cwd.components().count().saturating_sub(1));
        let traversal = format!("{up}{}", absolute.trim_start_matches('/'));
        Self {
            dir,
            absolute,
            traversal,
        }
    }
}

impl Drop for OutsideFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}
