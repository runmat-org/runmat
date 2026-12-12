#![cfg(feature = "occt-kernel")]
//! A part's `import(source = …)` on an [`OcctKernel::imports_only`] kernel, the kernel the
//! servers' design tools run other people's designs on: it reads only the files the host passed
//! ([`with_step_imports`]). A source outside them (an absolute path, a `../` path that leaves
//! the project, a device such as `/dev/zero`) fails and nothing is read from disk. A STEP file
//! that names other files (external references) is refused before OCCT opens them, and a local
//! kernel refuses a special file instead of reading it without end.

use std::collections::BTreeMap;
use std::sync::Arc;

use runmat_geometry_io::{step_imports, with_step_imports, ImportSource, OcctKernel};
use runmat_geometry_kernel::op::{Kernel, KernelError, KernelOp};

fn bracket() -> String {
    std::fs::read_to_string(format!(
        "{}/../../../docs/simulation/examples/geometry/bracket.step",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

/// A STEP file at an absolute path on disk, outside any table, and the same file named by a
/// `../` path from the working directory; removed on drop.
struct OutsideFile {
    dir: std::path::PathBuf,
    absolute: String,
    traversal: String,
}

impl OutsideFile {
    fn new(name: &str, text: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "runmat-import-sandbox-{name}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("secret.step");
        std::fs::write(&file, text).unwrap();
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

fn import_with(kernel: &OcctKernel, source: &str) -> Result<usize, KernelError> {
    let out = kernel.execute(
        &KernelOp::Import {
            source: source.into(),
            digest: "x".into(),
        },
        &[],
    )?;
    Ok(out.bodies.len())
}

fn assert_not_passed(result: Result<usize, KernelError>, source: &str) {
    let err = result.expect_err(source);
    assert!(
        format!("{err:?}").contains("isn't among the files passed"),
        "{source}: {err:?}"
    );
}

/// The project's files a host gathers for a part: one STEP file.
fn project() -> BTreeMap<String, String> {
    let mut files = BTreeMap::new();
    files.insert("/p/geometry/bracket.step".to_string(), bracket());
    files
}

#[cfg(unix)]
#[test]
fn an_imports_only_kernel_reads_only_the_host_table() {
    let outside = OutsideFile::new("table", &bracket());
    // A local kernel (Desktop, the CLI) still reads its user's disk by both names.
    for source in [&outside.absolute, &outside.traversal] {
        assert!(
            import_with(&OcctKernel::new(), source).unwrap() > 0,
            "{source}"
        );
    }
    let sources = [
        outside.absolute.as_str(),
        outside.traversal.as_str(),
        "/dev/zero",
        "../../../../../../../../dev/zero",
    ];
    // Without a table nothing is passed, so nothing imports.
    for source in sources {
        assert_not_passed(import_with(&OcctKernel::imports_only(), source), source);
    }
    with_step_imports(step_imports(&project()), || {
        for source in sources {
            assert_not_passed(import_with(&OcctKernel::imports_only(), source), source);
        }
        // A file in the table imports, by a path relative to its part and by its project path.
        assert!(import_with(&OcctKernel::imports_only(), "../geometry/bracket.step").unwrap() > 0);
        assert!(import_with(&OcctKernel::imports_only(), "/p/geometry/bracket.step").unwrap() > 0);
    });
    // The table lasts only while its scope runs.
    assert_not_passed(
        import_with(&OcctKernel::imports_only(), "../geometry/bracket.step"),
        "after the scope",
    );
}

#[test]
fn an_imports_only_kernel_reads_its_own_imports() {
    let mut kernel = OcctKernel::imports_only();
    kernel.imports.insert(
        "bracket.step".into(),
        ImportSource::StepText(Arc::from(bracket().as_str())),
    );
    assert!(import_with(&kernel, "bracket.step").unwrap() > 0);
}

#[cfg(unix)]
#[test]
fn a_local_kernel_refuses_a_special_file_instead_of_reading_it() {
    let err = import_with(&OcctKernel::new(), "/dev/zero").unwrap_err();
    assert!(
        format!("{err:?}").contains("isn't a regular file"),
        "{err:?}"
    );
}

/// The bracket with an external reference to `file` (a product definition with an associated
/// document file), which OCCT's transfer would open from disk.
fn with_external_reference(file: &str) -> String {
    let text = bracket();
    let product = "#1840=PRODUCT_DEFINITION('','',#1842,#1841);";
    assert!(text.contains(product));
    let text = text.replace(
        product,
        "#1840=PRODUCT_DEFINITION_WITH_ASSOCIATED_DOCUMENTS('','',#1842,#1841,(#9001));",
    );
    let end = text.rfind("ENDSEC;").unwrap();
    format!(
        "{}#9000=DOCUMENT_TYPE('');\n#9001=DOCUMENT_FILE('{file}','',$,#9000,'',$);\n{}",
        &text[..end],
        &text[end..]
    )
}

#[test]
fn a_step_file_that_references_other_files_is_refused() {
    let outside = OutsideFile::new("extern", &bracket());
    let mut files = BTreeMap::new();
    files.insert(
        "/p/assembly.step".to_string(),
        with_external_reference(&outside.absolute),
    );
    for kernel in [OcctKernel::imports_only(), OcctKernel::new()] {
        let mut kernel = kernel;
        kernel.imports = step_imports(&files);
        let err = import_with(&kernel, "assembly.step").unwrap_err();
        assert!(
            format!("{err:?}").contains("external references"),
            "{err:?}"
        );
    }
}
