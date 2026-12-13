#![cfg(feature = "occt-kernel")]
//! A part's `import(source = …)` on the OCCT kernel: the file comes from the host (the files it
//! gathered, else the RunMat filesystem), never from the process's working directory, and the
//! imported body keeps every face its file gives it. A host that passes a table passes every
//! file the evaluation may read: a source outside it (an absolute path, a `../` path that leaves
//! the project) fails and nothing is read from any filesystem, so a server running someone's
//! design never reads its own disk.
//!
//! Keeping the faces is also the guard for a process crash: the import's output step used to run
//! OCCT's same-domain unification over the imported shape, and on some multi-body assemblies
//! whose faces share one name (exporters that write `NONE` for every face) OCCT 7.8
//! dereferenced an empty sequence inside `ShapeUpgrade_UnifySameDomain::IntUnifyFaces`.

use std::collections::BTreeMap;
use std::sync::Arc;

use runmat_geometry_io::{step_imports, with_step_imports, OcctKernel};
use runmat_geometry_kernel::op::{Kernel, KernelError, KernelOp};

fn bracket() -> String {
    std::fs::read_to_string(format!(
        "{}/../../../docs/simulation/examples/geometry/bracket.step",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn import(source: &str, digest: &str) -> Result<Vec<usize>, KernelError> {
    let out = OcctKernel::new().execute(
        &KernelOp::Import {
            source: source.into(),
            digest: digest.into(),
        },
        &[],
    )?;
    Ok(out.bodies.iter().map(|b| b.topology.faces.len()).collect())
}

/// The same text with every face named `NONE`, as some exporters write it.
fn faces_named_none(text: &str) -> String {
    text.lines()
        .map(|line| match line.find("ADVANCED_FACE(") {
            Some(at) => {
                let rest = &line[at + "ADVANCED_FACE(".len()..];
                match rest.find(',') {
                    Some(comma) => format!("{}ADVANCED_FACE('NONE'{}", &line[..at], &rest[comma..]),
                    None => line.to_owned(),
                }
            }
            None => line.to_owned(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn a_gathered_step_file_imports_with_every_face_by_any_letter_case_and_relative_path() {
    let text = bracket();
    let faces_in_file = text.matches("ADVANCED_FACE").count();
    let mut files = BTreeMap::new();
    files.insert("/p/geometry/Bracket.STEP".to_string(), text);
    let faces = with_step_imports(step_imports(&files), || {
        import("../geometry/Bracket.STEP", "x")
    })
    .unwrap();
    assert_eq!(faces.iter().sum::<usize>(), faces_in_file, "{faces:?}");
}

#[test]
fn faces_that_share_one_name_stay_separate() {
    let text = faces_named_none(&bracket());
    let faces_in_file = text.matches("ADVANCED_FACE('NONE'").count();
    assert!(faces_in_file > 0);
    let mut files = BTreeMap::new();
    files.insert("/p/none.step".to_string(), text);
    let faces = with_step_imports(step_imports(&files), || import("none.step", "x")).unwrap();
    assert_eq!(faces.iter().sum::<usize>(), faces_in_file, "{faces:?}");
}

#[test]
fn a_file_not_gathered_is_read_through_the_runmat_filesystem() {
    // Tests that read through the process-wide provider take turns with ones that replace it.
    let _fs = runmat_filesystem::provider_override_lock();
    let provider = Arc::new(runmat_filesystem::MemoryFsProvider::new());
    provider
        .write_project_path("/mem/geometry/bracket.step", bracket().as_bytes())
        .unwrap();
    let mut kernel = OcctKernel::new();
    kernel.root = Some("/mem/geometry".into());
    let faces = runmat_filesystem::with_provider_override(provider, || {
        kernel.execute(
            &KernelOp::Import {
                source: "bracket.step".into(),
                digest: "x".into(),
            },
            &[],
        )
    })
    .unwrap();
    assert!(!faces.bodies.is_empty());
    // Not on disk under the working directory, and not in memory under this name: an error
    // that names the source, never a crash.
    let err = import("missing/none.step", "x").unwrap_err();
    assert!(format!("{err:?}").contains("missing/none.step"), "{err:?}");
}

#[test]
fn a_changed_file_fails_its_recorded_digest() {
    let mut files = BTreeMap::new();
    files.insert("/p/b.step".to_string(), bracket());
    let err =
        with_step_imports(step_imports(&files), || import("b.step", &"0".repeat(64))).unwrap_err();
    assert!(
        format!("{err:?}").contains("changed since its digest"),
        "{err:?}"
    );
}

/// A STEP file outside any table, at an absolute path on disk, and the same file named by a
/// `../` path from the working directory; removed on drop.
struct OutsideFile {
    dir: std::path::PathBuf,
    absolute: String,
    traversal: String,
}

impl OutsideFile {
    fn new(name: &str) -> Self {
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

#[cfg(unix)]
#[test]
fn a_host_table_is_the_only_source_an_import_reads() {
    // Tests that read through the process-wide provider take turns with ones that replace it.
    let _fs = runmat_filesystem::provider_override_lock();
    let outside = OutsideFile::new("table");
    // Without a table (a local host), both names reach the file on disk.
    for source in [&outside.absolute, &outside.traversal] {
        assert!(
            import_with(&OcctKernel::new(), source).unwrap() > 0,
            "{source}"
        );
    }
    let mut files = BTreeMap::new();
    files.insert("/p/geometry/bracket.step".to_string(), bracket());
    with_step_imports(step_imports(&files), || {
        for source in [&outside.absolute, &outside.traversal] {
            let err = import_with(&OcctKernel::new(), source).unwrap_err();
            let message = format!("{err:?}");
            assert!(
                message.contains("isn't among the files passed"),
                "{source}: {message}"
            );
        }
        // A file in the table still imports, by a path relative to its part.
        assert!(import_with(&OcctKernel::new(), "../geometry/bracket.step").unwrap() > 0);
    });
}

#[test]
fn a_host_table_is_not_widened_by_the_runmat_filesystem() {
    // Tests that read through the process-wide provider take turns with ones that replace it.
    let _fs = runmat_filesystem::provider_override_lock();
    // The installed provider holds the file, and a kernel without a table reads it there; with a
    // table that doesn't list it, the provider is never asked.
    let provider = Arc::new(runmat_filesystem::MemoryFsProvider::new());
    provider
        .write_project_path("/srv/secret.step", bracket().as_bytes())
        .unwrap();
    runmat_filesystem::with_provider_override(provider, || {
        assert!(import_with(&OcctKernel::new(), "/srv/secret.step").unwrap() > 0);
        let err = with_step_imports(BTreeMap::new(), || {
            import_with(&OcctKernel::new(), "/srv/secret.step")
        })
        .unwrap_err();
        assert!(
            format!("{err:?}").contains("isn't among the files passed"),
            "{err:?}"
        );
    });
}

#[cfg(unix)]
#[test]
fn an_imports_only_kernel_reads_no_filesystem_without_a_table() {
    // Tests that read through the process-wide provider take turns with ones that replace it.
    let _fs = runmat_filesystem::provider_override_lock();
    let outside = OutsideFile::new("only");
    for source in [&outside.absolute, &outside.traversal] {
        let err = import_with(&OcctKernel::imports_only(), source).unwrap_err();
        assert!(
            format!("{err:?}").contains("isn't among the files passed"),
            "{source}: {err:?}"
        );
    }
    let mut kernel = OcctKernel::imports_only();
    kernel.imports.insert(
        "bracket.step".into(),
        runmat_geometry_io::ImportSource::StepText(Arc::from(bracket().as_str())),
    );
    assert!(import_with(&kernel, "bracket.step").unwrap() > 0);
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
    let outside = OutsideFile::new("extern");
    let mut files = BTreeMap::new();
    files.insert(
        "/p/assembly.step".to_string(),
        with_external_reference(&outside.absolute),
    );
    let err = with_step_imports(step_imports(&files), || {
        import_with(&OcctKernel::new(), "assembly.step")
    })
    .unwrap_err();
    assert!(
        format!("{err:?}").contains("external references"),
        "{err:?}"
    );
}
