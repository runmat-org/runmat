#![cfg(feature = "occt-kernel")]
//! A part's `import(source = …)` on the OCCT kernel: the file comes from the host (the files it
//! gathered, else the RunMat filesystem), never from the process's working directory, and the
//! imported body keeps every face its file gives it.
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
