//! Up-to-date checks for tasks that declare `Inputs` or `Outputs`.
//!
//! After a task completes, the runner stores a digest of the task name, the
//! BuildFile text, and the content of every input and output file in
//! `<plan root>/.buildtool/<task>.trace`. A later run skips the task when the
//! digest is unchanged and every declared output exists.

use runmat_runtime::context::{expand_file_patterns, BuildTaskIncremental};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

const TRACE_FOLDER: &str = ".buildtool";
const TRACE_VERSION: &[u8] = b"runmat-buildtool-trace-v1\0";

fn trace_path(root: &Path, task: &str) -> PathBuf {
    root.join(TRACE_FOLDER).join(format!("{task}.trace"))
}

/// Hash every file at or below `path`. Folders contribute their files in
/// sorted order; a missing path contributes a marker so that creating it
/// later changes the digest.
async fn hash_path(digest: &mut Sha256, path: &Path) {
    let mut pending = vec![path.to_path_buf()];
    while let Some(next) = pending.pop() {
        digest.update(next.to_string_lossy().as_bytes());
        digest.update([0]);
        match runmat_filesystem::metadata_async(&next).await {
            Ok(metadata) if metadata.is_dir() => {
                digest.update(b"dir\0");
                let mut children = runmat_filesystem::read_dir_async(&next)
                    .await
                    .map(|entries| {
                        entries
                            .into_iter()
                            .filter(|entry| entry.file_name() != TRACE_FOLDER)
                            .map(|entry| entry.path().to_path_buf())
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                children.sort();
                // Reverse so the stack visits children in sorted order.
                pending.extend(children.into_iter().rev());
            }
            Ok(_) => match runmat_filesystem::read_async(&next).await {
                Ok(bytes) => {
                    digest.update(b"file\0");
                    digest.update(Sha256::digest(&bytes));
                }
                Err(_) => digest.update(b"unreadable\0"),
            },
            Err(_) => digest.update(b"missing\0"),
        }
    }
}

async fn digest(root: &Path, task: &str, declared: &BuildTaskIncremental) -> String {
    let mut digest = Sha256::new();
    digest.update(TRACE_VERSION);
    digest.update(task.as_bytes());
    digest.update([0]);
    // Editing the BuildFile can change the task's actions.
    match runmat_filesystem::read_async(root.join("buildfile.m")).await {
        Ok(bytes) => digest.update(Sha256::digest(&bytes)),
        Err(_) => digest.update(b"no-buildfile\0"),
    }
    for (label, patterns) in [
        (&b"inputs\0"[..], &declared.inputs),
        (&b"outputs\0"[..], &declared.outputs),
    ] {
        digest.update(label);
        for pattern in patterns {
            digest.update(pattern.as_bytes());
            digest.update([0]);
        }
        for path in expand_file_patterns(root, patterns).await {
            hash_path(&mut digest, &path).await;
        }
    }
    digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Every declared output exists: a plain path must exist and a wildcard
/// pattern must match at least one file or folder.
async fn outputs_exist(root: &Path, outputs: &[String]) -> bool {
    for pattern in outputs {
        let matches = expand_file_patterns(root, std::slice::from_ref(pattern)).await;
        if matches.is_empty() {
            return false;
        }
        for path in matches {
            if runmat_filesystem::metadata_async(&path).await.is_err() {
                return false;
            }
        }
    }
    true
}

/// Whether the task can be skipped as up to date.
pub(crate) async fn is_up_to_date(
    root: &Path,
    task: &str,
    declared: &BuildTaskIncremental,
) -> bool {
    if !declared.participates() || !outputs_exist(root, &declared.outputs).await {
        return false;
    }
    let Ok(stored) = runmat_filesystem::read_to_string_async(trace_path(root, task)).await else {
        return false;
    };
    stored.trim() == digest(root, task, declared).await
}

/// Record the state after a successful run. A trace that cannot be written
/// only means the next run executes the task again.
pub(crate) async fn record(root: &Path, task: &str, declared: &BuildTaskIncremental) {
    if !declared.participates() {
        return;
    }
    let path = trace_path(root, task);
    let value = digest(root, task, declared).await;
    if let Some(folder) = path.parent() {
        let _ = runmat_filesystem::create_dir_all_async(folder).await;
    }
    let _ = runmat_filesystem::write_async(&path, value.as_bytes()).await;
}

/// Remove the trace of a task that did not complete, so that a later run
/// does not skip it on an older successful state.
pub(crate) async fn forget(root: &Path, task: &str, declared: &BuildTaskIncremental) {
    if declared.participates() {
        let _ = runmat_filesystem::remove_file_async(trace_path(root, task)).await;
    }
}

/// The action of a `CleanTask`: delete every file and folder that the given
/// tasks declare as `Outputs`, and their stored traces, so the next build
/// runs them again. Paths that are already gone are not an error.
pub(crate) async fn clean(root: &Path, tasks: &[(&str, &BuildTaskIncremental)]) {
    for (task, declared) in tasks {
        for path in expand_file_patterns(root, &declared.outputs).await {
            match runmat_filesystem::metadata_async(&path).await {
                Ok(metadata) if metadata.is_dir() => {
                    let _ = runmat_filesystem::remove_dir_all_async(&path).await;
                }
                Ok(_) => {
                    let _ = runmat_filesystem::remove_file_async(&path).await;
                }
                Err(_) => {}
            }
        }
        let _ = runmat_filesystem::remove_file_async(trace_path(root, task)).await;
    }
}
