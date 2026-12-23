//! One selected-provider writer authority shared by cell and spreadsheet sinks.

use std::collections::HashMap;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use super::cooperation::TabularCooperation;
use super::path::TabularFsPath;
use crate::context::RuntimeContext;
use crate::execution::staged_file;
use futures::lock::Mutex as AsyncMutex;
use runmat_filesystem::FsStagedOutput;

#[path = "write_owner/publication.rs"]
mod publication;
pub(super) use publication::error_disposition as publication_error_disposition;
pub(super) use publication::interruption_error as publication_interruption_error;

pub(super) type WriteLock = Arc<AsyncMutex<()>>;
type WeakWriteLock = Weak<AsyncMutex<()>>;
type LockKey = (usize, PathBuf);
static WRITE_LOCKS: OnceLock<Mutex<HashMap<LockKey, WeakWriteLock>>> = OnceLock::new();

pub(super) async fn write_lock_for_path(selected: &TabularFsPath) -> io::Result<WriteLock> {
    let key = (
        selected.provider_identity(),
        write_lock_key(selected).await?,
    );
    let locks = WRITE_LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut locks = locks.lock().expect("tabular write lock registry poisoned");
    if let Some(lock) = locks.get(&key).and_then(Weak::upgrade) {
        return Ok(lock);
    }
    locks.retain(|_, lock| lock.strong_count() > 0);
    let lock = Arc::new(AsyncMutex::new(()));
    locks.insert(key, Arc::downgrade(&lock));
    Ok(lock)
}

async fn write_lock_key(selected: &TabularFsPath) -> io::Result<PathBuf> {
    let path = selected.path();
    if let Ok(canonical) = selected.canonicalize_on_owner(path).await {
        return Ok(canonical);
    }
    selected.check()?;
    let mut candidate = path;
    let mut suffix = PathBuf::new();
    loop {
        if let Ok(canonical) = selected.canonicalize_on_owner(candidate).await {
            return Ok(if suffix.as_os_str().is_empty() {
                canonical
            } else {
                canonical.join(suffix)
            });
        }
        selected.check()?;
        let Some(name) = candidate.file_name() else {
            break;
        };
        let mut next_suffix = PathBuf::from(name);
        if !suffix.as_os_str().is_empty() {
            next_suffix.push(&suffix);
        }
        suffix = next_suffix;
        let Some(parent) = candidate.parent() else {
            break;
        };
        if parent == candidate {
            break;
        }
        candidate = parent;
    }
    selected.check()?;
    Ok(lexical_normalize(path))
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

pub(super) use staged_file::StagedFileError as StagedWriteError;

pub(super) async fn safe_replace_file(
    runtime: Option<&RuntimeContext>,
    cooperation: &mut TabularCooperation<'_>,
    builtin: &'static str,
    selected: &TabularFsPath,
    bytes: &[u8],
) -> Result<(), StagedWriteError> {
    let mut stage = begin_stage(cooperation, selected).await?;
    write_stage_bytes(
        runtime,
        cooperation,
        builtin,
        selected,
        stage.as_mut(),
        bytes,
    )
    .await?;
    finish_stage(runtime, cooperation, builtin, selected, stage).await
}

pub(super) async fn begin_stage(
    cooperation: &mut TabularCooperation<'_>,
    selected: &TabularFsPath,
) -> Result<Box<dyn FsStagedOutput>, StagedWriteError> {
    staged_file::begin_stage(
        cooperation,
        || selected.check(),
        || selected.begin_staged_replace(),
        "selected filesystem provider cannot stage a tabular replacement",
    )
    .await
}

pub(super) async fn write_stage_bytes(
    runtime: Option<&RuntimeContext>,
    cooperation: &mut TabularCooperation<'_>,
    builtin: &'static str,
    selected: &TabularFsPath,
    stage: &mut dyn FsStagedOutput,
    bytes: &[u8],
) -> Result<(), StagedWriteError> {
    staged_file::write_stage_bytes(
        runtime,
        cooperation,
        builtin,
        || selected.check(),
        stage,
        bytes,
        staged_file::StagedWriteMessages {
            no_progress: "staged tabular write made no progress",
            excess_progress: "staged tabular write reported excess progress",
        },
    )
    .await
}

pub(super) async fn finish_stage(
    runtime: Option<&RuntimeContext>,
    cooperation: &mut TabularCooperation<'_>,
    builtin: &'static str,
    selected: &TabularFsPath,
    stage: Box<dyn FsStagedOutput>,
) -> Result<(), StagedWriteError> {
    staged_file::finish_stage(runtime, cooperation, builtin, || selected.check(), stage).await
}

#[cfg(test)]
mod tests;
