//! Task hooks a local job's client found below `AttachedFiles` (MATLAB
//! R2026a "Share Code with Workers": `AttachedFiles`, then `AdditionalPaths`,
//! then the worker installation's `toolbox/parallel/user` folder).
use serde::{Deserialize, Serialize};

use crate::Digest;

/// Largest combined source of the hooks one job carries.
pub const MAX_SEARCH_PATH_TASK_HOOK_BYTES: usize = 1024 * 1024;

/// The hook file names a worker looks up for each task.
pub const SEARCH_PATH_TASK_HOOK_FILES: [&str; 2] = ["taskStartup.m", "taskFinish.m"];

/// One `taskStartup.m` or `taskFinish.m` the client read from the first
/// tier below `AttachedFiles` that holds it. A local job's worker shares
/// the client's file system, so the client reads the file once at submission
/// and the worker compiles exactly these bytes; the worker never reopens a
/// path. The worker runs it only when `AttachedFiles` has no hook of the
/// same name.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchPathTaskHook {
    /// `taskStartup.m` or `taskFinish.m`.
    pub file: String,
    /// Where the client found it, for diagnostics: `AdditionalPaths/<n>/<file>`
    /// (1-based entry) or `toolbox/parallel/user/<file>`.
    pub origin: String,
    pub digest: Digest,
    pub source: String,
}

impl SearchPathTaskHook {
    pub fn new(file: &str, origin: String, source: String) -> Self {
        Self {
            file: file.to_owned(),
            digest: Digest::sha256(source.as_bytes()),
            origin,
            source,
        }
    }

    /// At most one hook per file name, each with its exact digest, within
    /// the combined source bound.
    pub fn validate_all(hooks: &[Self]) -> Result<(), crate::ContractError> {
        let invalid = |reason: &str| -> Result<(), crate::ContractError> {
            Err(crate::ContractError::invalid(
                "search-path task hooks",
                reason,
            ))
        };
        let mut total = 0usize;
        for (index, hook) in hooks.iter().enumerate() {
            if !SEARCH_PATH_TASK_HOOK_FILES.contains(&hook.file.as_str()) {
                return invalid("a hook must be taskStartup.m or taskFinish.m");
            }
            if hooks[..index].iter().any(|prior| prior.file == hook.file) {
                return invalid("a hook file appears more than once");
            }
            if hook.origin.rsplit('/').next() != Some(hook.file.as_str())
                || hook.origin.len() > 4096
                || hook.origin.contains('\0')
            {
                return invalid("a hook origin must end in its file name");
            }
            if hook.digest != Digest::sha256(hook.source.as_bytes()) {
                return invalid("a hook differs from its captured digest");
            }
            total = total.saturating_add(hook.source.len());
        }
        if total > MAX_SEARCH_PATH_TASK_HOOK_BYTES {
            return invalid("task hook sources exceed 1 MiB");
        }
        Ok(())
    }
}
