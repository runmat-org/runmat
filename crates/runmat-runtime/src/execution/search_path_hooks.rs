//! Find a local job's `taskStartup.m` and `taskFinish.m` below `AttachedFiles`
//! (MATLAB R2026a "Share Code with Workers"): the job's `AdditionalPaths` in
//! order, then the installation's `toolbox/parallel/user` folder. A local
//! job's worker shares the client's file system, so the client reads each
//! hook once at submission; the worker compiles exactly those bytes and runs
//! one only when `AttachedFiles` holds no hook of the same name.

use std::path::{Path, PathBuf};

use runmat_execution::{
    SearchPathTaskHook, MAX_SEARCH_PATH_TASK_HOOK_BYTES, SEARCH_PATH_TASK_HOOK_FILES,
};

use crate::{context::RuntimeContext, RuntimeError};

/// The installation folder MATLAB searches last for task hooks.
pub const INSTALLATION_TASK_HOOK_FOLDER: [&str; 3] = ["toolbox", "parallel", "user"];

/// Read the hooks of a local job whose worker starts in `current_folder`
/// with `additional_paths` (relative entries resolve against that folder).
/// The browser has no worker file system or installation folder: there the
/// result is empty.
pub fn search_path_task_hooks(
    runtime: &RuntimeContext,
    current_folder: &Path,
    additional_paths: &[String],
) -> Result<Vec<SearchPathTaskHook>, RuntimeError> {
    if cfg!(target_arch = "wasm32") {
        return Ok(Vec::new());
    }
    let _scope = runtime.enter();
    let namespace = runmat_filesystem::current_provider().path_namespace();
    let mut folders: Vec<(String, PathBuf)> = additional_paths
        .iter()
        .enumerate()
        .filter(|(_, entry)| !entry.is_empty())
        .map(|(index, entry)| {
            let path = Path::new(entry);
            let folder = if namespace.is_absolute(path) {
                path.to_path_buf()
            } else {
                current_folder.join(path)
            };
            (format!("AdditionalPaths/{}", index + 1), folder)
        })
        .collect();
    if let Some(root) = crate::builtins::io::repl_fs::installation_path::configured_factory_root(
        namespace,
        current_folder,
    ) {
        let folder = INSTALLATION_TASK_HOOK_FOLDER
            .iter()
            .fold(root, |folder, part| folder.join(part));
        folders.push((INSTALLATION_TASK_HOOK_FOLDER.join("/"), folder));
    }
    let mut hooks = Vec::new();
    let mut total = 0usize;
    for file in SEARCH_PATH_TASK_HOOK_FILES {
        for (origin, folder) in &folders {
            let path = folder.join(file);
            match runmat_filesystem::metadata(&path) {
                Ok(metadata) if metadata.is_file() => {}
                _ => continue,
            }
            let bytes = runmat_filesystem::read(&path).map_err(|error| {
                hook_error(
                    "RunMat:batch:TaskHookUnreadable",
                    format!("batch could not read {}: {error}", path.display()),
                )
            })?;
            total = total.saturating_add(bytes.len());
            if total > MAX_SEARCH_PATH_TASK_HOOK_BYTES {
                return Err(hook_error(
                    "RunMat:batch:TaskHookTooLarge",
                    "batch taskStartup.m and taskFinish.m sources exceed 1 MiB".to_string(),
                ));
            }
            let source = String::from_utf8(bytes).map_err(|_| {
                hook_error(
                    "RunMat:batch:TaskHookUnreadable",
                    format!("batch task hook {} is not UTF-8 text", path.display()),
                )
            })?;
            hooks.push(SearchPathTaskHook::new(
                file,
                format!("{origin}/{file}"),
                source,
            ));
            break;
        }
    }
    Ok(hooks)
}

/// The submitting client's current folder, where a local job's worker
/// starts when the job names no `CurrentFolder`.
pub fn client_current_folder(runtime: &RuntimeContext) -> Result<PathBuf, RuntimeError> {
    let _scope = runtime.enter();
    runmat_filesystem::current_dir().map_err(|error| {
        hook_error(
            "RunMat:submit:InvalidCurrentFolder",
            format!("submit could not read the client's current folder: {error}"),
        )
    })
}

fn hook_error(identifier: &str, message: String) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier(identifier)
        .build()
}
