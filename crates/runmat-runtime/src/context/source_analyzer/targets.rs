//! Discover source files with the captured Runtime filesystem traversal owner.
use super::{
    resolve::{has_m_extension, path_failure, resolve_file},
    AnalyzerPathMode, RuntimeContext,
};
use crate::builtins::common::{
    fs::{enumeration, expand_user_path},
    path_search::path_is_directory,
};
use crate::BuiltinResult;
use runmat_filesystem as vfs;
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

pub(super) async fn discover(
    runtime: &RuntimeContext,
    builtin: &'static str,
    requested: &[String],
    roots: &[PathBuf],
    descend: bool,
) -> BuiltinResult<Vec<PathBuf>> {
    let defaults = [String::from(".")];
    let requested = if requested.is_empty() {
        &defaults[..]
    } else {
        requested
    };
    let mut seen_files = HashSet::new();
    let mut seen_folders = HashSet::new();
    let mut output = Vec::new();
    let mut cooperation = runtime.cpu_cooperation();
    for selector in requested {
        let expanded = expand_user_path(selector, builtin).map_err(|error| {
            path_failure(
                builtin,
                std::io::Error::new(std::io::ErrorKind::InvalidInput, error),
            )
        })?;
        let path = Path::new(&expanded);
        if !selector.is_empty()
            && path_is_directory(path)
                .await
                .map_err(|error| error.into_runtime_error(builtin))?
        {
            let mut pending = vec![path.to_path_buf()];
            let mut selected = Vec::new();
            while let Some(folder) = pending.pop() {
                let folder = vfs::canonicalize_async(&folder)
                    .await
                    .map_err(|error| path_failure(builtin, error))?;
                if !seen_folders.insert(folder.clone()) {
                    continue;
                }
                let entries = enumeration::directory(&folder)
                    .await
                    .map_err(|error| path_failure(builtin, error))?;
                for entry in entries {
                    cooperation
                        .checkpoint(1)
                        .await
                        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
                    let Some(name) = entry.path.file_name() else {
                        continue;
                    };
                    let path = folder.join(name);
                    if descend && entry.recursable {
                        pending.push(path);
                    } else if entry.metadata.is_file() && has_m_extension(&path) {
                        let resolved = vfs::canonicalize_async(&path)
                            .await
                            .map_err(|error| path_failure(builtin, error))?;
                        if seen_files.insert(resolved.clone()) {
                            selected.push(resolved);
                        }
                    }
                }
            }
            selected.sort();
            output.extend(selected);
        } else {
            let path = resolve_file(builtin, selector, roots, AnalyzerPathMode::Search).await?;
            if seen_files.insert(path.clone()) {
                output.push(path);
            }
        }
    }
    Ok(output)
}
