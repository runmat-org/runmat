//! `matlab.buildtool.tasks.PcodeTask`: which P-code file each source file
//! produces, and the task action that writes them.
//!
//! A source file produces `<OutputFolder>/<name>.p`. A source folder produces
//! one P-code file per `.m` file at any depth below it, keeping the folder
//! structure under the output folder; `PreserveSourceFolder` also keeps the
//! source folder's own name. Wildcard patterns name files, so each match goes
//! directly under the output folder.

use super::expand_file_patterns;
use crate::builtins::io::repl_fs::pcode::{encode_pcode_source, PcodeAlgorithm};
use crate::RuntimeError;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub struct PcodeTaskSettings {
    /// Source files, folders and wildcard patterns.
    pub source: Vec<String>,
    pub output_folder: String,
    /// `"R2022a"` (the default) or `"R2007b"`.
    pub algorithm: String,
    pub preserve_source_folder: bool,
    /// The P-code files the sources produced when the task was constructed,
    /// relative to the folder it was constructed in.
    pub pcode_files: Vec<String>,
}

fn has_wildcard(item: &str) -> bool {
    item.contains(['*', '?'])
}

fn is_source_file(path: &Path) -> bool {
    path.extension().is_some_and(|extension| extension == "m")
}

fn p_name(path: &Path) -> PathBuf {
    path.with_extension("p")
}

/// Every source `.m` file the settings name now, with the P-code file it
/// produces. Relative entries resolve against `root`.
pub(crate) async fn pcode_targets(
    root: &Path,
    settings: &PcodeTaskSettings,
) -> Vec<(PathBuf, PathBuf)> {
    let resolve = |item: &str| {
        if Path::new(item).is_absolute() || root.as_os_str().is_empty() {
            PathBuf::from(item)
        } else {
            root.join(item)
        }
    };
    let output = resolve(&settings.output_folder);
    let mut targets = Vec::new();
    for item in &settings.source {
        if has_wildcard(item) {
            for source in expand_file_patterns(root, std::slice::from_ref(item)).await {
                if is_source_file(&source) {
                    if let Some(name) = source.file_name() {
                        let target = output.join(p_name(Path::new(name)));
                        targets.push((source, target));
                    }
                }
            }
            continue;
        }
        let path = resolve(item);
        let is_folder = runmat_filesystem::metadata_async(&path)
            .await
            .is_ok_and(|metadata| metadata.is_dir());
        if !is_folder {
            if let Some(name) = path.file_name() {
                targets.push((path.clone(), output.join(p_name(Path::new(name)))));
            }
            continue;
        }
        let base = if settings.preserve_source_folder {
            path.file_name()
                .map(|name| output.join(name))
                .unwrap_or_else(|| output.clone())
        } else {
            output.clone()
        };
        let pattern = format!("{}/**/*.m", item.trim_end_matches(['/', '\\']));
        for source in expand_file_patterns(root, &[pattern]).await {
            if let Ok(relative) = source.strip_prefix(&path) {
                let target = base.join(p_name(relative));
                targets.push((source, target));
            }
        }
    }
    targets.dedup();
    targets
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn parse_algorithm(label: &str) -> Option<&'static str> {
    ["R2022a", "R2007b"]
        .into_iter()
        .find(|known| known.eq_ignore_ascii_case(label))
}

/// Write one P-code file for each source file. Stops at the first file that
/// cannot be read or written.
pub async fn run_pcode_task(root: &Path, settings: &PcodeTaskSettings) -> Result<(), RuntimeError> {
    let failure = |message: String| {
        crate::build_runtime_error(message)
            .with_identifier("RunMat:buildtool:PcodeTaskFailed")
            .build()
    };
    let algorithm = match settings.algorithm.as_str() {
        "R2007b" => PcodeAlgorithm::R2007b,
        _ => PcodeAlgorithm::R2022a,
    };
    let output = if Path::new(&settings.output_folder).is_absolute() {
        PathBuf::from(&settings.output_folder)
    } else {
        root.join(&settings.output_folder)
    };
    runmat_filesystem::create_dir_all_async(&output)
        .await
        .map_err(|err| failure(format!("cannot create {} ({err})", output.display())))?;
    for (source, target) in pcode_targets(root, settings).await {
        let text = runmat_filesystem::read_to_string_async(&source)
            .await
            .map_err(|err| failure(format!("cannot read {} ({err})", source.display())))?;
        if let Some(parent) = target.parent() {
            runmat_filesystem::create_dir_all_async(parent)
                .await
                .map_err(|err| failure(format!("cannot create {} ({err})", parent.display())))?;
        }
        let encoded = encode_pcode_source(&text, &source.to_string_lossy(), algorithm);
        runmat_filesystem::write_async(&target, encoded.as_bytes())
            .await
            .map_err(|err| failure(format!("cannot write {} ({err})", target.display())))?;
    }
    Ok(())
}

/// The P-code files of a newly constructed task, relative to the current
/// folder.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn planned_pcode_files(
    settings: &PcodeTaskSettings,
) -> crate::BuiltinResult<Vec<String>> {
    // Resolve against the absolute current folder (the filesystem layer
    // does not list relative folders), then report relative paths.
    let root = runmat_filesystem::current_dir().unwrap_or_default();
    Ok(pcode_targets(&root, settings)
        .await
        .into_iter()
        .map(|(_, target)| {
            target
                .strip_prefix(&root)
                .unwrap_or(&target)
                .to_string_lossy()
                .replace('\\', "/")
        })
        .collect())
}
