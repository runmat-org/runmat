//! `matlab.buildtool.tasks.MexTask`: the MEX file a task builds and the task
//! action that builds it with `mex`.
//!
//! The task compiles all its source files into one MEX file,
//! `<OutputFolder>/<Filename>.<mexext>`. `Filename` defaults to the name of
//! the first source file. `Options` are passed to `mex` after the sources.

use super::expand_file_patterns;
use crate::RuntimeError;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub struct MexTaskSettings {
    /// Source files and wildcard patterns.
    pub source_files: Vec<String>,
    pub output_folder: String,
    /// The MEX file name without its platform extension.
    pub filename: String,
    /// `mex` options, such as `-R2018a` or `-DNAME=1`.
    pub options: Vec<String>,
    /// The MEX file the task builds, relative to the folder the task was
    /// constructed in.
    pub mex_file: String,
}

/// The platform extension of a MEX file (`mexext`). A platform without MEX
/// support still names the file, with the extension `mex`.
fn mex_extension() -> &'static str {
    runmat_mex::mex_suffix().unwrap_or("mex")
}

fn resolve(root: &Path, item: &str) -> PathBuf {
    if Path::new(item).is_absolute() || root.as_os_str().is_empty() {
        PathBuf::from(item)
    } else {
        root.join(item)
    }
}

/// The source files the settings name now, in the order given; a wildcard
/// pattern contributes every file it matches.
async fn source_paths(root: &Path, source_files: &[String]) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for item in source_files {
        if item.contains(['*', '?']) {
            paths.extend(expand_file_patterns(root, std::slice::from_ref(item)).await);
        } else {
            paths.push(resolve(root, item));
        }
    }
    paths
}

/// Fill `Filename` (when the constructor did not give one) from the first
/// source file, and `MexFile` from the output folder and file name.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn complete_mex_settings(
    settings: &mut MexTaskSettings,
    filename_given: bool,
) -> crate::BuiltinResult<()> {
    if !filename_given {
        let first = source_paths(Path::new(""), &settings.source_files)
            .await
            .into_iter()
            .next()
            .or_else(|| settings.source_files.first().map(PathBuf::from));
        settings.filename = first
            .as_deref()
            .and_then(Path::file_stem)
            .map(|stem| stem.to_string_lossy().into_owned())
            .ok_or_else(|| {
                crate::build_runtime_error("MexTask requires at least one source file")
                    .with_identifier("RunMat:buildplan:InvalidBuiltinTask")
                    .build()
            })?;
    }
    settings.mex_file = Path::new(&settings.output_folder)
        .join(format!("{}.{}", settings.filename, mex_extension()))
        .to_string_lossy()
        .replace('\\', "/");
    Ok(())
}

/// Build the MEX file: `mex <sources> <Options> -outdir <OutputFolder>
/// -output <Filename>`, resolved against the plan root folder.
pub async fn run_mex_task(root: &Path, settings: &MexTaskSettings) -> Result<(), RuntimeError> {
    let failure = |message: String| {
        crate::build_runtime_error(message)
            .with_identifier("RunMat:buildtool:MexTaskFailed")
            .build()
    };
    let output = resolve(root, &settings.output_folder);
    runmat_filesystem::create_dir_all_async(&output)
        .await
        .map_err(|err| failure(format!("cannot create {} ({err})", output.display())))?;
    let mut arguments: Vec<String> = source_paths(root, &settings.source_files)
        .await
        .into_iter()
        .map(|path| path.to_string_lossy().into_owned())
        .collect();
    if arguments.is_empty() {
        return Err(failure("the task has no source files".to_owned()));
    }
    arguments.extend(settings.options.iter().cloned());
    arguments.extend([
        "-outdir".to_owned(),
        output.to_string_lossy().into_owned(),
        "-output".to_owned(),
        settings.filename.clone(),
    ]);
    let invocation = runmat_mex::MexBuildInvocation::parse(&arguments, root)
        .map_err(|error| failure(format!("invalid mex arguments: {error}")))?;
    let built = invocation
        .compile()
        .map_err(|error| failure(format!("mex failed: {error}")))?;
    crate::console::record_console_line(
        crate::console::ConsoleStream::Stdout,
        format!("Built {}", built.module.display()),
    )?;
    Ok(())
}
