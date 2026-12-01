//! Shared file admission for the source-analyzer commands.
use super::{AnalyzedSource, AnalyzerConfiguration, AnalyzerPathMode, RuntimeContext};
use crate::builtins::common::path_search::{
    find_file_with_extensions, path_is_directory, path_is_file, search_directories,
    should_treat_as_path,
};
use crate::{build_runtime_error, BuiltinResult, GpuGatherRetry, RuntimeError};
use runmat_filesystem::{self as vfs, CapturedReadScope};
use std::path::{Path, PathBuf};

fn failure(builtin: &str, id: &'static str, detail: impl std::fmt::Display) -> RuntimeError {
    build_runtime_error(format!("{builtin}: {detail}"))
        .with_builtin(builtin)
        .with_identifier(id)
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build()
}

pub(super) fn path_failure(builtin: &str, error: std::io::Error) -> RuntimeError {
    let mut failure = failure(builtin, "RunMat:CodeAnalyzer:PathResolutionFailed", &error);
    failure.source = Some(Box::new(error));
    failure
}

/// Plain `.m` files, Live Scripts (`.mlx`) and apps (`.mlapp`) are checked.
pub(super) fn has_m_extension(path: &Path) -> bool {
    path.extension().is_some_and(|extension| {
        ["m", "mlx", "mlapp"]
            .iter()
            .any(|known| extension.eq_ignore_ascii_case(known))
    })
}

fn is_bare_m_filename(name: &str) -> bool {
    has_m_extension(Path::new(name))
        && !name.starts_with(['~', '+', '@'])
        && !name.contains(['/', '\\', ':'])
        && Path::new(name).components().count() == 1
}

pub(super) async fn resolve_file(
    builtin: &str,
    requested: &str,
    roots: &[PathBuf],
    mode: AnalyzerPathMode,
) -> BuiltinResult<PathBuf> {
    let missing = || {
        failure(
            builtin,
            "RunMat:CodeAnalyzer:FileNotFound",
            format_args!("could not find MATLAB source file '{requested}'"),
        )
    };
    let search_error = |error: crate::builtins::common::path_search::PathSearchError| {
        error.into_identified_runtime_error(builtin, "RunMat:CodeAnalyzer:PathResolutionFailed")
    };
    if requested.is_empty() {
        return Err(failure(
            builtin,
            "RunMat:CodeAnalyzer:InvalidFilename",
            "a source filename must not be empty",
        ));
    }
    let selected = if mode == AnalyzerPathMode::Absolute {
        let path = Path::new(requested);
        if !vfs::current_provider().path_namespace().is_absolute(path) {
            return Err(failure(
                builtin,
                "RunMat:CodeAnalyzer:ExpectedAbsolutePath",
                format_args!("'{requested}' is not an absolute path"),
            ));
        }
        if !has_m_extension(path) {
            return Err(unsupported_format(builtin, requested));
        }
        if !path_is_file(path).await.map_err(search_error)? {
            return Err(missing());
        }
        path.to_path_buf()
    } else if is_bare_m_filename(requested) {
        // Preserve the complete filename, including case and dots. The normal
        // function resolver interprets dots in an extensionless symbol as package separators.
        let mut selected = None;
        for root in roots {
            let candidate = root.join(requested);
            if path_is_file(&candidate).await.map_err(search_error)? {
                selected = Some(candidate);
                break;
            }
        }
        selected.ok_or_else(missing)?
    } else {
        if should_treat_as_path(requested)
            && Path::new(requested).extension().is_some()
            && !has_m_extension(Path::new(requested))
        {
            return Err(unsupported_format(builtin, requested));
        }
        find_file_with_extensions(requested, &[".m", ".mlx", ".mlapp"], builtin)
            .await
            .map_err(search_error)?
            .ok_or_else(missing)?
    };
    vfs::canonicalize_async(&selected)
        .await
        .map_err(|error| path_failure(builtin, error))
}

fn unsupported_format(builtin: &str, requested: &str) -> RuntimeError {
    failure(
        builtin,
        "RunMat:CodeAnalyzer:UnsupportedSourceFormat",
        format_args!("'{requested}' is not an .m, .mlx or .mlapp source file"),
    )
}

async fn available_source_roots(builtin: &str) -> BuiltinResult<Vec<PathBuf>> {
    let search_error = |error: crate::builtins::common::path_search::PathSearchError| {
        error.into_identified_runtime_error(builtin, "RunMat:CodeAnalyzer:PathResolutionFailed")
    };
    let roots = search_directories(builtin).map_err(search_error)?;
    let mut available = Vec::with_capacity(roots.len());
    for root in roots {
        // The session path can retain a removed directory or an installation
        // root outside the selected filesystem. Treat absence like callable
        // lookup does, without suppressing permission or transport errors.
        if path_is_directory(&root).await.map_err(search_error)? {
            available.push(root);
        }
    }
    Ok(available)
}

enum Input<'a> {
    Files(&'a [String], AnalyzerPathMode),
    Targets(&'a [String], bool),
}

impl RuntimeContext {
    /// Resolve `.m` source names and analyze them without executing the files.
    /// The selected provider and search path apply to both lookup and analysis.
    pub async fn analyze_m_files(
        &self,
        builtin: &'static str,
        filenames: &[String],
        mode: AnalyzerPathMode,
    ) -> BuiltinResult<Vec<AnalyzedSource>> {
        self.analyze_m_files_with_configuration(
            builtin,
            filenames,
            mode,
            AnalyzerConfiguration::Factory,
        )
        .await
    }

    pub(crate) async fn analyze_m_files_with_configuration(
        &self,
        builtin: &'static str,
        filenames: &[String],
        mode: AnalyzerPathMode,
        configuration: AnalyzerConfiguration,
    ) -> BuiltinResult<Vec<AnalyzedSource>> {
        self.analyze_source_input(builtin, Input::Files(filenames, mode), configuration)
            .await
    }

    /// Analyze `.m` files and folders in the selected filesystem. An empty
    /// path list selects the current folder. Directory discovery never executes
    /// a source file or follows directory links outside the selected traversal.
    pub async fn analyze_m_targets(
        &self,
        builtin: &'static str,
        paths: &[String],
        include_subfolders: bool,
    ) -> BuiltinResult<Vec<AnalyzedSource>> {
        self.analyze_m_targets_with_configuration(
            builtin,
            paths,
            include_subfolders,
            AnalyzerConfiguration::Active,
        )
        .await
    }

    pub async fn analyze_m_targets_with_configuration(
        &self,
        builtin: &'static str,
        paths: &[String],
        include_subfolders: bool,
        configuration: AnalyzerConfiguration,
    ) -> BuiltinResult<Vec<AnalyzedSource>> {
        self.analyze_source_input(
            builtin,
            Input::Targets(paths, include_subfolders),
            configuration,
        )
        .await
    }

    async fn analyze_source_input(
        &self,
        builtin: &'static str,
        input: Input<'_>,
        configuration: AnalyzerConfiguration,
    ) -> BuiltinResult<Vec<AnalyzedSource>> {
        crate::context::host_allocation::require_unbounded_workspace(
            Some(self),
            builtin,
            "source analysis has no finite workspace bound",
        )?;
        let service = self.service_ports().source_analyzer().ok_or_else(|| {
            failure(
                builtin,
                "RunMat:CodeAnalyzer:Unavailable",
                "this Runtime session has no source analyzer",
            )
        })?;
        let token = self.cancellation();
        let cancelled = || failure(builtin, "RunMat:Cancelled", "source analysis was cancelled");
        if token.is_cancelled() {
            return Err(cancelled());
        }
        let operation = self.scope(async {
            let (scope, _) = CapturedReadScope::capture(&[Path::new(".")], None)
                .map_err(|error| path_failure(builtin, error))?;
            let provider_identity = scope.original_provider_identity();
            scope
                .run(async {
                    let roots = available_source_roots(builtin).await?;
                    let selected = match input {
                        Input::Files(filenames, mode) => {
                            let mut paths = Vec::with_capacity(filenames.len());
                            for filename in filenames {
                                paths.push(resolve_file(builtin, filename, &roots, mode).await?);
                            }
                            paths
                        }
                        Input::Targets(paths, descend) => {
                            super::targets::discover(self, builtin, paths, &roots, descend).await?
                        }
                    };
                    service
                        .analyze(
                            self.clone(),
                            selected,
                            roots,
                            configuration,
                            provider_identity,
                        )
                        .await
                })
                .await
                .map_err(|error| path_failure(builtin, error))?
        });
        match futures::future::select(std::pin::pin!(operation), std::pin::pin!(token.cancelled()))
            .await
        {
            futures::future::Either::Left((result, _)) if !token.is_cancelled() => result,
            _ => Err(cancelled()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_m_files_are_distinct_from_symbols_and_explicit_paths() {
        for name in ["source.m", "a.b.m", "a b.M"] {
            assert!(is_bare_m_filename(name), "{name}");
        }
        for name in [
            "source",
            "pkg.source",
            "./source.m",
            "sub/source.m",
            "C:\\source.m",
            "C:source.m",
            "~/source.m",
            "+pkg/source.m",
        ] {
            assert!(!is_bare_m_filename(name), "{name}");
        }
    }
}
