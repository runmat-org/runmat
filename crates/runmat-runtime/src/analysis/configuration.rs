//! Host artifact placement and additional publication storage admission.
use std::path::PathBuf;
use std::sync::{OnceLock, RwLock};

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FeaRuntimeConfig {
    pub artifact_root: Option<PathBuf>,
    pub study_artifact_root: Option<PathBuf>,
    /// Memory the host admitted for the run, in bytes. It bounds whole-study publication staging
    /// and every local workspace transaction of the run. `None` means the host admitted no
    /// figure: a wasm32 host then uses the memory its instance can still grow (see
    /// [`publication_staging_budget`]); a native host must supply one.
    pub publication_staging_bytes: Option<u64>,
}

fn fea_runtime_config() -> &'static RwLock<FeaRuntimeConfig> {
    static CONFIG: OnceLock<RwLock<FeaRuntimeConfig>> = OnceLock::new();
    CONFIG.get_or_init(|| RwLock::new(FeaRuntimeConfig::default()))
}

pub(super) fn current_fea_runtime_config() -> FeaRuntimeConfig {
    fea_runtime_config()
        .read()
        .map(|guard| guard.clone())
        .unwrap_or_default()
}

/// Resource authority cannot silently revert to a default ceiling after lock poisoning.
///
/// This is the one place a run's admitted memory is derived when its host admitted none. A
/// browser (wasm32) host has no admission figure today, so its run is admitted the memory the
/// instance can still grow. A native host has an admission authority (the machine capacity the
/// CLI and Desktop read), so a native run without a figure is refused.
pub(super) fn publication_staging_budget() -> Result<u64, String> {
    let admitted = fea_runtime_config()
        .read()
        .map(|guard| guard.publication_staging_bytes)
        .map_err(|_| "FEA publication resource config lock poisoned".to_string())?;
    match admitted {
        Some(bytes) => Ok(bytes),
        None => platform_admitted_bytes(),
    }
}

#[cfg(target_arch = "wasm32")]
fn platform_admitted_bytes() -> Result<u64, String> {
    Ok(runmat_filesystem::workspace::platform_ceiling_bytes())
}

#[cfg(not(target_arch = "wasm32"))]
fn platform_admitted_bytes() -> Result<u64, String> {
    Err(
        "this host has not admitted memory for the run; configure the run's \
         publication_staging_bytes from the host's admitted resources"
            .to_string(),
    )
}

/// The workspace budget of the current run: built from the memory the host admitted for it
/// (the same authority as publication staging), within this platform's ceiling. Every local
/// workspace transaction of the run (capture, publication, recovery) is bounded by it.
pub fn workspace_budget() -> Result<runmat_filesystem::workspace::WorkspaceBudget, String> {
    runmat_filesystem::workspace::WorkspaceBudget::admitted(publication_staging_budget()?, 0)
        .map_err(|error| error.to_string())
}

pub fn default_fea_artifact_root() -> PathBuf {
    PathBuf::from(".artifacts")
}

pub fn configure_fea_runtime(config: FeaRuntimeConfig) -> Result<(), String> {
    replace_fea_runtime(config).map(|_| ())
}

/// Embedded hosts serialize runtime commands and restore the returned exact
/// configuration when their execution scope exits.
pub fn replace_fea_runtime(config: FeaRuntimeConfig) -> Result<FeaRuntimeConfig, String> {
    if config.publication_staging_bytes == Some(0) {
        return Err("publication staging budget must be positive".into());
    }
    let mut guard = fea_runtime_config()
        .write()
        .map_err(|_| "FEA runtime config lock poisoned".to_string())?;
    Ok(std::mem::replace(&mut *guard, config))
}
