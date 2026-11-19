//! Process-wide CPython identity and private wheel lifetime authority.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use runmat_process_host::private_bytes::PrivateByteLease;

use super::api::CpythonApi;
use crate::{PythonError, PythonInstallation};

#[derive(Clone)]
pub(super) struct ProcessPythonEnvironment {
    pub(super) library: PathBuf,
    pub(super) launcher: PathBuf,
    pub(super) prefix: PathBuf,
    pub(super) base_prefix: PathBuf,
}

impl ProcessPythonEnvironment {
    pub(super) fn capture(installation: &PythonInstallation) -> Result<Self, PythonError> {
        if !installation.executable.is_absolute() || !installation.executable.is_file() {
            return Err(PythonError::host(
                "PythonConfigurationError",
                "the selected Python launcher must be an absolute file path",
            ));
        }
        Ok(Self {
            library: resolve_environment_path(&installation.library)?,
            launcher: installation.executable.clone(),
            prefix: resolve_environment_path(&installation.prefix)?,
            base_prefix: resolve_environment_path(&installation.home)?,
        })
    }

    pub(super) fn same_installation(&self, other: &Self) -> bool {
        self.library == other.library
            && self.prefix == other.prefix
            && self.base_prefix == other.base_prefix
    }

    pub(super) fn is_venv(&self) -> bool {
        self.prefix != self.base_prefix
    }
}

pub(super) fn resolve_environment_path(path: &Path) -> Result<PathBuf, PythonError> {
    std::fs::canonicalize(path).map_err(|error| {
        PythonError::host(
            "PythonConfigurationError",
            format!(
                "could not resolve Python environment path {}: {error}",
                path.display()
            ),
        )
    })
}

pub(super) struct ProcessInterpreterOwner {
    pub(super) environment: Option<ProcessPythonEnvironment>,
    exposed_wheels: Vec<PrivateByteLease>,
}

pub(super) static PROCESS_INTERPRETER: Mutex<ProcessInterpreterOwner> =
    Mutex::new(ProcessInterpreterOwner {
        environment: None,
        exposed_wheels: Vec::new(),
    });

impl CpythonApi {
    /// This lease comes only from InstalledPythonArtifacts, whose private
    /// wheel root is independently Owned; selected parent-owned roots are not
    /// eligible for this process ownership transition.
    pub(crate) fn retain_exposed_wheel(&self, lease: &PrivateByteLease) -> Result<(), PythonError> {
        let mut process_owner = PROCESS_INTERPRETER.lock().map_err(|_| {
            PythonError::host(
                "PythonImportOwnerError",
                "the process CPython identity lock was poisoned",
            )
        })?;
        if process_owner
            .exposed_wheels
            .iter()
            .any(|existing| existing.path() == lease.path())
        {
            return Ok(());
        }
        // CPython's main interpreter, native extensions, and user threads can
        // retain objects after a lane retires. Statics do not run Rust Drop at
        // process exit, so the exact root is marked for ProcessHost recovery.
        lease
            .persist_unverified(Some(std::process::id()), "in-process CPython wheel owner")
            .map_err(|error| PythonError::host("PythonImportOwnerError", error))?;
        process_owner.exposed_wheels.push(lease.clone());
        Ok(())
    }
}
