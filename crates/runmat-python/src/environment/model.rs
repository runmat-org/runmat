use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// In-process execution uses CPython's process-wide main interpreter. Managed
/// wheel imports are tracked for project replacement and their byte roots are
/// retained for process-lifetime recovery, but arbitrary imports, callbacks,
/// and native extension global state remain shared with trusted code. Use
/// OutOfProcess for independent environments and reclaimable host byte roots.
/// A selected venv uses its own launcher and startup paths; conflicting
/// ambient Python path overrides prevent in-process venv startup.
pub enum PythonExecutionMode {
    InProcess,
    OutOfProcess,
}

impl PythonExecutionMode {
    pub const fn as_compatibility_name(self) -> &'static str {
        match self {
            Self::InProcess => "InProcess",
            Self::OutOfProcess => "OutOfProcess",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PythonStatus {
    NotLoaded,
    Loaded,
    Terminated,
}

impl PythonStatus {
    pub const fn as_compatibility_name(self) -> &'static str {
        match self {
            Self::NotLoaded => "NotLoaded",
            Self::Loaded => "Loaded",
            Self::Terminated => "Terminated",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PythonVersion {
    pub major: u16,
    pub minor: u16,
    pub patch: u16,
}

impl std::fmt::Display for PythonVersion {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonDiscoveryRequest {
    pub executable: Option<PathBuf>,
    pub version: Option<(u16, u16)>,
    pub minimum_version: (u16, u16),
    pub maximum_version: Option<(u16, u16)>,
    pub exact_version: Option<PythonVersion>,
    pub required_abi_tag: Option<String>,
    pub required_platform_tag: Option<String>,
}

impl Default for PythonDiscoveryRequest {
    fn default() -> Self {
        Self {
            executable: None,
            version: None,
            minimum_version: (3, 9),
            maximum_version: None,
            exact_version: None,
            required_abi_tag: None,
            required_platform_tag: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PythonInstallation {
    pub implementation: String,
    pub version: PythonVersion,
    pub abi_tag: String,
    pub platform_tag: String,
    /// Absolute launcher spelling. A venv's terminal symlink must survive.
    pub executable: PathBuf,
    pub library: PathBuf,
    /// Canonical base installation prefix reported by CPython.
    pub home: PathBuf,
    /// Canonical selected environment prefix reported by CPython.
    pub prefix: PathBuf,
}
