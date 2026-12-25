//! Domain-neutral native child-process and local IPC infrastructure.

pub mod capability;
pub mod child;
pub mod clock;
pub mod durable_file;
pub mod command;
#[cfg(all(target_os = "linux", feature = "desktop-portal"))]
pub mod desktop_portal;
pub mod environment;
pub mod error;
pub mod ipc;
#[cfg(target_os = "linux")]
pub mod openblas_idle;
#[cfg(target_os = "macos")]
pub mod launch_services;
#[cfg(all(
    target_os = "linux",
    any(feature = "desktop-portal", feature = "private-session-bus-fixture")
))]
mod local_bus_identity;
#[cfg(all(target_os = "linux", feature = "private-session-bus-fixture"))]
#[doc(hidden)]
pub mod local_session_bus;
#[cfg(target_os = "linux")]
pub mod local_document;
pub mod private_bytes;
pub mod shared_memory;
#[cfg(windows)]
pub mod shell_dispatch;

/// The platform's result for a single external URL handoff.
#[cfg(any(
    target_os = "macos",
    windows,
    all(target_os = "linux", feature = "desktop-portal")
))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LaunchOutcome {
    /// The selected native API accepted the submission.
    Submitted,
    /// The OS reported that the URL's handler was missing.
    NoHandler,
    /// The handoff was otherwise refused or unsuccessful.
    Rejected,
}

pub use capability::HostCapability;
pub use child::{
    end_process_at_once, is_process_alive, machine_processor_count, process_group,
    release_startup_stderr, terminate_process_tree, BootstrapBoundChild, CapturedProcessOutput,
    ChildOutput, ChildProcess, ChildStdio, ContainedChildRetirement, MemberRetirementBoundChild,
    ProcessExit, ProcessOutputCaptureWriter, ProcessOutputCompletion, ProcessOutputSnapshot,
    ProcessRetirementLease, ProcessSpawnEvidence, ResourceLimits, RetirementBoundChild,
};
pub use command::{
    ChildLifetime, CompleteProcessOutput, HostCommand, ProcessGroupPlacement, StdioPolicy,
};
pub use error::{ProcessHostError, ProcessHostResult};
pub use ipc::hidden::{HiddenMode, HiddenModeRegistry};
