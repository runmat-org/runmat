mod lifecycle;
#[cfg(unix)]
mod exit_observation;
mod limits;
mod process_tree;
mod retirement;
mod retirement_observation;
mod spawn;
#[cfg(windows)]
mod detached_windows;
mod startup;
mod output_capture;

pub use lifecycle::{ChildOutput, ChildProcess, ChildStdio, ProcessExit};
pub use limits::{
    current_process_memory_limit, end_process_at_once, machine_processor_count, ResourceLimits,
};
pub use output_capture::{
    CapturedProcessOutput, ProcessOutputCaptureWriter, ProcessOutputCompletion,
    ProcessOutputSnapshot,
};
pub use process_tree::{
    is_alive as is_process_alive, process_group, terminate_id as terminate_process_tree,
};
pub use retirement::{
    BootstrapBoundChild, ContainedChildRetirement, MemberRetirementBoundChild,
    ProcessRetirementLease, ProcessSpawnEvidence, RetirementBoundChild,
};
#[cfg(any(unix, windows))]
pub(crate) use spawn::spawn_observed_with_file_control;
pub use spawn::{spawn, spawn_observed};
pub use startup::release_startup_stderr;
