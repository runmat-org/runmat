mod auth;
mod bootstrap;
mod cancellation;
mod client;
mod config;
mod console_access;
mod raw_output_access;
mod raw_output_model;
mod console_journal;
mod control;
mod driver;
mod driver_files;
#[cfg(target_os = "linux")]
mod driver_shared_roots;
mod execution;
pub(crate) mod filesystem;
pub(crate) use filesystem::unix_millis;
mod model;
mod ownership;
mod program_store;
mod preparation;
mod retained;
pub(crate) mod protocol;
mod scheduler;
mod server;
mod service;
mod shared_root_profile;
mod store;
pub(crate) mod task_hook_attachments;
#[cfg(all(test, unix))]
mod tests;
#[cfg(test)]
mod test_support;

#[cfg(target_os = "linux")]
#[doc(hidden)]
pub use crate::shared_root_transfer::AuthorizedSharedRootTransfer;
pub use client::{JobSubmissionDisposition, LocalSupervisorClient};
pub use config::LocalSupervisorConfig;
#[cfg(target_os = "linux")]
#[doc(hidden)]
pub use driver::execute_and_complete_graph_batch_with_shared_roots;
pub use driver::{
    complete_batch_driver, complete_batch_driver_with_response, execute_and_complete_graph_batch,
    execute_and_complete_program_batch, execute_graph_batch, prepare_batch_driver,
};
pub use model::{
    BatchDriverInvocation, BatchSubmission, DurableExecutionContext, DurableProgramAttempt,
    GraphBatchSubmission, JobAttachment, LocalJobRecord, LocalJobState, LocalJobWorkloadKind,
    ProgramBatchExecution, ProgramBatchSubmission, MIN_RETENTION_MILLIS,
};
pub use raw_output_model::{
    RawProcessOutputAttempt, RawProcessOutputCursor, RawProcessOutputLookup, RawProcessOutputPage,
};
pub use server::run_local_supervisor;
pub use service::LocalSupervisor;
#[doc(hidden)]
pub use shared_root_profile::RetainedGraphSharedRoots;
#[cfg(target_os = "linux")]
#[doc(hidden)]
pub use shared_root_profile::SelectedSharedRootProfile;
pub use store::SupervisorPaths;
pub use task_hook_attachments::{ExplicitGraphTaskHooks, ExplicitTaskHookFile};

pub use ownership::DurableAttemptLease;
pub(crate) use ownership::DurableScriptWorkerGrant;
#[cfg(target_os = "linux")]
#[doc(hidden)]
pub use ownership::DurableSelectedSharedRoots;
