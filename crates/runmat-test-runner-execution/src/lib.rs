//! Test-owned adapter from [`runmat_test_runner::worker::WorkerBackend`] to the
//! portable RunMat execution scheduler.
//!
//! The adapter deliberately knows only how to identify and resource one exact
//! test attempt. Discovery, fixtures, retries, coverage, events, artifacts, and
//! result semantics remain owned by `runmat-test` and `runmat-test-runner`.

mod backend;
mod capability;
mod class_group;
mod observed;
mod plugin_buffer;
mod request;
mod session;
mod workload;

pub use backend::ExecutionWorkerBackend;
pub use capability::ExecutionBackendConfig;
pub use class_group::{
    decode_class_group_execution, encode_class_group_execution, TestClassGroupWorkload,
    TEST_CLASS_GROUP_EXECUTION_MODE, TEST_CLASS_GROUP_TARGET_PROFILE,
};
pub use observed::{decode_observed_execution, encode_observed_execution, ObservedTestWorkload};
#[doc(hidden)]
pub use plugin_buffer::{
    FinalizedPluginBuffer, ParallelPluginBufferSelection, PendingPluginBuffer, PluginTestWorkload,
    SealedPluginBuffer, WorkerPluginBuffer,
};
pub use session::ExecutionWorkerSession;
pub use workload::{
    decode_execution, encode_execution, TestAttemptWorkload, TEST_ATTEMPT_EXECUTION_MODE,
    TEST_ATTEMPT_TARGET_PROFILE,
};
