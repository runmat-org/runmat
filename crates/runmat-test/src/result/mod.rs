mod artifact;
mod attempt;
mod class_group;
mod diagnostic;
mod evidence;
mod merge;
mod model;
mod parallel;
mod status;

pub use artifact::{Artifact, ArtifactLocation};
pub use attempt::AttemptResult;
pub use class_group::ClassGroupExecution;
pub use diagnostic::{
    Diagnostic, DiagnosticDetail, DiagnosticSeverity, ADDITIONAL_FAILURE_DIAGNOSTIC,
};
pub use evidence::{
    ObservedTestAssignment, ObservedTestDuration, PortableTestException, TestEvidenceOptions,
    TestExceptionSource,
};
pub use merge::{aggregate_run_state, merge_attempts};
pub use model::{RunResult, TestReportIdentity, TestResult};
pub use parallel::{ParallelTestAssignment, SettledParallelAssignment};
pub use status::{ResultState, TerminalDisposition};
