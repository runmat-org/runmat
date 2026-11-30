//! Actual retirement is independent from the original operation outcome.
use runmat_execution_runner::port::BackendReport;
use runmat_execution_runner::{AttemptReport, DriverAction, DriverCommand};

use super::BrowserExecutionService;

impl BrowserExecutionService {
    pub(super) fn apply_browser_report(
        &self,
        mut report: BackendReport,
        retirement_certified: bool,
    ) -> Vec<DriverAction> {
        if let Err(error) = self.advance_driver_now() {
            self.deadline_timer_failed(error);
        }
        let mut state = self.state.borrow_mut();
        let Some(attempt) = state.driver.snapshot_ref().attempts.get(&report.attempt_id) else {
            return Vec::new();
        };
        if !state.driver.accepts_backend_report(&report) {
            return state
                .driver
                .handle(DriverCommand::BackendReport(report))
                .unwrap_or_default();
        }
        let proof = BackendReport::for_request(&attempt.request, AttemptReport::Retired);
        if retirement_certified && attempt.cancellation_requested_at.is_some() {
            if let AttemptReport::Succeeded { result } = &report.report {
                report.unsuccessful_resources = result.resources().cloned().map(Box::new);
            }
            report.report = certified_cancellation_report(report.report);
        }
        let mut actions = state
            .driver
            .handle(DriverCommand::BackendReport(report))
            .unwrap_or_default();
        if retirement_certified
            && state
                .driver
                .snapshot_ref()
                .attempts
                .get(&proof.attempt_id)
                .is_some_and(|attempt| {
                    attempt
                        .unverified_retirement
                        .as_ref()
                        .is_some_and(|evidence| evidence.retired_at_driver_millis.is_none())
                })
        {
            actions.extend(
                state
                    .driver
                    .handle(DriverCommand::BackendReport(proof))
                    .unwrap_or_default(),
            );
        }
        actions
    }
}

/// The report for a cancelled attempt whose worker certified its retirement.
/// The certified terminal proves the worker is idle whatever the program's
/// outcome was, so success and failure both become `Retired`. A failure report
/// here would make the scheduler hold the attempt as unverified and mark its
/// worker lost, and later work queued for that pool would never start.
fn certified_cancellation_report(report: AttemptReport) -> AttemptReport {
    match report {
        AttemptReport::Succeeded { .. }
        | AttemptReport::RuntimeFailed { .. }
        | AttemptReport::Failed { .. } => AttemptReport::Retired,
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certified_cancelled_failures_retire_their_worker() {
        let failed = AttemptReport::Failed {
            kind: runmat_execution_runner::AttemptFailureKind::Execution,
            message: "Index out of bounds".into(),
        };
        assert!(matches!(
            certified_cancellation_report(failed),
            AttemptReport::Retired
        ));
        assert!(matches!(
            certified_cancellation_report(AttemptReport::Started),
            AttemptReport::Started
        ));
        let lost = AttemptReport::Lost {
            message: "worker crashed".into(),
        };
        assert!(matches!(
            certified_cancellation_report(lost),
            AttemptReport::Lost { .. }
        ));
    }

    /// Work queued behind lost workers fails with the newest loss cause
    /// instead of waiting for a worker that never returns.
    #[test]
    fn stranded_work_fails_with_the_newest_worker_loss() {
        let lost = |at: u64, diagnostic: &str| runmat_execution_runner::task::AttemptRetirementUnverified {
            observed_at_driver_millis: at,
            diagnostic: diagnostic.into(),
            failure: None,
            failure_kind: None,
            resources: None,
            execution: None,
            console: None,
            console_scopes: Vec::new(),
            delegated_console_root: None,
            retired_at_driver_millis: None,
        };
        let records = [lost(5, "first worker exit"), lost(9, "second worker exit")];
        match super::super::lost_pool_error(records.iter()) {
            runmat_runtime::execution::ExecutionServiceError::WorkerLost(message) => {
                assert!(message.ends_with("second worker exit"), "{message}");
            }
            other => panic!("unexpected stranded-work error {other:?}"),
        }
        assert!(matches!(
            super::super::lost_pool_error(std::iter::empty()),
            runmat_runtime::execution::ExecutionServiceError::WorkerLost(_)
        ));
    }
}
