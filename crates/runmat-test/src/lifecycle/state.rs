use std::collections::BTreeMap;

use crate::event::RedactionPolicy;
use crate::protocol::ProtocolLimits;
use crate::result::{Diagnostic, ResultState, TerminalDisposition};

use super::{FixtureScopeKey, QualificationKind};
use crate::executor::ExecutionFault;

#[derive(Clone, Debug)]
pub(crate) struct LifecycleState {
    pub result: ResultState,
    pub abort_test: bool,
    pub abort_run: bool,
    pub failure_diagnostics: FailureDiagnostics,
}

impl Default for LifecycleState {
    fn default() -> Self {
        Self {
            result: ResultState::PASSED,
            abort_test: false,
            abort_run: false,
            failure_diagnostics: FailureDiagnostics::default(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct FailureDiagnostics {
    registrations: Vec<FailureDiagnosticRegistration>,
    count: usize,
    bytes: usize,
    emitted_count: usize,
    emitted_bytes: usize,
    uncaught_callbacks: BTreeMap<u64, String>,
    uncaught_artifact_receipts: BTreeMap<u64, String>,
}

#[derive(Clone, Debug)]
struct FailureDiagnosticRegistration {
    scope: FixtureScopeKey,
    diagnostic: FailureDiagnostic,
    include_assumptions: bool,
}

#[derive(Clone, Debug)]
enum FailureDiagnostic {
    Text(Vec<String>),
    Callback(u64),
}

impl FailureDiagnostics {
    pub fn register(
        &mut self,
        scope: FixtureScopeKey,
        messages: Vec<String>,
        include_assumptions: bool,
        policy: &RedactionPolicy,
    ) -> Result<(), &'static str> {
        let total_count = self.count.saturating_add(messages.len());
        let total_bytes = messages.iter().fold(self.bytes, |total, message| {
            total.saturating_add(message.len())
        });
        if total_count > ProtocolLimits::default().max_diagnostics_per_attempt as usize
            || total_bytes > policy.max_text_bytes
        {
            return Err("onFailure exceeded the selected test's diagnostic budget");
        }
        if !messages.is_empty() {
            self.registrations.push(FailureDiagnosticRegistration {
                scope,
                diagnostic: FailureDiagnostic::Text(messages),
                include_assumptions,
            });
            self.count = total_count;
            self.bytes = total_bytes;
        }
        Ok(())
    }

    pub fn register_callback(
        &mut self,
        scope: FixtureScopeKey,
        id: u64,
        include_assumptions: bool,
    ) -> Result<(), &'static str> {
        if self.count >= ProtocolLimits::default().max_diagnostics_per_attempt as usize {
            return Err("onFailure exceeded the selected test's diagnostic budget");
        }
        if self.registrations.iter().any(|registered| {
            matches!(&registered.diagnostic, FailureDiagnostic::Callback(previous) if *previous == id)
        }) {
            return Err("onFailure callback registration was replayed");
        }
        self.registrations.push(FailureDiagnosticRegistration {
            scope,
            diagnostic: FailureDiagnostic::Callback(id),
            include_assumptions,
        });
        self.count += 1;
        Ok(())
    }

    pub fn set_uncaught_callbacks(
        &mut self,
        results: Vec<(u64, String)>,
        artifact_receipts: Vec<(u64, String)>,
    ) {
        self.uncaught_callbacks = results.into_iter().collect();
        self.uncaught_artifact_receipts = artifact_receipts.into_iter().collect();
    }

    pub fn take_uncaught_callbacks(&mut self) -> (BTreeMap<u64, String>, BTreeMap<u64, String>) {
        (
            std::mem::take(&mut self.uncaught_callbacks),
            std::mem::take(&mut self.uncaught_artifact_receipts),
        )
    }

    pub fn append(
        &mut self,
        scope: &FixtureScopeKey,
        assumption: bool,
        diagnostic: &mut Diagnostic,
        policy: &RedactionPolicy,
        callbacks: BTreeMap<u64, String>,
        receipts: BTreeMap<u64, String>,
    ) {
        for registration in &self.registrations {
            if (assumption && !registration.include_assumptions)
                || !scope.admits_failure_diagnostic_from(&registration.scope)
            {
                continue;
            }
            let (messages, receipt) = match &registration.diagnostic {
                FailureDiagnostic::Text(messages) => (messages.as_slice(), None),
                FailureDiagnostic::Callback(id) => (
                    callbacks.get(id).map_or(&[][..], std::slice::from_ref),
                    receipts.get(id).map(String::as_str),
                ),
            };
            for message in messages {
                let available = policy.max_text_bytes.saturating_sub(self.emitted_bytes);
                if available == 0
                    || self.emitted_count
                        >= ProtocolLimits::default().max_diagnostics_per_attempt as usize
                {
                    return;
                }
                let message = policy.redact_with_limit(message, available);
                self.emitted_bytes += message.text.len();
                self.emitted_count += 1;
                diagnostic.append_failure_diagnostic(message.text, receipt);
            }
        }
    }
}

impl LifecycleState {
    pub(super) fn merge_class_state(&mut self, other: &Self) {
        self.result.failed |= other.result.failed;
        self.result.incomplete |= other.result.incomplete;
        self.abort_run |= other.abort_run;
        self.strengthen(other.result.disposition);
    }

    pub(super) fn method_after_class_setup(&self) -> Self {
        let mut method = self.clone();
        // Registrations are class-owned; emitted results and receipt budgets
        // belong to the individual method. Never replay class setup output.
        method.failure_diagnostics.emitted_count = 0;
        method.failure_diagnostics.emitted_bytes = 0;
        method.failure_diagnostics.uncaught_callbacks.clear();
        method
            .failure_diagnostics
            .uncaught_artifact_receipts
            .clear();
        method
    }

    pub fn apply_qualification(&mut self, kind: QualificationKind) {
        use QualificationKind::*;
        match kind {
            VerificationFailed => {
                self.result.failed = true;
                self.strengthen(TerminalDisposition::Failed);
            }
            AssumptionFailed => {
                self.result.incomplete = true;
                self.strengthen(TerminalDisposition::Filtered);
                self.abort_test = true;
            }
            AssertionFailed => {
                self.result.failed = true;
                self.result.incomplete = true;
                self.strengthen(TerminalDisposition::Failed);
                self.abort_test = true;
            }
            FatalAssertionFailed => {
                self.result.failed = true;
                self.result.incomplete = true;
                self.strengthen(TerminalDisposition::Failed);
                self.abort_test = true;
                self.abort_run = true;
            }
        }
    }

    pub fn apply_fault(&mut self, fault: &ExecutionFault) {
        self.result.incomplete = true;
        self.abort_test = true;
        let (failed, disposition) = match fault {
            ExecutionFault::Uncaught(_) => (true, TerminalDisposition::Failed),
            ExecutionFault::TimedOut(_) => (true, TerminalDisposition::TimedOut),
            ExecutionFault::Cancelled(_) => {
                // Finish teardown but do not start the next method after dbquit.
                self.abort_run = true;
                (false, TerminalDisposition::Cancelled)
            }
            ExecutionFault::WorkerCrashed(_) => (true, TerminalDisposition::Crashed),
        };
        self.result.failed |= failed;
        self.strengthen(disposition);
    }

    fn strengthen(&mut self, disposition: TerminalDisposition) {
        if disposition_rank(disposition) > disposition_rank(self.result.disposition) {
            self.result.disposition = disposition;
        }
    }
}

fn disposition_rank(disposition: TerminalDisposition) -> u8 {
    match disposition {
        TerminalDisposition::Passed => 0,
        TerminalDisposition::Filtered => 1,
        TerminalDisposition::Failed => 2,
        TerminalDisposition::Cancelled => 3,
        TerminalDisposition::TimedOut => 4,
        TerminalDisposition::Crashed => 5,
    }
}
