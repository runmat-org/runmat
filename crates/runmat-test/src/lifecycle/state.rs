use crate::descriptor::FixtureScope;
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
    pub failure_text: FailureText,
}

impl Default for LifecycleState {
    fn default() -> Self {
        Self {
            result: ResultState::PASSED,
            abort_test: false,
            abort_run: false,
            failure_text: FailureText::default(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct FailureText {
    registrations: Vec<FailureTextRegistration>,
    count: usize,
    bytes: usize,
    emitted_count: usize,
    emitted_bytes: usize,
}

#[derive(Clone, Debug)]
struct FailureTextRegistration {
    scope: FixtureScopeKey,
    messages: Vec<String>,
    include_assumptions: bool,
}

impl FailureText {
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
            self.registrations.push(FailureTextRegistration {
                scope,
                messages,
                include_assumptions,
            });
            self.count = total_count;
            self.bytes = total_bytes;
        }
        Ok(())
    }

    pub fn append(
        &mut self,
        scope: &FixtureScopeKey,
        assumption: bool,
        diagnostic: &mut Diagnostic,
        policy: &RedactionPolicy,
    ) {
        for registration in &self.registrations {
            if (assumption && !registration.include_assumptions)
                || !permits_failure_scope(&registration.scope, scope)
            {
                continue;
            }
            for message in &registration.messages {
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
                diagnostic.append_failure_diagnostic(message.text);
            }
        }
    }
}

fn permits_failure_scope(registered: &FixtureScopeKey, failing: &FixtureScopeKey) -> bool {
    // Test setup, body and teardown share the same procedure owner even when
    // their fixture and case identifiers differ. Shared scopes do not grant
    // access to a same-level sibling fixture.
    registered == failing
        || (registered.scope == FixtureScope::Test && failing.scope == FixtureScope::Test)
        || registered.scope < failing.scope
}

impl LifecycleState {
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
            ExecutionFault::Cancelled(_) => (false, TerminalDisposition::Cancelled),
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
