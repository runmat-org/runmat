//! Local, attempt-bound ownership for executable failure diagnostics.
//! Live callables never enter the portable test event protocol.

use std::cell::RefCell;
use std::rc::Rc;

use runmat_test::context::TestExecutionContext;
use runmat_test::lifecycle::FixtureScopeKey;

use crate::context::RuntimeContext;
use crate::execution::RootedValue;

#[doc(hidden)]
#[derive(Clone, Debug)]
pub enum FailureDiagnosticAction {
    Callable(RootedValue),
    Figure(super::figure_diagnostic::FigureDiagnostic),
}

#[derive(Clone, Debug)]
pub struct FailureCallbackRegistry(Rc<RefCell<Registry>>);

#[derive(Debug)]
struct Registry {
    attempt: TestExecutionContext,
    registrations: Vec<Registration>,
    evaluating: bool,
}

#[derive(Clone, Debug)]
struct Registration {
    scope: FixtureScopeKey,
    action: FailureDiagnosticAction,
    include_assumptions: bool,
}

pub struct SelectedFailureCallbacks {
    owner: FailureCallbackRegistry,
    pub calls: Vec<(u64, FailureDiagnosticAction)>,
}

impl Drop for SelectedFailureCallbacks {
    fn drop(&mut self) {
        self.owner.0.borrow_mut().evaluating = false;
    }
}

impl FailureCallbackRegistry {
    pub fn new(attempt: TestExecutionContext) -> Self {
        Self(Rc::new(RefCell::new(Registry {
            attempt,
            registrations: Vec::new(),
            evaluating: false,
        })))
    }

    pub fn belongs_to(&self, attempt: &TestExecutionContext) -> bool {
        self.0.borrow().attempt == *attempt
    }

    pub fn registration_count(&self) -> usize {
        self.0.borrow().registrations.len()
    }

    /// A method gets its own attempt authority and budgets. Its already
    /// registered class callbacks keep their original ordinal and roots.
    #[doc(hidden)]
    pub fn fork_class_callbacks(
        &self,
        scope: &FixtureScopeKey,
        attempt: TestExecutionContext,
    ) -> Option<Self> {
        use runmat_test::descriptor::FixtureScope;
        let class = self.0.borrow();
        if scope.scope != FixtureScope::Class
            || class.attempt.run_id != attempt.run_id
            || class.evaluating
            || class
                .registrations
                .iter()
                .any(|entry| entry.scope != *scope)
        {
            return None;
        }
        Some(Self(Rc::new(RefCell::new(Registry {
            attempt,
            registrations: class.registrations.clone(),
            evaluating: false,
        }))))
    }

    pub(super) fn is_evaluating(&self) -> bool {
        self.0.borrow().evaluating
    }

    pub(super) fn register(
        &self,
        attempt: &TestExecutionContext,
        scope: FixtureScopeKey,
        actions: impl ExactSizeIterator<Item = FailureDiagnosticAction>,
        include_assumptions: bool,
        maximum: usize,
    ) -> Result<std::ops::Range<u64>, &'static str> {
        let mut registry = self.0.borrow_mut();
        if registry.attempt != *attempt || registry.evaluating {
            return Err("a failure diagnostic cannot register another failure diagnostic");
        }
        let from = registry.registrations.len();
        if actions.len() > maximum.saturating_sub(from) {
            return Err("onFailure exceeded the selected test's diagnostic budget");
        }
        registry
            .registrations
            .extend(actions.map(|action| Registration {
                scope: scope.clone(),
                action,
                include_assumptions,
            }));
        Ok(from as u64..registry.registrations.len() as u64)
    }

    pub fn select(
        &self,
        attempt: &TestExecutionContext,
        scope: &FixtureScopeKey,
        assumption: bool,
    ) -> Option<SelectedFailureCallbacks> {
        let mut registry = self.0.borrow_mut();
        if registry.attempt != *attempt || registry.evaluating {
            return None;
        }
        let calls = registry
            .registrations
            .iter()
            .enumerate()
            .filter(|(_, registration)| {
                scope.admits_failure_diagnostic_from(&registration.scope)
                    && (!assumption || registration.include_assumptions)
            })
            .map(|(id, registration)| (id as u64, registration.action.clone()))
            .collect::<Vec<_>>();
        if calls.is_empty() {
            return None;
        }
        registry.evaluating = true;
        Some(SelectedFailureCallbacks {
            owner: self.clone(),
            calls,
        })
    }
}

/// Use the normal Feval selection in an already-active test instruction.
pub(super) async fn evaluate_active(
    runtime: &RuntimeContext,
    callback: RootedValue,
    maximum_bytes: usize,
) -> Option<String> {
    if runtime.is_cancelled() || maximum_bytes == 0 {
        return None;
    }
    let scope = runtime.enter();
    // The capture is invocation-specific and retires on every return.
    // Drop the poll-scope installation before awaiting the same owner.
    let capture = crate::console::begin_capture().ok()?;
    drop(scope);
    let arguments = crate::call::BuiltinArguments::from_borrowed(&[], Some(runtime)).ok()?;
    let outcome =
        crate::call::feval::invoke_rooted_target(Some(runtime), callback, arguments, 0, None).await;
    if runtime.is_cancelled() {
        return None;
    }
    let did_fail = outcome.is_err();
    Some(finish_capture(capture, maximum_bytes, did_fail))
}

pub fn finish_capture(
    capture: crate::console::ConsoleCaptureGuard,
    maximum_bytes: usize,
    did_fail: bool,
) -> String {
    let entries = capture.finish_entries();
    let mut text = String::new();
    for entry in entries.iter() {
        if entry.stream != crate::console::ConsoleStream::ClearScreen {
            push_bounded(&mut text, entry.text.as_str(), maximum_bytes);
        }
    }
    if did_fail {
        if !text.is_empty() && !text.ends_with('\n') {
            push_bounded(&mut text, "\n", maximum_bytes);
        }
        push_bounded(
            &mut text,
            "Failure diagnostic callback did not complete.",
            maximum_bytes,
        );
    }
    text
}

fn push_bounded(output: &mut String, value: &str, maximum_bytes: usize) {
    let mut count = maximum_bytes.saturating_sub(output.len()).min(value.len());
    while !value.is_char_boundary(count) {
        count -= 1;
    }
    output.push_str(&value[..count]);
}
