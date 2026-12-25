//! Invocation-local CPU work cooperation through the owning execution service.

use std::num::NonZeroU64;
use std::rc::Rc;

use futures::future::{select, Either};
use runmat_execution::cancellation::CancellationToken;

use crate::context::RuntimeServiceFuture;

use super::{ExecutionServiceError, RuntimeExecutionServices};

#[path = "cooperation/cancellable_await.rs"]
mod cancellable_await;
pub(crate) use cancellable_await::run as await_cancellable_with_token;
pub(in crate::execution) use cancellable_await::run as await_original_cancellation;
#[path = "cooperation/owned_blocking.rs"]
mod owned_blocking;
pub use owned_blocking::OwnedCpuPayload;

/// Poll an operation under its original invocation and owner. Check the
/// caller's lease before and after every poll, and drop the child in its
/// prepared scope if cancellation or lease replacement wins.
pub async fn await_fenced_operation<T>(
    runtime: &crate::context::RuntimeContext,
    original: CancellationToken,
    check: impl Fn() -> crate::BuiltinResult<()>,
    operation: impl std::future::Future<Output = crate::BuiltinResult<T>>,
) -> crate::BuiltinResult<T> {
    use std::{future::Future, task::Poll};

    check()?;
    let scope = runtime.prepare_poll_scope()?;
    let mut child = std::pin::pin!(scope.construct_result_unboxed(|_| operation));
    cancellable_await::run(
        &original,
        std::future::poll_fn(|cx| {
            let _scope = runtime.enter();
            if let Err(error) = check() {
                return Poll::Ready(Err(error));
            }
            let output = child.as_mut().poll(cx);
            match check() {
                Ok(()) => output,
                Err(error) => Poll::Ready(Err(error)),
            }
        }),
    )
    .await
    .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?
}

#[cfg(test)]
type CpuTurn = dyn Fn() -> RuntimeServiceFuture<Result<(), ExecutionServiceError>>;

enum CpuTurnOwner {
    Service(Rc<dyn RuntimeExecutionServices>),
    #[cfg(test)]
    Callback(Rc<CpuTurn>),
}

impl CpuTurnOwner {
    fn start(&self) -> RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
        match self {
            Self::Service(service) => service.cooperate_cpu(),
            #[cfg(test)]
            Self::Callback(turn) => turn(),
        }
    }
}

/// The execution adapter, not an individual builtin, chooses whether CPU work
/// must periodically give other tasks a turn.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CpuCooperationPolicy {
    NeverYield,
    WorkQuantum(NonZeroU64),
}

pub struct CpuCooperationBudget {
    turn: Option<CpuTurnOwner>,
    cancellation: CancellationToken,
    policy: CpuCooperationPolicy,
    pending_work: u64,
}

impl CpuCooperationBudget {
    /// Observe the original invocation generation, not a later replacement
    /// in a live RuntimeContext token slot. Cloning grants no cancel authority.
    pub fn cancellation_token(&self) -> CancellationToken {
        self.cancellation.clone()
    }

    /// Remaining work in this SAME budget before its next task turn.
    /// None denotes NeverYield. This read grants no execution/allocation
    /// authority and does not reset or charge the original pending work.
    pub(crate) fn remaining_until_turn(&self) -> Option<NonZeroU64> {
        match self.policy {
            CpuCooperationPolicy::NeverYield => None,
            CpuCooperationPolicy::WorkQuantum(quantum) => Some(
                NonZeroU64::new(quantum.get() - self.pending_work)
                    .expect("checkpoint retains less than one original quantum"),
            ),
        }
    }

    /// Await an invocation-owned operation, dropping it when cancellation
    /// wins. This is an execution boundary, not a second scheduling policy.
    pub fn await_cancellable<'a, F: std::future::Future + 'a>(
        &'a self,
        future: F,
    ) -> impl std::future::Future<Output = Result<F::Output, ExecutionServiceError>> + 'a {
        // Forward the original cancellation-first future without embedding
        // another copy of its concrete work in a forwarding poll frame.
        cancellable_await::run(&self.cancellation, future)
    }

    pub(crate) fn new(
        service: Rc<dyn RuntimeExecutionServices>,
        cancellation: CancellationToken,
    ) -> Self {
        let policy = service.cpu_cooperation_policy();
        let turn = match policy {
            CpuCooperationPolicy::NeverYield => None,
            // Retain the already-owned adapter directly; a budget needs no
            // separately allocated closure to call this same service.
            CpuCooperationPolicy::WorkQuantum(_) => Some(CpuTurnOwner::Service(service)),
        };
        Self {
            turn,
            cancellation,
            policy,
            pending_work: 0,
        }
    }

    /// Charge a completed unit of CPU work and yield only when the adapter's
    /// quantum is exhausted. Native `NeverYield` does not allocate a future.
    pub async fn checkpoint(&mut self, completed_work: u64) -> Result<(), ExecutionServiceError> {
        if self.cancellation.is_cancelled() {
            return Err(ExecutionServiceError::Cancelled);
        }
        let CpuCooperationPolicy::WorkQuantum(quantum) = self.policy else {
            return Ok(());
        };
        let total = u128::from(self.pending_work) + u128::from(completed_work);
        if total < u128::from(quantum.get()) {
            self.pending_work = total as u64;
            return Ok(());
        }
        self.pending_work = (total % u128::from(quantum.get())) as u64;
        let turn = self.turn.as_ref().expect("a work quantum owns a turn hook");
        let result = match select(turn.start(), self.cancellation.cancelled()).await {
            Either::Left((result, _listener)) => result,
            Either::Right((_reason, _turn)) => return Err(ExecutionServiceError::Cancelled),
        };
        if self.cancellation.is_cancelled() {
            return Err(ExecutionServiceError::Cancelled);
        }
        result?;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn with_test_turn(
        policy: CpuCooperationPolicy,
        cancellation: CancellationToken,
        turn: impl Fn() -> RuntimeServiceFuture<Result<(), ExecutionServiceError>> + 'static,
    ) -> Self {
        Self {
            turn: Some(CpuTurnOwner::Callback(Rc::new(turn))),
            cancellation,
            policy,
            pending_work: 0,
        }
    }
}

#[cfg(test)]
#[path = "cooperation/service_tests.rs"]
mod service_tests;

#[cfg(test)]
mod tests;
