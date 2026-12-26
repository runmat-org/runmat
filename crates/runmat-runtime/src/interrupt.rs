use runmat_execution::cancellation::{CancellationSource, CancellationToken};
use runmat_execution::CancellationReason;
use runmat_thread_local::runmat_thread_local;
use std::cell::RefCell;

runmat_thread_local! {
    static INTERRUPT_HANDLE: RefCell<Option<CancellationToken>> = const { RefCell::new(None) };
}

pub struct InterruptGuard {
    previous: Option<CancellationToken>,
    runtime: Option<crate::context::RuntimeContext>,
}

impl InterruptGuard {
    pub fn install(handle: Option<CancellationToken>) -> Self {
        if let Some(runtime) = crate::context::legacy::active() {
            let replacement = handle.unwrap_or_else(|| CancellationSource::new().token());
            let previous = runtime.replace_cancellation_token(replacement);
            Self {
                previous: Some(previous),
                runtime: Some(runtime),
            }
        } else {
            let previous = INTERRUPT_HANDLE.with(|slot| slot.replace(handle));
            Self {
                previous,
                runtime: None,
            }
        }
    }
}

impl Drop for InterruptGuard {
    fn drop(&mut self) {
        if let Some(runtime) = &self.runtime {
            if let Some(previous) = self.previous.take() {
                runtime.replace_cancellation_token(previous);
            }
        } else {
            INTERRUPT_HANDLE.with(|slot| {
                slot.replace(self.previous.take());
            });
        }
    }
}

pub fn replace_interrupt(handle: Option<CancellationToken>) -> InterruptGuard {
    InterruptGuard::install(handle)
}

/// Why the active execution must stop: a cancelled generation or raised
/// interrupt (`User`), otherwise an elapsed inherited deadline.
pub fn stop_reason() -> Option<CancellationReason> {
    let _ = crate::analysis::fea_run_admission::FeaRunScope::check_current();
    if let Some(reason) =
        crate::context::legacy::read_active(|runtime| runtime.map(|r| r.stop_reason()))
    {
        return reason;
    }
    INTERRUPT_HANDLE.with(|slot| {
        slot.borrow()
            .as_ref()
            .and_then(CancellationToken::stop_reason)
    })
}

pub fn is_cancelled() -> bool {
    if crate::analysis::fea_run_admission::FeaRunScope::check_current().is_err() {
        return true;
    }
    if let Some(cancelled) =
        crate::context::legacy::read_active(|runtime| runtime.map(|r| r.is_cancelled()))
    {
        return cancelled;
    }
    INTERRUPT_HANDLE.with(|slot| {
        slot.borrow()
            .as_ref()
            .map(CancellationToken::is_cancelled)
            .unwrap_or(false)
    })
}

pub fn current_interrupt() -> Option<CancellationToken> {
    if let Some(token) =
        crate::context::legacy::read_active(|runtime| runtime.map(|r| r.cancellation()))
    {
        return Some(token);
    }
    INTERRUPT_HANDLE.with(|slot| slot.borrow().clone())
}

/// Runs `future` with `token` as its interrupt. The token is installed only while the future is
/// polled, so other tasks on the same thread keep their own interrupt. An interrupt the caller
/// already installed still stops the future.
pub async fn with_interrupt<F: std::future::Future>(
    token: CancellationToken,
    future: F,
) -> F::Output {
    let mut future = Box::pin(future);
    std::future::poll_fn(move |context| {
        let token = current_interrupt().map_or_else(|| token.clone(), |outer| outer.or(&token));
        let _guard = replace_interrupt(Some(token));
        future.as_mut().poll(context)
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scoped_interrupt_adds_to_the_callers_and_ends_with_the_future() {
        let outer = CancellationSource::new();
        let inner = CancellationSource::new();
        let _outer = replace_interrupt(Some(outer.token()));
        futures::executor::block_on(with_interrupt(inner.token(), async {
            assert!(!is_cancelled());
            inner.cancel(CancellationReason::Deadline);
            assert!(is_cancelled());
        }));
        assert!(!is_cancelled());
        let inner = CancellationSource::new();
        futures::executor::block_on(with_interrupt(inner.token(), async {
            outer.cancel(CancellationReason::User);
            assert!(is_cancelled());
        }));
    }
}
