//! Waiters belong to the exact Axes entry and follow its committed scene edits.

use super::{axes_read_metadata, FigureState};
use crate::builtins::plotting::properties::axes_wait_condition::{
    AxesWaitCondition, ObservedAxesValue,
};
use futures::task::AtomicWaker;
use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc, Weak,
};
use std::task::{Context, Poll};

pub(super) struct Watch {
    condition: AxesWaitCondition,
    initial: Option<ObservedAxesValue<'static>>,
    outcome: AtomicU8,
    waker: AtomicWaker,
}

#[repr(u8)]
enum Outcome {
    Pending,
    Matched,
    Unavailable,
}

impl Watch {
    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    pub(super) fn settled(&self) -> bool {
        self.outcome.load(Ordering::Acquire) != Outcome::Pending as u8
    }

    pub(super) fn poll(&self, cx: &mut Context<'_>) -> Poll<crate::BuiltinResult<()>> {
        self.waker.register(cx.waker());
        match self.outcome.load(Ordering::Acquire) {
            outcome if outcome == Outcome::Matched as u8 => Poll::Ready(Ok(())),
            outcome if outcome == Outcome::Unavailable as u8 => {
                Poll::Ready(Err(self.condition.unavailable()))
            }
            _ => Poll::Pending,
        }
    }

    fn observe(&self, current: Option<ObservedAxesValue<'_>>) -> bool {
        let Some(current) = current else {
            // An unproved commit cannot be skipped. It might have matched,
            // and a later known value cannot recover the missing history.
            self.outcome
                .store(Outcome::Unavailable as u8, Ordering::Release);
            return true;
        };
        // Equality waits were unequal at admission. The first proved
        // equality must be a matching commit, regardless of earlier
        // nonmatching changes. Any-change compares only with admission.
        let matched = match &self.condition.target {
            Some(target) => *target == current,
            None => self
                .initial
                .as_ref()
                .is_some_and(|initial| *initial != current),
        };
        if matched {
            self.outcome
                .store(Outcome::Matched as u8, Ordering::Release);
            true
        } else {
            false
        }
    }
}

#[derive(Default)]
pub(super) struct Waiters(Vec<Weak<Watch>>);

impl Waiters {
    /// The registry guards validation, the initial read and registration.
    /// A satisfied equality condition never creates a pending observer.
    pub(super) fn subscribe(
        &mut self,
        condition: AxesWaitCondition,
        initial: ObservedAxesValue<'_>,
    ) -> Option<Arc<Watch>> {
        if condition
            .target
            .as_ref()
            .is_some_and(|target| *target == initial)
        {
            return None;
        }
        let initial = condition.target.is_none().then(|| initial.into_owned());
        let watch = Arc::new(Watch {
            condition,
            initial,
            outcome: AtomicU8::new(Outcome::Pending as u8),
            waker: AtomicWaker::new(),
        });
        self.0.retain(|watch| watch.strong_count() != 0);
        self.0.push(Arc::downgrade(&watch));
        Some(watch)
    }
}

/// Latch under the existing scene transaction lock. Waking is deferred until
/// after releasing that lock; executors may synchronously reenter the registry.
#[derive(Default)]
pub(super) struct Wakeups(Vec<Arc<Watch>>);

impl Wakeups {
    pub(super) fn latch_scene(&mut self, state: &mut FigureState) {
        let figure = &state.figure;
        for (&index, entry) in &mut state.axes_receivers {
            if entry.property_waiters.0.is_empty() {
                continue;
            }
            let Some((meta, layout)) = axes_read_metadata(figure, index) else {
                // A removed Axes settles through its exact retirement token.
                continue;
            };
            entry.property_waiters.0.retain(|waiting| {
                let Some(watch) = waiting.upgrade() else {
                    return false;
                };
                let value = watch.condition.read(figure, index, meta, layout);
                if watch.observe(value) {
                    self.0.push(watch);
                    false
                } else {
                    true
                }
            });
        }
    }
}

impl Drop for Wakeups {
    fn drop(&mut self) {
        for watch in self.0.drain(..) {
            watch.waker.wake();
        }
    }
}
