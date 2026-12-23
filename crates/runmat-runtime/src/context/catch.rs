//! Poll-scoped active catch authority for dynamic calls and rethrow.

use super::{RuntimeContext, RuntimeContextLocalId};
use runmat_thread_local::runmat_thread_local;
use runmat_value::MException;
use std::cell::RefCell;
use std::future::Future;
use std::marker::PhantomData;
use std::marker::PhantomPinned;
use std::mem::ManuallyDrop;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll};

runmat_thread_local! {
    static ACTIVE_CATCHES: RefCell<Vec<ActiveCatchFrame>> = const { RefCell::new(Vec::new()) };
}

struct ActiveCatchFrame {
    token: u64,
    owner: RuntimeContextLocalId,
    exception: Option<Rc<MException>>,
}

#[must_use]
/// A thread-local scope that cannot cross threads.
///
/// ```compile_fail
/// fn require_send<T: Send>() {}
/// require_send::<runmat_runtime::context::ActiveCatchGuard>();
/// ```
pub struct ActiveCatchGuard {
    token: u64,
    _local_affinity: PhantomData<Rc<()>>,
}

impl ActiveCatchGuard {
    pub(super) fn enter(owner: RuntimeContextLocalId, exception: Option<Rc<MException>>) -> Self {
        let token = ACTIVE_CATCHES.with(|stack| {
            let mut stack = stack.borrow_mut();
            let mut token = stack.last().map_or(1, |frame| frame.token.wrapping_add(1));
            while stack.iter().any(|frame| frame.token == token) {
                token = token.wrapping_add(1);
            }
            stack.push(ActiveCatchFrame {
                token,
                owner,
                exception,
            });
            token
        });
        Self {
            token,
            _local_affinity: PhantomData,
        }
    }
}

impl Drop for ActiveCatchGuard {
    fn drop(&mut self) {
        ACTIVE_CATCHES.with(|stack| {
            let mut stack = stack.borrow_mut();
            let position = stack
                .iter()
                .rposition(|frame| frame.token == self.token)
                .expect("active catch guard must own its stack frame");
            stack.remove(position);
        });
    }
}

/// Poll/drop scope tied to its originating thread-local runtime.
///
/// ```compile_fail
/// fn require_send<T: Send>() {}
/// require_send::<runmat_runtime::context::ActiveCatchFuture<std::future::Ready<()>>>();
/// ```
pub struct ActiveCatchFuture<F> {
    owner: RuntimeContextLocalId,
    exception: Option<Rc<MException>>,
    // An active catch scope is bound to this thread-local runtime owner.
    _local_affinity: PhantomData<Rc<()>>,
    future: Option<Pin<Box<F>>>,
}

impl<F> ActiveCatchFuture<F> {
    pub(super) fn new(runtime: &RuntimeContext, exception: Option<MException>, future: F) -> Self {
        Self::new_shared(runtime, exception.map(Rc::new), future)
    }

    pub(super) fn new_shared(
        runtime: &RuntimeContext,
        exception: Option<Rc<MException>>,
        future: F,
    ) -> Self {
        Self {
            owner: runtime.local_identity(),
            exception,
            _local_affinity: PhantomData,
            future: Some(Box::pin(future)),
        }
    }
}

impl<F: Future> Future for ActiveCatchFuture<F> {
    type Output = F::Output;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.as_mut().get_mut();
        let _guard = ActiveCatchGuard::enter(this.owner, this.exception.clone());
        let result = this
            .future
            .as_mut()
            .expect("catch future polled after completion")
            .as_mut()
            .poll(cx);
        if result.is_ready() {
            drop(this.future.take());
        }
        result
    }
}

impl<F> Drop for ActiveCatchFuture<F> {
    fn drop(&mut self) {
        if let Some(future) = self.future.take() {
            let _guard = ActiveCatchGuard::enter(self.owner, self.exception.clone());
            drop(future);
        }
    }
}

impl<F> Unpin for ActiveCatchFuture<F> {}

/// Poll and drop scope that does not allocate a box for the child future
/// already owned by an execution frame. The thread-local catch stack can
/// still grow with nesting. Cancellation drops the child under its catch.
///
/// ```compile_fail
/// fn require_send<T: Send>() {}
/// require_send::<runmat_runtime::context::UnboxedActiveCatchFuture<std::future::Ready<()>>>();
/// ```
pub struct UnboxedActiveCatchFuture<F> {
    owner: RuntimeContextLocalId,
    exception: Option<Rc<MException>>,
    future: ManuallyDrop<F>,
    completed: bool,
    _pin: PhantomPinned,
    _local_affinity: PhantomData<Rc<()>>,
}

impl<F> UnboxedActiveCatchFuture<F> {
    pub(super) fn new(
        runtime: &RuntimeContext,
        exception: Option<Rc<MException>>,
        future: F,
    ) -> Self {
        Self {
            owner: runtime.local_identity(),
            exception,
            future: ManuallyDrop::new(future),
            completed: false,
            _pin: PhantomPinned,
            _local_affinity: PhantomData,
        }
    }
}

impl<F: Future> Future for UnboxedActiveCatchFuture<F> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        // SAFETY: `_pin` makes the wrapper !Unpin. Once pinned, `future` stays
        // at this address until Drop; ManuallyDrop prevents an unscopeable
        // automatic field drop. We only project a pinned mutable reference.
        let this = unsafe { self.get_unchecked_mut() };
        assert!(!this.completed, "catch future polled after completion");
        let _guard = ActiveCatchGuard::enter(this.owner, this.exception.clone());
        // SAFETY: see the stable-address invariant above. `future` is never
        // moved after this projection, including in the wrapper's Drop.
        let result = unsafe { Pin::new_unchecked(&mut *this.future) }.poll(cx);
        if result.is_ready() {
            // Mark first so an unwinding child destructor cannot be run twice.
            this.completed = true;
            // SAFETY: this is the first and only drop on the ready path.
            unsafe { ManuallyDrop::drop(&mut this.future) };
        }
        result
    }
}

impl<F> Drop for UnboxedActiveCatchFuture<F> {
    fn drop(&mut self) {
        if !self.completed {
            let _guard = ActiveCatchGuard::enter(self.owner, self.exception.clone());
            self.completed = true;
            // SAFETY: this is the sole drop of an incomplete child;
            // ManuallyDrop suppresses automatic field drop afterward.
            unsafe { ManuallyDrop::drop(&mut self.future) };
        }
    }
}

pub(super) fn active_for(runtime: &RuntimeContext) -> Option<MException> {
    active_shared_for(runtime).as_deref().cloned()
}

pub(super) fn active_shared_for(runtime: &RuntimeContext) -> Option<Rc<MException>> {
    ACTIVE_CATCHES.with(|stack| {
        stack
            .borrow()
            .iter()
            .rev()
            .find(|frame| frame.owner == runtime.local_identity())
            .and_then(|frame| frame.exception.clone())
    })
}

#[cfg(test)]
mod tests;
