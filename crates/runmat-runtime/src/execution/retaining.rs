//! Retire a pinned operation before releasing its associated lifetime owner.
//! This is inline state within the caller's existing continuation allocation.

use std::{
    future::Future,
    pin::Pin,
    task::{Context, Poll},
};

pin_project_lite::pin_project! {
    struct Retaining<F, T> {
        // Declaration order also preserves retirement on abandonment.
        #[pin]
        future: Option<F>,
        owner: Option<T>,
    }
}

// Construct in the caller instead of passing another full future-sized frame.
#[inline(always)]
pub(crate) fn with_retained_owner<F: Future, T>(
    future: F,
    owner: T,
) -> impl Future<Output = F::Output> {
    Retaining {
        future: Some(future),
        owner: Some(owner),
    }
}

impl<F: Future, T> Future for Retaining<F, T> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let mut this = self.project();
        match this
            .future
            .as_mut()
            .as_pin_mut()
            .expect("retained operation polled after completion")
            .poll(context)
        {
            Poll::Pending => Poll::Pending,
            Poll::Ready(output) => {
                this.future.set(None);
                this.owner.take();
                Poll::Ready(output)
            }
        }
    }
}

#[cfg(test)]
mod tests;
