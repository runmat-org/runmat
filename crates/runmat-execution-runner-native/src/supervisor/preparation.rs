//! Bounded CPU/read-only preparation. A blocking closure never owns the
//! supervisor, durable store, scheduler, or exclusive authority guard.
use crate::{NativeExecutionError, NativeExecutionResult};
use std::sync::Arc;
use tokio::sync::Semaphore;

#[derive(Clone)]
pub(super) struct Preparation(Arc<Semaphore>);

impl Preparation {
    pub(super) fn new() -> Self {
        Self(Arc::new(Semaphore::new(1)))
    }

    pub(super) async fn run<T: Send + 'static>(
        &self,
        prepare: impl FnOnce() -> NativeExecutionResult<T> + Send + 'static,
    ) -> NativeExecutionResult<T> {
        let permit = Arc::clone(&self.0)
            .acquire_owned()
            .await
            .map_err(|_| NativeExecutionError::Protocol("supervisor preparation closed".into()))?;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            prepare()
        })
        .await
        .map_err(|error| {
            NativeExecutionError::Protocol(format!("supervisor preparation failed: {error}"))
        })?
    }
}
