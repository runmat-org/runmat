//! Bounded source exposure to quick-xml's asynchronous reader.

use super::super::cooperation::{checkpoint_owner, XmlBudgetOwner};
use crate::execution::ExecutionServiceError;
use std::future::Future;
use std::io;
use std::pin::Pin;
use std::task::{Context, Poll};
use tokio::io::{AsyncBufRead, AsyncRead, ReadBuf};

const SOURCE_CHUNK: usize = 4096;

type XmlCheckpointFuture = Pin<Box<dyn Future<Output = Result<(), ExecutionServiceError>>>>;

// AsyncBufRead requires a thread-safe I/O error even on the browser. Keep
// the execution cause in this reader; only this typed marker crosses XML's
// I/O interface, and the parser takes the original cause on failure.
#[derive(Debug, thiserror::Error)]
#[error("XML input checkpoint failed")]
struct XmlCheckpointFailed;

pub(super) struct CooperativeXmlBuf<'a> {
    source: &'a [u8],
    position: usize,
    exposed_end: usize,
    completed: u64,
    budget: Option<XmlBudgetOwner>,
    pending: Option<XmlCheckpointFuture>,
    failure: Option<ExecutionServiceError>,
}

impl<'a> CooperativeXmlBuf<'a> {
    pub(super) fn new(source: &'a [u8], budget: Option<XmlBudgetOwner>) -> Self {
        Self {
            source,
            position: 0,
            exposed_end: 0,
            completed: 0,
            budget,
            pending: None,
            failure: None,
        }
    }

    pub(super) fn take_execution_error(&mut self) -> Option<ExecutionServiceError> {
        self.failure.take()
    }
}

impl AsyncBufRead for CooperativeXmlBuf<'_> {
    fn poll_fill_buf(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<&[u8]>> {
        if self.failure.is_some() {
            return Poll::Ready(Err(io::Error::other(XmlCheckpointFailed)));
        }
        if self.position == self.exposed_end {
            if let Some(owner) = self.budget.clone() {
                if self.pending.is_none() {
                    self.pending = Some(checkpoint_owner(owner, self.completed));
                    self.completed = 0;
                }
                if let Some(future) = self.pending.as_mut() {
                    match future.as_mut().poll(cx) {
                        Poll::Pending => return Poll::Pending,
                        Poll::Ready(Err(error)) => {
                            self.pending = None;
                            self.failure = Some(error);
                            return Poll::Ready(Err(io::Error::other(XmlCheckpointFailed)));
                        }
                        Poll::Ready(Ok(())) => self.pending = None,
                    }
                }
            }
            self.exposed_end = self
                .position
                .saturating_add(SOURCE_CHUNK)
                .min(self.source.len());
        }
        Poll::Ready(Ok(&self.source[self.position..self.exposed_end]))
    }

    fn consume(mut self: Pin<&mut Self>, amount: usize) {
        let used = amount.min(self.exposed_end - self.position);
        self.position += used;
        self.completed += used as u64;
    }
}

impl AsyncRead for CooperativeXmlBuf<'_> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let available = match self.as_mut().poll_fill_buf(cx) {
            Poll::Pending => return Poll::Pending,
            Poll::Ready(Err(error)) => return Poll::Ready(Err(error)),
            Poll::Ready(Ok(available)) => available,
        };
        let copied = available.len().min(buf.remaining());
        buf.put_slice(&available[..copied]);
        self.consume(copied);
        Poll::Ready(Ok(()))
    }
}

#[cfg(test)]
#[path = "reader_tests.rs"]
mod tests;
