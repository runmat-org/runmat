//! Graphics flush for a session that has no presentation host.
//!
//! MATLAB `-batch` completes `drawnow` without a display. A RunMat session
//! without a host presenter does the same: figures stay in the registry, so
//! `get`, `print`-style readers and later hosts see the current state, and the
//! flush completes with `NoFigure` presentation. There is no host callback
//! queue without a host, so the requested callback policy is met trivially.

use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll};

use super::{
    GraphicsCallbackPolicy, GraphicsCallbackReceipt, GraphicsFlushDisposition,
    GraphicsFlushReceipt, GraphicsFlushRequest, GraphicsPresentation,
    RuntimeGraphicsFlushOperation, RuntimeGraphicsPresentationService,
};
use crate::RuntimeError;

/// The presenter a session without a host flushes through. It owns no
/// surface and admits no app controls or scene presentation.
pub(crate) struct HeadlessGraphicsPresentation;

pub(crate) fn headless_graphics_presentation() -> Rc<dyn RuntimeGraphicsPresentationService> {
    Rc::new(HeadlessGraphicsPresentation)
}

impl RuntimeGraphicsPresentationService for HeadlessGraphicsPresentation {
    fn flush(&self, request: GraphicsFlushRequest) -> Pin<Box<dyn RuntimeGraphicsFlushOperation>> {
        Box::pin(HeadlessFlush {
            request,
            completed: false,
        })
    }
}

struct HeadlessFlush {
    request: GraphicsFlushRequest,
    completed: bool,
}

impl Future for HeadlessFlush {
    type Output = Result<GraphicsFlushReceipt, RuntimeError>;

    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
        self.completed = true;
        let callbacks = match self.request.callbacks {
            GraphicsCallbackPolicy::Process => GraphicsCallbackReceipt::Processed,
            GraphicsCallbackPolicy::Defer => GraphicsCallbackReceipt::Deferred,
        };
        Poll::Ready(Ok(GraphicsFlushReceipt {
            presentation: GraphicsPresentation::NoFigure,
            callbacks,
        }))
    }
}

impl RuntimeGraphicsFlushOperation for HeadlessFlush {
    fn disposition(&self) -> GraphicsFlushDisposition {
        // The flush has no host effect to lose: once polled it is complete.
        if self.completed {
            GraphicsFlushDisposition::Published
        } else {
            GraphicsFlushDisposition::NotPublished
        }
    }

    fn abandon(self: Pin<&mut Self>) -> GraphicsFlushDisposition {
        self.disposition()
    }
}
