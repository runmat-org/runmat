//! Graphics flush for a session that has no presentation host.
//!
//! MATLAB `-batch` completes `drawnow` without a display. A RunMat session
//! without a host presenter does the same: figures stay in the registry, so
//! `get`, `print`-style readers and later hosts see the current state, and the
//! flush completes with `NoFigure` presentation. A session may still own a
//! graphics callback queue with no presenter (a browser session with no
//! attached canvas does): a flush that processes callbacks drains it, so
//! host requests such as a ThemeChangedFcn after a host palette change run at
//! `drawnow`. Without a queue the requested callback policy is met trivially.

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
            callbacks: None,
            started: false,
            completed: false,
        })
    }

    fn prepare_flush_in_context(
        &self,
        runtime: &crate::context::RuntimeContext,
        request: GraphicsFlushRequest,
    ) -> Result<Pin<Box<dyn RuntimeGraphicsFlushOperation>>, RuntimeError> {
        Ok(Box::pin(HeadlessFlush {
            callbacks: session_callback_drain(runtime, request),
            request,
            started: false,
            completed: false,
        }))
    }
}

type CallbackDrain = Pin<Box<dyn Future<Output = Result<(), RuntimeError>>>>;

/// Drain the session's own callback queue for a flush that processes
/// callbacks. Builds without a host callback driver have nothing to drain.
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
fn session_callback_drain(
    runtime: &crate::context::RuntimeContext,
    request: GraphicsFlushRequest,
) -> Option<CallbackDrain> {
    if request.callbacks != GraphicsCallbackPolicy::Process {
        return None;
    }
    let queue = runtime
        .service_ports()
        .graphics_callback_queue()
        .and_then(|queue| queue.upgrade())
        .filter(|queue| !queue.is_closed())?;
    let runtime = runtime.clone();
    Some(Box::pin(async move {
        queue
            .process_selected_drawnow(&runtime)
            .await
            .map_err(crate::context::GraphicsCallbackDriveError::into_runtime_error)
    }))
}

#[cfg(not(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
)))]
fn session_callback_drain(
    _runtime: &crate::context::RuntimeContext,
    _request: GraphicsFlushRequest,
) -> Option<CallbackDrain> {
    None
}

struct HeadlessFlush {
    request: GraphicsFlushRequest,
    callbacks: Option<CallbackDrain>,
    /// The callback drain has been polled, so callbacks may have run.
    started: bool,
    completed: bool,
}

impl Future for HeadlessFlush {
    type Output = Result<GraphicsFlushReceipt, RuntimeError>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        if let Some(mut callbacks) = self.callbacks.take() {
            self.started = true;
            match callbacks.as_mut().poll(context) {
                Poll::Pending => {
                    self.callbacks = Some(callbacks);
                    return Poll::Pending;
                }
                Poll::Ready(Err(error)) => return Poll::Ready(Err(error)),
                Poll::Ready(Ok(())) => {}
            }
        }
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
        // A callback drain that started and did not finish may have run part
        // of the queue.
        if self.completed {
            GraphicsFlushDisposition::Published
        } else if self.started {
            GraphicsFlushDisposition::Indeterminate
        } else {
            GraphicsFlushDisposition::NotPublished
        }
    }

    fn abandon(self: Pin<&mut Self>) -> GraphicsFlushDisposition {
        self.disposition()
    }
}
