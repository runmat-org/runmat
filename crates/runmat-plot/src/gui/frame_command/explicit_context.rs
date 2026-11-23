//! Explicit draw operations use the already selected window's frame port.

use super::*;
use crate::plots::app_geometry::{
    GridScrollRequest, ProgrammaticContextPopup, ProgrammaticPopupReceipt,
};

type DrawResult<T> = Result<T, FrameError>;
pub(in crate::gui) type ExplicitContextCommand =
    SelectedDrawCommand<ProgrammaticContextPopup, ProgrammaticPopupReceipt>;
pub(in crate::gui) type GridScrollCommand = SelectedDrawCommand<GridScrollRequest, bool>;
pub type ExplicitContextTicket =
    SelectedDrawTicket<ProgrammaticContextPopup, ProgrammaticPopupReceipt>;
pub type GridScrollTicket = SelectedDrawTicket<GridScrollRequest, bool>;

pub(in crate::gui) struct SelectedDrawCommand<R, T> {
    target: FrameTarget,
    request: Option<R>,
    response: Option<oneshot::Sender<DrawResult<T>>>,
    state: Arc<FrameState>,
    accepts: fn(&R, &SelectedFrameScene) -> bool,
    published: fn(&T) -> Option<bool>,
}

impl<R, T> SelectedDrawCommand<R, T> {
    pub(in crate::gui) fn window_id(&self) -> Option<WindowId> {
        self.target.window_id()
    }

    pub(in crate::gui) fn dispatch(
        mut self,
        lifetime: &Arc<std::sync::atomic::AtomicBool>,
        current: Option<&SelectedFrameScene>,
        present: impl FnOnce(R) -> DrawResult<T>,
    ) {
        let Some(request) = self.request.take() else {
            return;
        };
        let selected = current.is_some_and(|current| (self.accepts)(&request, current));
        if !self.target.matches_window_lifetime(lifetime) || !selected {
            return;
        }
        if !self.state.begin() {
            return;
        }
        let result = present(request);
        match result.as_ref().ok().and_then(self.published) {
            Some(true) => {
                self.state.presented();
            }
            Some(false) => {
                self.state.not_presented();
            }
            // A renderer failure after admission can be indeterminate.
            _ => {}
        }
        if let Some(response) = self.response.take() {
            let _ = response.send(result);
        }
    }
}

impl<R, T> Drop for SelectedDrawCommand<R, T> {
    fn drop(&mut self) {
        self.state.abandon();
    }
}

impl FramePort {
    pub fn present_explicit_context_popup(
        &self,
        request: ProgrammaticContextPopup,
    ) -> ExplicitContextTicket {
        self.selected_draw(
            request,
            |request, current| {
                current.figure.shares_lease(request.figure())
                    && current.scene.shares_lease(request.scene())
                    && request.is_current()
            },
            |receipt| match receipt {
                ProgrammaticPopupReceipt::Presented | ProgrammaticPopupReceipt::Withdrawn => {
                    Some(true)
                }
                ProgrammaticPopupReceipt::OutsideFigure
                | ProgrammaticPopupReceipt::NoVisibleItems => Some(false),
                ProgrammaticPopupReceipt::Unavailable => None,
            },
            NativeWindowRequest::ExplicitContext,
        )
    }

    pub fn present_grid_scroll(&self, request: GridScrollRequest) -> GridScrollTicket {
        self.selected_draw(
            request,
            |request, current| {
                current.figure.shares_lease(request.figure())
                    && current.scene.shares_lease(request.scene())
                    && request.is_current()
            },
            |painted| Some(*painted),
            NativeWindowRequest::GridScroll,
        )
    }

    fn selected_draw<R, T>(
        &self,
        request: R,
        accepts: fn(&R, &SelectedFrameScene) -> bool,
        published: fn(&T) -> Option<bool>,
        enqueue: fn(SelectedDrawCommand<R, T>) -> NativeWindowRequest,
    ) -> SelectedDrawTicket<R, T> {
        let (response, receiver) = oneshot::channel();
        let state = Arc::new(FrameState::default());
        SelectedDrawTicket {
            sender: Arc::clone(&self.sender),
            command: Some(SelectedDrawCommand {
                target: FrameTarget::Window {
                    id: self.window_id,
                    lifetime: self.close_signal.clone(),
                },
                request: Some(request),
                response: Some(response),
                state: state.clone(),
                accepts,
                published,
            }),
            receiver,
            state,
            enqueue,
        }
    }
}

/// Lazy request on the existing event loop. A dropped, undispatched request
/// cannot affect pixels, even if its message later reaches the window owner.
pub struct SelectedDrawTicket<R, T> {
    sender: Arc<dyn FrameCommandSender>,
    command: Option<SelectedDrawCommand<R, T>>,
    receiver: oneshot::Receiver<DrawResult<T>>,
    state: Arc<FrameState>,
    enqueue: fn(SelectedDrawCommand<R, T>) -> NativeWindowRequest,
}

impl<R, T> Unpin for SelectedDrawTicket<R, T> {}

impl<R, T> SelectedDrawTicket<R, T> {
    pub fn disposition(&self) -> FrameDisposition {
        self.state.disposition()
    }

    pub fn abandon(&self) -> FrameDisposition {
        self.state.abandon()
    }
}

impl<R, T> Future for SelectedDrawTicket<R, T> {
    type Output = DrawResult<T>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if let Some(command) = self.command.take() {
            if let Err(error) = self.sender.send((self.enqueue)(command)) {
                self.state.abandon();
                return Poll::Ready(Err(error));
            }
        }
        match Pin::new(&mut self.receiver).poll(cx) {
            Poll::Ready(Ok(result)) => Poll::Ready(result),
            Poll::Ready(Err(_)) => Poll::Ready(Err(FrameError::WindowClosed)),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl<R, T> Drop for SelectedDrawTicket<R, T> {
    fn drop(&mut self) {
        self.state.abandon();
    }
}
