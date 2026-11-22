//! A popup command moves only through the already selected window's frame port.

use super::*;
use crate::plots::app_geometry::{ProgrammaticContextPopup, ProgrammaticPopupReceipt};

type PopupResult = Result<ProgrammaticPopupReceipt, FrameError>;

pub(in crate::gui) struct ExplicitContextCommand {
    target: FrameTarget,
    request: Option<ProgrammaticContextPopup>,
    response: Option<oneshot::Sender<PopupResult>>,
    state: Arc<FrameState>,
}

impl ExplicitContextCommand {
    pub(in crate::gui) fn window_id(&self) -> Option<WindowId> {
        self.target.window_id()
    }

    pub(in crate::gui) fn dispatch(
        mut self,
        lifetime: &Arc<std::sync::atomic::AtomicBool>,
        current: Option<&SelectedFrameScene>,
        present: impl FnOnce(ProgrammaticContextPopup) -> PopupResult,
    ) {
        let Some(request) = self.request.take() else {
            return;
        };
        let selected = current.is_some_and(|current| {
            current.figure.shares_lease(request.figure())
                && current.scene.shares_lease(request.scene())
        });
        if !self.target.matches_window_lifetime(lifetime) || !selected || !request.is_current() {
            return;
        }
        if !self.state.begin() {
            return;
        }
        let result = present(request);
        match &result {
            Ok(ProgrammaticPopupReceipt::Presented | ProgrammaticPopupReceipt::Withdrawn) => {
                self.state.presented();
            }
            Ok(
                ProgrammaticPopupReceipt::OutsideFigure | ProgrammaticPopupReceipt::NoVisibleItems,
            ) => {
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

impl Drop for ExplicitContextCommand {
    fn drop(&mut self) {
        self.state.abandon();
    }
}

impl FramePort {
    pub fn present_explicit_context_popup(
        &self,
        request: ProgrammaticContextPopup,
    ) -> ExplicitContextTicket {
        let (response, receiver) = oneshot::channel();
        let state = Arc::new(FrameState::default());
        ExplicitContextTicket {
            sender: Arc::clone(&self.sender),
            command: Some(ExplicitContextCommand {
                target: FrameTarget::Window {
                    id: self.window_id,
                    lifetime: self.close_signal.clone(),
                },
                request: Some(request),
                response: Some(response),
                state: state.clone(),
            }),
            receiver,
            state,
        }
    }
}

/// Lazy request on the existing event loop. A dropped, undispatched request
/// cannot open a popup, even if its message later reaches the window owner.
pub struct ExplicitContextTicket {
    sender: Arc<dyn FrameCommandSender>,
    command: Option<ExplicitContextCommand>,
    receiver: oneshot::Receiver<PopupResult>,
    state: Arc<FrameState>,
}

impl ExplicitContextTicket {
    pub fn disposition(&self) -> FrameDisposition {
        self.state.disposition()
    }

    pub fn abandon(&self) -> FrameDisposition {
        self.state.abandon()
    }
}

impl Future for ExplicitContextTicket {
    type Output = PopupResult;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if let Some(command) = self.command.take() {
            if let Err(error) = self
                .sender
                .send(NativeWindowRequest::ExplicitContext(command))
            {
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

impl Drop for ExplicitContextTicket {
    fn drop(&mut self) {
        self.state.abandon();
    }
}
