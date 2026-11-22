//! One physical CloseRequested on an acknowledged selected window frame.

use super::{live_window_lifetime, FramePort, SelectedFrameScene};
use runmat_value::{
    GraphicsCallbackHostFailure, GraphicsCallbackIngressFailure, GraphicsReceiverRef,
    GraphicsSceneLease,
};
use std::future::Future;
use std::pin::Pin;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::task::{Context, Poll};
use winit::window::WindowId;

pub type NativeFigureCloseTicket =
    Pin<Box<dyn Future<Output = Result<(), GraphicsCallbackHostFailure>> + Send>>;

pub type NativeFigureCloseSink = Arc<
    dyn Fn(
            NativeFigureCloseRequest,
        ) -> Result<NativeFigureCloseTicket, GraphicsCallbackIngressFailure>
        + Send
        + Sync,
>;

/// Only the selected native event loop can issue this request. Replacing the
/// frame retires its pre-dispatch right.
pub struct NativeFigureCloseRequest {
    window: WindowId,
    lifetime: Arc<AtomicBool>,
    frame: Arc<Mutex<bool>>,
    dispatched: AtomicBool,
    selected: SelectedFrameScene,
}

impl NativeFigureCloseRequest {
    pub fn figure(&self) -> &GraphicsReceiverRef {
        &self.selected.figure
    }

    pub fn scene(&self) -> &GraphicsSceneLease {
        &self.selected.scene
    }

    pub fn is_live(&self) -> bool {
        *self.frame.lock().expect("selected close frame poisoned")
            && !self.lifetime.load(Ordering::Acquire)
    }

    /// Frame retirement and dispatch admission share a single ordering.
    pub fn begin_dispatch(&self) -> bool {
        let live = self.frame.lock().expect("selected close frame poisoned");
        *live
            && !self.lifetime.load(Ordering::Acquire)
            && !self.dispatched.swap(true, Ordering::AcqRel)
    }

    pub fn belongs_to_window(&self, port: &FramePort) -> bool {
        let (window, lifetime) = port.window_target();
        self.window == window && live_window_lifetime(&self.lifetime, &lifetime) && self.is_live()
    }
}

struct ArmedClose {
    window: WindowId,
    lifetime: Arc<AtomicBool>,
    frame: Arc<Mutex<bool>>,
    selected: SelectedFrameScene,
    submit: NativeFigureCloseSink,
}

impl Drop for ArmedClose {
    fn drop(&mut self) {
        *self.frame.lock().expect("selected close frame poisoned") = false;
    }
}

/// A rejected request never falls through to raw physical removal. The
/// sole ticket stays owned here while the session handles it.
#[derive(Default)]
pub(in super::super) struct WindowCloseInput {
    selected: bool,
    armed: Option<ArmedClose>,
    pending: Option<NativeFigureCloseTicket>,
}

impl WindowCloseInput {
    pub(in super::super) fn begin_frame(&mut self, selected: bool) {
        self.selected = selected;
        self.armed = None;
    }

    pub(in super::super) fn presented(
        &mut self,
        window: WindowId,
        lifetime: Arc<AtomicBool>,
        selected: SelectedFrameScene,
        submit: NativeFigureCloseSink,
    ) {
        self.armed = Some(ArmedClose {
            window,
            lifetime,
            frame: Arc::new(Mutex::new(true)),
            selected,
            submit,
        });
        self.selected = true;
    }

    /// True means this selected host owns the request, including refusal.
    pub(in super::super) fn close_requested(&mut self) -> bool {
        if self.pending.is_some() {
            return true;
        }
        if let Some(armed) = self.armed.as_ref() {
            let request = NativeFigureCloseRequest {
                window: armed.window,
                lifetime: Arc::clone(&armed.lifetime),
                frame: Arc::clone(&armed.frame),
                dispatched: AtomicBool::new(false),
                selected: armed.selected.clone(),
            };
            if request.is_live() {
                match (armed.submit)(request) {
                    Ok(ticket) => self.pending = Some(ticket),
                    Err(cause) => log::warn!("selected native close refused: {cause:?}"),
                }
            }
        }
        self.selected
    }

    /// The exact Runtime receiver retirement closes the physical port.
    /// This observer only releases admission after the receipt settles.
    pub(in super::super) fn poll(&mut self, cx: &mut Context<'_>) {
        if self
            .pending
            .as_mut()
            .is_some_and(|ticket| matches!(ticket.as_mut().poll(cx), Poll::Ready(_)))
        {
            self.pending = None;
        }
    }
}
