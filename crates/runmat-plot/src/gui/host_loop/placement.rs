//! Bounded placement commands for an exact already-open native window.

use super::{
    Arc, AtomicBool, AtomicU8, Context, Future, HostRequest, HostedWindow, Ordering, Pin, Poll,
    SyncSender, TrySendError, Window, WindowId, WindowOpenPort,
};
use crate::gui::frame_command::{live_window_lifetime, FramePort, SelectedFrameScene};
use crate::presentation::WindowPlacement;
use futures::channel::oneshot;
use runmat_execution::CancellationToken;
use runmat_value::{GraphicsReceiverRef, GraphicsSceneLease};
use std::collections::HashMap;

const QUEUED: u8 = 0;
const RETIRED: u8 = 1;
const DISPATCHED: u8 = 2;
const OBSERVED: u8 = 3;
const REFUSED: u8 = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativePlacementDisposition {
    NotApplied,
    Indeterminate,
    Observed,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NativePlacementReceipt {
    /// OS-observed [left, top, right, bottom] in Win32 desktop coordinates.
    Win32 {
        outer_rect: [i32; 4],
        content_pixels: Option<[f64; 4]>,
    },
    /// OS-observed bottom-left origin and extent in AppKit screen points.
    AppKit {
        origin: [f64; 2],
        size: [f64; 2],
        content_pixels: [f64; 4],
    },
    /// OS-observed [left, top, right, bottom] in X11 root pixels.
    X11 {
        outer_rect: [i64; 4],
        content_pixels: Option<[f64; 4]>,
    },
}

impl NativePlacementReceipt {
    /// Observed content rectangle in Figure's nominal pixels, relative to
    /// the primary screen's bottom-left corner.
    pub fn figure_content_pixels(self) -> Option<[f64; 4]> {
        match self {
            Self::Win32 { content_pixels, .. } | Self::X11 { content_pixels, .. } => content_pixels,
            Self::AppKit { content_pixels, .. } => Some(content_pixels),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum NativePlacementError {
    #[error("this native window host does not support verified placement")]
    Unsupported,
    #[error("the plot window or native placement host has retired")]
    Closed,
    #[error("the selected Figure scene is no longer presented by this window")]
    SceneMismatch,
    #[error("native window ingress is full")]
    Full,
    #[error("placement is not supported for the window's current state or desktop")]
    WindowState,
    #[error("native window or work-area geometry does not admit this placement")]
    Geometry,
    #[error("the native window did not acknowledge the requested outer bounds")]
    Unconfirmed,
}

type AuthorizeDispatch = Box<dyn Fn(&dyn Fn() -> bool) -> bool + Send>;

pub(super) struct PlacementRequest {
    target: (WindowId, Arc<AtomicBool>),
    selection: SelectedFrameScene,
    shutdown: Arc<AtomicBool>,
    #[cfg(any(test, windows, target_os = "macos", target_os = "linux"))]
    cancellation: CancellationToken,
    #[cfg(any(test, windows, target_os = "macos", target_os = "linux"))]
    authorize: AuthorizeDispatch,
    #[cfg(any(windows, target_os = "macos", target_os = "linux"))]
    placement: WindowPlacement,
    reply: oneshot::Sender<Result<NativePlacementReceipt, NativePlacementError>>,
    phase: Arc<AtomicU8>,
}

impl PlacementRequest {
    fn matches_presented(&self, presented: Option<&SelectedFrameScene>) -> bool {
        presented.is_some_and(|scene| scene.shares_selection(&self.selection))
    }

    fn finish(self, result: Result<NativePlacementReceipt, NativePlacementError>) {
        if result.is_ok() {
            self.phase.store(OBSERVED, Ordering::Release);
        } else {
            // A failed observation after dispatch keeps the effect uncertain.
            let _ =
                self.phase
                    .compare_exchange(QUEUED, REFUSED, Ordering::AcqRel, Ordering::Acquire);
        }
        let _ = self.reply.send(result);
    }
}

#[cfg(any(test, windows, target_os = "macos", target_os = "linux"))]
impl PlacementRequest {
    fn stopped(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
            || self.target.1.load(Ordering::Acquire)
            || self.cancellation.is_cancelled()
    }

    fn begin(&self) -> Result<(), NativePlacementError> {
        if self.stopped() {
            return Err(NativePlacementError::Closed);
        }
        // Only the atomic ticket claim runs under Runtime's scene guard.
        // The platform call can then run without holding the registry.
        let claimed = (self.authorize)(&|| {
            self.phase
                .compare_exchange(QUEUED, DISPATCHED, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        });
        if !claimed || self.stopped() {
            // No call has reached the OS. Preserve retirement if a waiter
            // already won the race while the command was queued.
            let _ = self.phase.compare_exchange(
                DISPATCHED,
                REFUSED,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            return Err(NativePlacementError::Closed);
        }
        Ok(())
    }
}

pub struct NativePlacementTicket {
    sender: SyncSender<HostRequest>,
    request: Option<PlacementRequest>,
    reply: oneshot::Receiver<Result<NativePlacementReceipt, NativePlacementError>>,
    phase: Arc<AtomicU8>,
}

impl WindowOpenPort {
    pub const fn supports_placement() -> bool {
        cfg!(any(windows, target_os = "macos", target_os = "linux"))
    }

    /// Prepare placement for an exact live window and its presented scene.
    /// The supplied authorization admits the ticket's dispatch, not the
    /// platform call. Nothing is submitted before the first poll.
    pub fn place(
        &self,
        window: &FramePort,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        placement: WindowPlacement,
        cancellation: CancellationToken,
        authorize: impl Fn(&dyn Fn() -> bool) -> bool + Send + 'static,
    ) -> Result<NativePlacementTicket, NativePlacementError> {
        if !Self::supports_placement() {
            return Err(NativePlacementError::Unsupported);
        }
        if self.is_closed() {
            return Err(NativePlacementError::Closed);
        }
        Ok(NativePlacementTicket::new(
            self.sender.clone(),
            Arc::clone(&self.shutdown),
            window.window_target(),
            SelectedFrameScene::new(figure.clone(), scene.clone()),
            placement,
            cancellation,
            Box::new(authorize),
        ))
    }
}

impl NativePlacementTicket {
    fn new(
        sender: SyncSender<HostRequest>,
        shutdown: Arc<AtomicBool>,
        target: (WindowId, Arc<AtomicBool>),
        selection: SelectedFrameScene,
        placement: WindowPlacement,
        cancellation: CancellationToken,
        authorize: AuthorizeDispatch,
    ) -> Self {
        #[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
        let _ = placement;
        #[cfg(not(any(test, windows, target_os = "macos", target_os = "linux")))]
        let _ = (cancellation, authorize);
        let (reply, receiver) = oneshot::channel();
        let phase = Arc::new(AtomicU8::new(QUEUED));
        Self {
            sender,
            request: Some(PlacementRequest {
                target,
                selection,
                shutdown,
                #[cfg(any(test, windows, target_os = "macos", target_os = "linux"))]
                cancellation,
                #[cfg(any(test, windows, target_os = "macos", target_os = "linux"))]
                authorize,
                #[cfg(any(windows, target_os = "macos", target_os = "linux"))]
                placement,
                reply,
                phase: Arc::clone(&phase),
            }),
            reply: receiver,
            phase,
        }
    }

    pub fn disposition(&self) -> NativePlacementDisposition {
        disposition(self.phase.load(Ordering::Acquire))
    }

    /// Retire queued work or describe the effect history if dispatch won.
    pub fn abandon(&self) -> NativePlacementDisposition {
        disposition(
            self.phase
                .compare_exchange(QUEUED, RETIRED, Ordering::AcqRel, Ordering::Acquire)
                .unwrap_or_else(|phase| phase),
        )
    }
}

fn disposition(phase: u8) -> NativePlacementDisposition {
    match phase {
        QUEUED | RETIRED | REFUSED => NativePlacementDisposition::NotApplied,
        DISPATCHED => NativePlacementDisposition::Indeterminate,
        OBSERVED => NativePlacementDisposition::Observed,
        _ => unreachable!("native placement phase"),
    }
}

impl Future for NativePlacementTicket {
    type Output = Result<NativePlacementReceipt, NativePlacementError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if let Some(request) = self.request.take() {
            if self.phase.load(Ordering::Acquire) == RETIRED {
                return Poll::Ready(Err(NativePlacementError::Closed));
            }
            if let Err(error) = self.sender.try_send(HostRequest::Place(request)) {
                self.abandon();
                return Poll::Ready(Err(match error {
                    TrySendError::Full(_) => NativePlacementError::Full,
                    TrySendError::Disconnected(_) => NativePlacementError::Closed,
                }));
            }
        }
        match Pin::new(&mut self.reply).poll(cx) {
            Poll::Ready(Ok(result)) => Poll::Ready(result),
            Poll::Ready(Err(_)) => Poll::Ready(Err(NativePlacementError::Closed)),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for NativePlacementTicket {
    fn drop(&mut self) {
        self.abandon();
    }
}

pub(super) fn place(request: PlacementRequest, windows: &mut HashMap<WindowId, HostedWindow>) {
    let native = windows.get_mut(&request.target.0).filter(|hosted| {
        hosted
            ._lifecycle_registration
            .signal()
            .is_some_and(|signal| live_window_lifetime(&request.target.1, &signal))
    });
    if request.phase.load(Ordering::Acquire) != QUEUED {
        return;
    }
    let Some(hosted) = native.filter(|_| !request.shutdown.load(Ordering::Acquire)) else {
        request.finish(Err(NativePlacementError::Closed));
        return;
    };
    if !request.matches_presented(hosted.presented_scene.as_ref()) {
        request.finish(Err(NativePlacementError::SceneMismatch));
        return;
    }
    #[cfg(any(windows, target_os = "linux"))]
    {
        if hosted.pending_placement.is_some() {
            request.finish(Err(NativePlacementError::Full));
            return;
        }
        match observed_platform::dispatch(&hosted.window.window, &request) {
            Ok(observation) => {
                hosted.pending_placement = Some(PendingObservedPlacement {
                    request,
                    observation,
                })
            }
            Err(error) => request.finish(Err(error)),
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let result = place_window(&hosted.window.window, &request);
        request.finish(result);
    }
}

#[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
fn place_window(
    _: &Window,
    _: &PlacementRequest,
) -> Result<NativePlacementReceipt, NativePlacementError> {
    Err(NativePlacementError::Unsupported)
}

#[cfg(target_os = "linux")]
#[path = "placement/x11.rs"]
mod x11;
#[cfg(target_os = "linux")]
#[path = "placement/x11_area.rs"]
mod x11_area;
#[cfg(windows)]
#[path = "placement/win32.rs"]
mod win32;
#[cfg(windows)]
use win32 as observed_platform;
#[cfg(target_os = "linux")]
use x11 as observed_platform;

#[cfg(any(windows, target_os = "linux"))]
pub(super) struct PendingObservedPlacement {
    request: PlacementRequest,
    observation: observed_platform::Observation,
}

#[cfg(any(windows, target_os = "linux"))]
pub(super) fn observe_placement(hosted: &mut HostedWindow) {
    let Some(pending) = hosted.pending_placement.take() else {
        return;
    };
    #[cfg(windows)]
    let mut pending = pending;
    let result = if pending.request.stopped() {
        Some(Err(NativePlacementError::Closed))
    } else if !pending
        .request
        .matches_presented(hosted.presented_scene.as_ref())
    {
        Some(Err(NativePlacementError::SceneMismatch))
    } else {
        pending.observation.read(&hosted.window.window)
    };
    if let Some(result) = result {
        pending.request.finish(result);
    } else {
        hosted.pending_placement = Some(pending);
    }
}

#[cfg(target_os = "macos")]
#[path = "placement/macos.rs"]
mod macos;
#[cfg(target_os = "macos")]
use macos::place_window;

#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Win32Extent {
    outer: [u32; 2],
    client: [u32; 2],
    dpi: u32,
}

#[cfg(any(windows, test))]
impl Win32Extent {
    fn scale(self) -> f64 {
        f64::from(self.dpi) / 96.0
    }

    fn retains_size(self, before: Self) -> bool {
        if self.dpi == before.dpi {
            return self.outer == before.outer && self.client == before.client;
        }
        // Winit's WM_DPICHANGED rescales the previous client area, then
        // reapplies the destination monitor's non-client decorations. The
        // outer physical size is not a useful cross-DPI invariant.
        let old = winit::dpi::PhysicalSize::new(before.client[0], before.client[1]);
        let expected = old
            .to_logical::<f64>(before.scale())
            .to_physical::<u32>(self.scale());
        self.client == [expected.width, expected.height]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::GraphicsReceiverKind;
    use std::sync::mpsc;

    #[test]
    fn win32_placement_retains_client_size_across_native_dpi_changes() {
        let before = Win32Extent {
            outer: [656, 518],
            client: [639, 479],
            dpi: 96,
        };
        assert!(before.retains_size(before));
        assert!(!Win32Extent {
            outer: [657, 518],
            ..before
        }
        .retains_size(before));
        assert!(!Win32Extent {
            client: [638, 479],
            ..before
        }
        .retains_size(before));
        let scaled = Win32Extent {
            outer: [985, 776],
            client: [959, 719],
            dpi: 144,
        };
        assert!(scaled.retains_size(before));
        assert!(!Win32Extent {
            client: [958, 719],
            ..scaled
        }
        .retains_size(before));
        assert!(!Win32Extent {
            client: before.client,
            ..scaled
        }
        .retains_size(before));
    }

    #[test]
    fn placement_ticket_retires_queued_effect_and_preserves_dispatched_uncertainty() {
        let figure = GraphicsReceiverRef::issued(GraphicsReceiverKind::Figure { figure: 5 }, 1);
        let selection = SelectedFrameScene::new(figure.clone(), GraphicsSceneLease::candidate(5));
        let stale_scene = SelectedFrameScene::new(figure, GraphicsSceneLease::candidate(5));
        for (dispatch, cancel, admit) in [
            (false, false, true),
            (false, true, true),
            (true, false, true),
            (true, false, false),
        ] {
            let (sender, ingress) = mpsc::sync_channel(1);
            let lifetime = Arc::new(AtomicBool::new(false));
            let source = runmat_execution::CancellationSource::new();
            let mut ticket = NativePlacementTicket::new(
                sender,
                Arc::new(AtomicBool::new(false)),
                (WindowId::dummy(), Arc::clone(&lifetime)),
                selection.clone(),
                WindowPlacement::Onscreen,
                source.token(),
                Box::new(move |claim| admit && claim()),
            );
            assert!(
                ingress.try_recv().is_err(),
                "placement began before polling"
            );
            let mut cx = Context::from_waker(futures::task::noop_waker_ref());
            assert!(Pin::new(&mut ticket).poll(&mut cx).is_pending());
            let HostRequest::Place(request) = ingress.try_recv().unwrap() else {
                panic!("expected placement request");
            };
            assert!(request.matches_presented(Some(&selection)));
            assert!(!request.matches_presented(Some(&stale_scene)));
            assert!(!request.matches_presented(None));
            assert!(live_window_lifetime(&request.target.1, &lifetime));
            assert!(!live_window_lifetime(
                &request.target.1,
                &Arc::new(AtomicBool::new(false)),
            ));
            if dispatch && admit {
                request.begin().unwrap();
                assert_eq!(ticket.abandon(), NativePlacementDisposition::Indeterminate);
            } else if dispatch {
                assert!(matches!(request.begin(), Err(NativePlacementError::Closed)));
                assert_eq!(ticket.abandon(), NativePlacementDisposition::NotApplied);
            } else if cancel {
                source.cancel(runmat_execution::CancellationReason::User);
                assert!(matches!(request.begin(), Err(NativePlacementError::Closed)));
                assert_eq!(ticket.disposition(), NativePlacementDisposition::NotApplied);
            } else {
                assert_eq!(ticket.abandon(), NativePlacementDisposition::NotApplied);
                assert!(matches!(request.begin(), Err(NativePlacementError::Closed)));
            }
        }
    }
}
