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
    #[error("placement requires a visible, unmaximized window on an active desktop")]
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
            SelectedFrameScene {
                figure: figure.clone(),
                scene: scene.clone(),
            },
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
    #[cfg(target_os = "linux")]
    {
        if hosted.pending_placement.is_some() {
            request.finish(Err(NativePlacementError::Full));
            return;
        }
        match x11::dispatch(&hosted.window.window, &request) {
            Ok(observation) => {
                hosted.pending_placement = Some(PendingX11Placement {
                    request,
                    observation,
                })
            }
            Err(error) => request.finish(Err(error)),
        }
    }
    #[cfg(not(target_os = "linux"))]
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

#[cfg(target_os = "linux")]
pub(super) struct PendingX11Placement {
    request: PlacementRequest,
    observation: x11::Observation,
}

#[cfg(target_os = "linux")]
pub(super) fn observe_x11_placement(hosted: &mut HostedWindow) {
    let Some(pending) = hosted.pending_placement.take() else {
        return;
    };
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

#[cfg(windows)]
fn place_window(
    window: &Window,
    request: &PlacementRequest,
) -> Result<NativePlacementReceipt, NativePlacementError> {
    use crate::presentation::window_placement::DesktopRect;
    use windows_sys::Win32::Foundation::{HWND, RECT};
    use windows_sys::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MonitorFromWindow, MONITORINFO, MONITOR_DEFAULTTONEAREST,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetWindowRect, IsIconic, IsWindowVisible, IsZoomed, SetWindowPos, SWP_NOACTIVATE,
        SWP_NOOWNERZORDER, SWP_NOSIZE, SWP_NOZORDER,
    };
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};

    fn bounds(hwnd: HWND) -> Option<RECT> {
        let mut rect = RECT::default();
        // SAFETY: the HWND is borrowed from the exact live winit window;
        // Win32 only writes to the provided initialized rectangle.
        (unsafe { GetWindowRect(hwnd, &mut rect) } != 0).then_some(rect)
    }
    fn rectangles(rect: RECT) -> DesktopRect {
        DesktopRect {
            left: f64::from(rect.left),
            top: f64::from(rect.top),
            right: f64::from(rect.right),
            bottom: f64::from(rect.bottom),
        }
    }

    let handle = window
        .window_handle()
        .map_err(|_| NativePlacementError::Unsupported)?;
    let RawWindowHandle::Win32(handle) = handle.as_raw() else {
        return Err(NativePlacementError::Unsupported);
    };
    let hwnd = handle.hwnd.get() as HWND;
    // SAFETY: this runs on the owner thread while the winit window is held.
    if window.fullscreen().is_some()
        || unsafe { IsWindowVisible(hwnd) == 0 || IsIconic(hwnd) != 0 || IsZoomed(hwnd) != 0 }
    {
        return Err(NativePlacementError::WindowState);
    }
    let frame = bounds(hwnd).ok_or(NativePlacementError::Geometry)?;
    // SAFETY: monitor selection refers only to the current live window.
    let monitor = unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) };
    let mut info = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: the struct size and out-pointer meet the Win32 contract.
    if monitor.is_null() || unsafe { GetMonitorInfoW(monitor, &mut info) } == 0 {
        return Err(NativePlacementError::Geometry);
    }
    let placement = match request.placement {
        WindowPlacement::Edges { x, y } => {
            let scale = window.scale_factor();
            if !scale.is_finite() || scale <= 0.0 {
                return Err(NativePlacementError::Geometry);
            }
            WindowPlacement::Edges {
                x: x * scale,
                y: y * scale,
            }
        }
        other => other,
    };
    let [x, y] = placement
        .origin(rectangles(info.rcWork), rectangles(frame))
        .map_err(|_| NativePlacementError::Geometry)?;
    let coords = |coordinate: f64| {
        let rounded = coordinate.round();
        (rounded >= f64::from(i32::MIN) && rounded <= f64::from(i32::MAX))
            .then_some(rounded as i32)
            .ok_or(NativePlacementError::Geometry)
    };
    let (left, top) = (coords(x)?, coords(y)?);
    request.begin()?;
    if (left, top) != (frame.left, frame.top) {
        // SAFETY: exact live top-level HWND, on its owning thread, with
        // position-only flags. No resize, activation, or Z-order change.
        let updated = unsafe {
            SetWindowPos(
                hwnd,
                std::ptr::null_mut(),
                left,
                top,
                0,
                0,
                SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOOWNERZORDER,
            )
        };
        if updated == 0 {
            return Err(NativePlacementError::Unconfirmed);
        }
    }
    let observed = bounds(hwnd).ok_or(NativePlacementError::Unconfirmed)?;
    let extent = |rect: RECT| {
        [
            i64::from(rect.right) - i64::from(rect.left),
            i64::from(rect.bottom) - i64::from(rect.top),
        ]
    };
    if (observed.left, observed.top) != (left, top) || extent(observed) != extent(frame) {
        return Err(NativePlacementError::Unconfirmed);
    }
    let content_pixels = (|| {
        let primary = window.primary_monitor()?;
        let scale = window.scale_factor();
        // Distances and extents have an unambiguous shared conversion when
        // the selected and primary monitor use the same effective DPI.
        if scale != primary.scale_factor() || scale != window.current_monitor()?.scale_factor() {
            return None;
        }
        let position = window.inner_position().ok()?;
        let size = window.inner_size();
        let (left, top) = (f64::from(position.x), f64::from(position.y));
        let primary_left = f64::from(primary.position().x);
        let primary_bottom = f64::from(primary.position().y) + f64::from(primary.size().height);
        let content = DesktopRect {
            left,
            top,
            right: left + f64::from(size.width),
            bottom: top + f64::from(size.height),
        };
        if window.inner_position().ok()? != position
            || window.inner_size() != size
            || window.scale_factor() != scale
        {
            return None;
        }
        content.figure_content_pixels(primary_left, primary_bottom, scale)
    })();
    let again = bounds(hwnd).ok_or(NativePlacementError::Unconfirmed)?;
    if (again.left, again.top) != (left, top) || extent(again) != extent(observed) {
        return Err(NativePlacementError::Unconfirmed);
    }
    Ok(NativePlacementReceipt::Win32 {
        outer_rect: [observed.left, observed.top, observed.right, observed.bottom],
        content_pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::GraphicsReceiverKind;
    use std::sync::mpsc;

    #[test]
    fn placement_ticket_retires_queued_effect_and_preserves_dispatched_uncertainty() {
        let figure = GraphicsReceiverRef::issued(GraphicsReceiverKind::Figure { figure: 5 }, 1);
        let selection = SelectedFrameScene {
            figure: figure.clone(),
            scene: GraphicsSceneLease::candidate(5),
        };
        let stale_scene = SelectedFrameScene {
            figure,
            scene: GraphicsSceneLease::candidate(5),
        };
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
