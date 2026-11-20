//! Bounded placement commands for an exact already-open native window.

use super::{
    Arc, AtomicBool, AtomicU8, Context, Future, HostRequest, HostedWindow, Ordering, Pin, Poll,
    SyncSender, TrySendError, Window, WindowId, WindowOpenPort, WindowOpenReceipt,
};
use crate::gui::frame_command::live_window_lifetime;
use crate::presentation::WindowPlacement;
use futures::channel::oneshot;
use runmat_execution::CancellationToken;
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
    Win32 { outer_rect: [i32; 4] },
    /// OS-observed bottom-left origin and extent in AppKit screen points.
    AppKit { origin: [f64; 2], size: [f64; 2] },
}

#[derive(Debug, thiserror::Error)]
pub enum NativePlacementError {
    #[error("this native window host does not support verified placement")]
    Unsupported,
    #[error("the plot window or native placement host has retired")]
    Closed,
    #[error("native window ingress is full")]
    Full,
    #[error("placement requires a visible, unmaximized window on an active desktop")]
    WindowState,
    #[error("native window or work-area geometry does not admit this placement")]
    Geometry,
    #[error("the native window did not acknowledge the requested outer bounds")]
    Unconfirmed,
}

pub(super) struct PlacementRequest {
    target: (WindowId, Arc<AtomicBool>),
    shutdown: Arc<AtomicBool>,
    #[cfg(any(test, windows, target_os = "macos"))]
    cancellation: CancellationToken,
    #[cfg(any(windows, target_os = "macos"))]
    placement: WindowPlacement,
    reply: oneshot::Sender<Result<NativePlacementReceipt, NativePlacementError>>,
    phase: Arc<AtomicU8>,
}

#[cfg(any(test, windows, target_os = "macos"))]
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
        self.phase
            .compare_exchange(QUEUED, DISPATCHED, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| NativePlacementError::Closed)?;
        if self.stopped() {
            // Dispatch won against dropping the waiter, but the original
            // cancellation can also arrive independently before OS submission.
            self.phase.store(REFUSED, Ordering::Release);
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
        cfg!(any(windows, target_os = "macos"))
    }

    pub fn place(
        &self,
        window: &WindowOpenReceipt,
        placement: WindowPlacement,
        cancellation: CancellationToken,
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
            window.frame_port().window_target(),
            placement,
            cancellation,
        ))
    }
}

impl NativePlacementTicket {
    fn new(
        sender: SyncSender<HostRequest>,
        shutdown: Arc<AtomicBool>,
        target: (WindowId, Arc<AtomicBool>),
        placement: WindowPlacement,
        cancellation: CancellationToken,
    ) -> Self {
        #[cfg(not(any(windows, target_os = "macos")))]
        let _ = placement;
        #[cfg(not(any(test, windows, target_os = "macos")))]
        let _ = cancellation;
        let (reply, receiver) = oneshot::channel();
        let phase = Arc::new(AtomicU8::new(QUEUED));
        Self {
            sender,
            request: Some(PlacementRequest {
                target,
                shutdown,
                #[cfg(any(test, windows, target_os = "macos"))]
                cancellation,
                #[cfg(any(windows, target_os = "macos"))]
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

pub(super) fn place(request: PlacementRequest, windows: &HashMap<WindowId, HostedWindow>) {
    let native = windows.get(&request.target.0).filter(|hosted| {
        hosted
            ._lifecycle_registration
            .signal()
            .is_some_and(|signal| live_window_lifetime(&request.target.1, &signal))
    });
    if request.phase.load(Ordering::Acquire) != QUEUED {
        return;
    }
    let result = match native {
        Some(hosted) if !request.shutdown.load(Ordering::Acquire) => {
            place_window(&hosted.window.window, &request)
        }
        _ => Err(NativePlacementError::Closed),
    };
    match &result {
        Ok(_) => request.phase.store(OBSERVED, Ordering::Release),
        Err(NativePlacementError::Unconfirmed) => {}
        Err(_) => {
            let _ = request.phase.compare_exchange(
                QUEUED,
                REFUSED,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
    }
    let _ = request.reply.send(result);
}

#[cfg(not(any(windows, target_os = "macos")))]
fn place_window(
    _: &Window,
    _: &PlacementRequest,
) -> Result<NativePlacementReceipt, NativePlacementError> {
    Err(NativePlacementError::Unsupported)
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
    if unsafe { IsWindowVisible(hwnd) == 0 || IsIconic(hwnd) != 0 || IsZoomed(hwnd) != 0 } {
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
    Ok(NativePlacementReceipt::Win32 {
        outer_rect: [observed.left, observed.top, observed.right, observed.bottom],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn placement_ticket_retires_queued_effect_and_preserves_dispatched_uncertainty() {
        for (dispatch, cancel) in [(false, false), (false, true), (true, false)] {
            let (sender, ingress) = mpsc::sync_channel(1);
            let lifetime = Arc::new(AtomicBool::new(false));
            let source = runmat_execution::CancellationSource::new();
            let mut ticket = NativePlacementTicket::new(
                sender,
                Arc::new(AtomicBool::new(false)),
                (WindowId::dummy(), Arc::clone(&lifetime)),
                WindowPlacement::Onscreen,
                source.token(),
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
            assert!(live_window_lifetime(&request.target.1, &lifetime));
            assert!(!live_window_lifetime(
                &request.target.1,
                &Arc::new(AtomicBool::new(false)),
            ));
            if dispatch {
                request.begin().unwrap();
                assert_eq!(ticket.abandon(), NativePlacementDisposition::Indeterminate);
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
