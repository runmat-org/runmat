//! Win32 placement and readback on the exact selected window's owner.

use super::{
    NativePlacementError as Error, NativePlacementReceipt, PlacementRequest, Win32Extent, Window,
};
use crate::presentation::window_placement::DesktopRect;
use crate::presentation::WindowPlacement;
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{HWND, POINT, RECT};
use windows_sys::Win32::Graphics::Gdi::{
    ClientToScreen, GetMonitorInfoW, MonitorFromWindow, HMONITOR, MONITORINFO,
    MONITOR_DEFAULTTONEAREST,
};
use windows_sys::Win32::UI::HiDpi::{
    GetAwarenessFromDpiAwarenessContext, GetDpiForWindow, GetThreadDpiAwarenessContext,
    GetWindowDpiAwarenessContext, DPI_AWARENESS_PER_MONITOR_AWARE,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    GetClientRect, GetWindowRect, IsIconic, IsWindowVisible, IsZoomed, SetWindowPos,
    MONITORINFOF_PRIMARY, SWP_NOACTIVATE, SWP_NOOWNERZORDER, SWP_NOSIZE, SWP_NOZORDER,
};
use winit::platform::windows::MonitorHandleExtWindows;
use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};

const OBSERVATION_LIMIT: Duration = Duration::from_millis(750);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sample {
    outer: [i32; 4],
    client_origin: [i32; 2],
    extent: Win32Extent,
    monitor: HMONITOR,
}

fn hwnd(window: &Window) -> Result<HWND, Error> {
    let handle = window.window_handle().map_err(|_| Error::Unsupported)?;
    let RawWindowHandle::Win32(handle) = handle.as_raw() else {
        return Err(Error::Unsupported);
    };
    Ok(handle.hwnd.get() as HWND)
}

fn is_placeable(window: &Window, hwnd: HWND) -> bool {
    // SAFETY: HWND belongs to this live winit window on its owner thread.
    window.fullscreen().is_none()
        && unsafe { IsWindowVisible(hwnd) != 0 && IsIconic(hwnd) == 0 && IsZoomed(hwnd) == 0 }
}

fn native_dpi_coordinates(hwnd: HWND) -> bool {
    // SAFETY: these functions only read the server-defined DPI contexts of
    // the live HWND and the current native host thread. Requiring both to be
    // per-monitor aware keeps screen, client and work-area samples physical.
    unsafe {
        GetAwarenessFromDpiAwarenessContext(GetThreadDpiAwarenessContext())
            == DPI_AWARENESS_PER_MONITOR_AWARE
            && GetAwarenessFromDpiAwarenessContext(GetWindowDpiAwarenessContext(hwnd))
                == DPI_AWARENESS_PER_MONITOR_AWARE
    }
}

fn monitor_info(monitor: HMONITOR) -> Option<MONITORINFO> {
    let mut info = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: this live monitor identity came from Win32. Only the initialized
    // output struct is written, and failure does not supply a result.
    (!monitor.is_null() && unsafe { GetMonitorInfoW(monitor, &mut info) } != 0).then_some(info)
}

fn positive_size(rect: RECT) -> Option<[u32; 2]> {
    let width = u32::try_from(i64::from(rect.right) - i64::from(rect.left)).ok()?;
    let height = u32::try_from(i64::from(rect.bottom) - i64::from(rect.top)).ok()?;
    (width != 0 && height != 0).then_some([width, height])
}

fn edges(rect: RECT) -> [i32; 4] {
    [rect.left, rect.top, rect.right, rect.bottom]
}

fn sample(window: &Window, hwnd: HWND) -> Option<Sample> {
    if !native_dpi_coordinates(hwnd) {
        return None;
    }
    let mut outer = RECT::default();
    let mut client = RECT::default();
    let mut origin = POINT::default();
    // SAFETY: all queries target the same live selected HWND. The initialized
    // rects and point are valid for their respective writes.
    let (dpi, monitor) = unsafe {
        let dpi = GetDpiForWindow(hwnd);
        let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        if dpi == 0
            || monitor.is_null()
            || GetWindowRect(hwnd, &mut outer) == 0
            || GetClientRect(hwnd, &mut client) == 0
            || ClientToScreen(hwnd, &mut origin) == 0
            || dpi != GetDpiForWindow(hwnd)
            || monitor != MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
        {
            return None;
        }
        (dpi, monitor)
    };
    let extent = Win32Extent {
        outer: positive_size(outer)?,
        client: positive_size(client)?,
        dpi,
    };
    // Match the HWND to the actual Winit event owner. A DPI notification can
    // arrive before Winit finishes applying its resulting size.
    (window.scale_factor() == extent.scale()).then_some(Sample {
        outer: edges(outer),
        client_origin: [origin.x, origin.y],
        extent,
        monitor,
    })
}

impl Sample {
    fn observed_position(self, window: &Window) -> Option<[f64; 4]> {
        let primary = window.primary_monitor()?;
        let primary_handle = primary.hmonitor() as HMONITOR;
        let primary_rect = || {
            let info = monitor_info(primary_handle)?;
            (info.dwFlags & MONITORINFOF_PRIMARY != 0).then_some(edges(info.rcMonitor))
        };
        let primary_before = primary_rect()?;
        let scale = self.extent.scale();
        // The units and primary reference are documented. A global mixed-
        // scale MATLAB coordinate transform is not, so retain outer evidence
        // without inventing a Figure Position on a different-DPI display.
        if self.monitor != primary_handle && primary.scale_factor() != scale {
            return None;
        }
        if primary_rect()? != primary_before {
            return None;
        }
        let [x, y] = self.client_origin.map(f64::from);
        let [width, height] = self.extent.client.map(f64::from);
        let [primary_left, _, _, primary_bottom] = primary_before.map(f64::from);
        DesktopRect {
            left: x,
            top: y,
            right: x + width,
            bottom: y + height,
        }
        .figure_content_pixels(primary_left, primary_bottom, scale)
    }
}

pub(super) struct Observation {
    position: [i32; 2],
    previous_extent: Win32Extent,
    earlier: Option<Sample>,
    deadline: Instant,
}

impl Observation {
    pub(super) fn read(
        &mut self,
        window: &Window,
    ) -> Option<Result<NativePlacementReceipt, Error>> {
        if Instant::now() >= self.deadline {
            return Some(Err(Error::Unconfirmed));
        }
        let Ok(hwnd) = hwnd(window) else {
            return Some(Err(Error::Unconfirmed));
        };
        if !is_placeable(window, hwnd) {
            return Some(Err(Error::Unconfirmed));
        }
        let current = sample(window, hwnd).filter(|current| {
            [current.outer[0], current.outer[1]] == self.position
                && current.extent.retains_size(self.previous_extent)
        });
        let earlier = std::mem::replace(&mut self.earlier, current);
        // Observe the same HWND geometry and DPI on separate host turns.
        // Never retry the effect on disagreement, retirement or timeout.
        let current = current.filter(|&current| Some(current) == earlier)?;
        let content_pixels = current.observed_position(window);
        if sample(window, hwnd) != Some(current) {
            self.earlier = None;
            return None;
        }
        Some(Ok(NativePlacementReceipt::Win32 {
            outer_rect: current.outer,
            content_pixels,
        }))
    }
}

pub(super) fn dispatch(window: &Window, request: &PlacementRequest) -> Result<Observation, Error> {
    let hwnd = hwnd(window)?;
    if !is_placeable(window, hwnd) {
        return Err(Error::WindowState);
    }
    let before = sample(window, hwnd).ok_or(Error::Geometry)?;
    let work_area = monitor_info(before.monitor).ok_or(Error::Geometry)?.rcWork;
    let [left, top, right, bottom] = before.outer.map(f64::from);
    let placement = match request.placement {
        WindowPlacement::Edges { x, y } => {
            let scale = before.extent.scale();
            WindowPlacement::Edges {
                x: x * scale,
                y: y * scale,
            }
        }
        other => other,
    };
    let [x, y] = placement
        .origin(
            DesktopRect {
                left: f64::from(work_area.left),
                top: f64::from(work_area.top),
                right: f64::from(work_area.right),
                bottom: f64::from(work_area.bottom),
            },
            DesktopRect {
                left,
                top,
                right,
                bottom,
            },
        )
        .map_err(|_| Error::Geometry)?;
    let coordinate = |value: f64| {
        let rounded = value.round();
        (f64::from(i32::MIN)..=f64::from(i32::MAX))
            .contains(&rounded)
            .then_some(rounded as i32)
            .ok_or(Error::Geometry)
    };
    let position = [coordinate(x)?, coordinate(y)?];
    if sample(window, hwnd) != Some(before) {
        return Err(Error::Geometry);
    }
    request.begin()?;
    if position != [before.outer[0], before.outer[1]] {
        // SAFETY: exact borrowed HWND on the owning thread. These flags
        // never resize, activate or raise the window. A different monitor
        // may separately cause Win32 to issue a DPI transition.
        let moved = unsafe {
            SetWindowPos(
                hwnd,
                std::ptr::null_mut(),
                position[0],
                position[1],
                0,
                0,
                SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOOWNERZORDER,
            )
        };
        if moved == 0 {
            return Err(Error::Unconfirmed);
        }
    }
    Ok(Observation {
        position,
        previous_extent: before.extent,
        earlier: None,
        deadline: Instant::now() + OBSERVATION_LIMIT,
    })
}
