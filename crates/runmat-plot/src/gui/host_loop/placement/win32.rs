//! Win32 placement and readback on the exact selected window's owner.

use super::{
    NativePlacementError as Error, NativePlacementReceipt, PlacementRequest, Win32Extent, Window,
};
use crate::presentation::window_placement::{maximized_onscreen_frame, DesktopRect};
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
    window.fullscreen().is_none() && unsafe { IsWindowVisible(hwnd) != 0 && IsIconic(hwnd) == 0 }
}

fn is_zoomed(hwnd: HWND) -> bool {
    // SAFETY: the caller obtained this exact live HWND on the owner thread.
    unsafe { IsZoomed(hwnd) != 0 }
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

fn desktop_rect(rect: [i32; 4]) -> DesktopRect {
    let [left, top, right, bottom] = rect.map(f64::from);
    DesktopRect {
        left,
        top,
        right,
        bottom,
    }
}

fn coordinate(value: f64) -> Result<i32, Error> {
    let rounded = value.round();
    (f64::from(i32::MIN)..=f64::from(i32::MAX))
        .contains(&rounded)
        .then_some(rounded as i32)
        .ok_or(Error::Geometry)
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

#[derive(Clone, Copy)]
enum PlacementTarget {
    Origin {
        position: [i32; 2],
        previous_extent: Win32Extent,
        requires_work_area_fit: bool,
    },
    MaximizedOnscreen {
        outer: [i32; 4],
        monitor: HMONITOR,
        work_area: [i32; 4],
        dpi: u32,
    },
}

impl PlacementTarget {
    fn accepts(self, hwnd: HWND, sample: Sample) -> bool {
        match self {
            Self::Origin {
                position,
                previous_extent,
                requires_work_area_fit,
            } => {
                !is_zoomed(hwnd)
                    && [sample.outer[0], sample.outer[1]] == position
                    && sample.extent.retains_size(previous_extent)
                    && (!requires_work_area_fit
                        || monitor_info(sample.monitor).is_some_and(|info| {
                            desktop_rect(edges(info.rcWork))
                                .contains_frame(desktop_rect(sample.outer))
                        }))
            }
            Self::MaximizedOnscreen {
                outer,
                monitor,
                work_area,
                dpi,
            } => {
                sample.outer == outer
                    && sample.monitor == monitor
                    && sample.extent.dpi == dpi
                    && monitor_info(monitor).is_some_and(|info| edges(info.rcWork) == work_area)
            }
        }
    }
}

pub(super) struct Observation {
    target: PlacementTarget,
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
        if matches!(self.target, PlacementTarget::Origin { .. }) && is_zoomed(hwnd) {
            return Some(Err(Error::Unconfirmed));
        }
        let current = sample(window, hwnd).filter(|&current| self.target.accepts(hwnd, current));
        let earlier = std::mem::replace(&mut self.earlier, current);
        // Observe the same HWND geometry and DPI on separate host turns.
        // Never retry the effect on disagreement, retirement or timeout.
        let current = current.filter(|&current| Some(current) == earlier)?;
        let content_pixels = current.observed_position(window);
        if !is_placeable(window, hwnd)
            || sample(window, hwnd) != Some(current)
            || !self.target.accepts(hwnd, current)
        {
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
    let zoomed = is_zoomed(hwnd);
    if zoomed && request.placement != WindowPlacement::Onscreen {
        return Err(Error::WindowState);
    }
    let before = sample(window, hwnd).ok_or(Error::Geometry)?;
    let work_area = edges(monitor_info(before.monitor).ok_or(Error::Geometry)?.rcWork);
    let area = desktop_rect(work_area);
    let frame = desktop_rect(before.outer);
    let scale = before.extent.scale();
    let (target, position, size, needs_placement) = if zoomed {
        // One nominal 96-DPI pixel of clearance, rounded up to physical pixels.
        // Fit the entire outer frame, including Win32's invisible borders.
        let fitted =
            maximized_onscreen_frame(area, frame, scale.ceil()).map_err(|_| Error::Geometry)?;
        let outer = [
            coordinate(fitted.left)?,
            coordinate(fitted.top)?,
            coordinate(fitted.right)?,
            coordinate(fitted.bottom)?,
        ];
        let width = outer[2]
            .checked_sub(outer[0])
            .filter(|&width| width > 0)
            .ok_or(Error::Geometry)?;
        let height = outer[3]
            .checked_sub(outer[1])
            .filter(|&height| height > 0)
            .ok_or(Error::Geometry)?;
        (
            PlacementTarget::MaximizedOnscreen {
                outer,
                monitor: before.monitor,
                work_area,
                dpi: before.extent.dpi,
            },
            [outer[0], outer[1]],
            Some([width, height]),
            outer != before.outer,
        )
    } else {
        let placement = match request.placement {
            WindowPlacement::Edges { x, y } => WindowPlacement::Edges {
                x: x * scale,
                y: y * scale,
            },
            other => other,
        };
        let [x, y] = placement.origin(area, frame).map_err(|_| Error::Geometry)?;
        let position = [coordinate(x)?, coordinate(y)?];
        (
            PlacementTarget::Origin {
                position,
                previous_extent: before.extent,
                requires_work_area_fit: placement == WindowPlacement::Onscreen,
            },
            position,
            None,
            position != [before.outer[0], before.outer[1]],
        )
    };
    if !is_placeable(window, hwnd) || is_zoomed(hwnd) != zoomed {
        return Err(Error::WindowState);
    }
    if sample(window, hwnd) != Some(before)
        || !monitor_info(before.monitor).is_some_and(|info| edges(info.rcWork) == work_area)
    {
        return Err(Error::Geometry);
    }
    request.begin()?;
    if needs_placement {
        let flags = SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOOWNERZORDER;
        let flags = if size.is_none() {
            flags | SWP_NOSIZE
        } else {
            flags
        };
        let [width, height] = size.unwrap_or([0, 0]);
        // SAFETY: exact borrowed HWND on the owner thread. The only resize is
        // the maximized onscreen fit. Neither path restores, activates or raises
        // the window. A later Win32 DPI transition is separately observed.
        let moved = unsafe {
            SetWindowPos(
                hwnd,
                std::ptr::null_mut(),
                position[0],
                position[1],
                width,
                height,
                flags,
            )
        };
        if moved == 0 {
            return Err(Error::Unconfirmed);
        }
    }
    Ok(Observation {
        target,
        earlier: None,
        deadline: Instant::now() + OBSERVATION_LIMIT,
    })
}
