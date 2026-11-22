//! X11 placement uses Winit's window owner for dispatch and readback.

use super::x11_area::{monitor_work_area, PixelRect, Strut};
use super::{NativePlacementError as Error, NativePlacementReceipt, PlacementRequest, Window};
use crate::presentation::window_placement::{DesktopRect, WindowPlacement};
use std::ffi::{c_long, c_uchar, c_ulong, CStr};
use std::ptr::{self, NonNull};
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use winit::dpi::PhysicalPosition;
use winit::raw_window_handle::{
    HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle,
};
use x11_dl::xlib;

const MAX_DESKTOPS: c_long = 128;
const MAX_CLIENTS: c_long = 512;
const OBSERVATION_LIMIT: Duration = Duration::from_millis(750);

struct Properties {
    api: &'static xlib::Xlib,
    display: NonNull<xlib::Display>,
}

struct PropertyData {
    api: &'static xlib::Xlib,
    data: *mut c_uchar,
}

impl Drop for PropertyData {
    fn drop(&mut self) {
        if !self.data.is_null() {
            // SAFETY: this pointer was allocated by XGetWindowProperty.
            unsafe { (self.api.XFree)(self.data.cast()) };
        }
    }
}

impl Properties {
    fn values(
        &self,
        window: c_ulong,
        name: &CStr,
        kind: xlib::Atom,
        limit: c_long,
    ) -> Result<Option<Vec<u32>>, Error> {
        let mut actual_kind = 0;
        let mut format = 0;
        let mut count = 0;
        let mut remaining = 0;
        let mut buffer = PropertyData {
            api: self.api,
            data: ptr::null_mut(),
        };
        // SAFETY: called only on the native owner thread, while the selected
        // Winit window keeps its Display alive. Query a bounded property and
        // leave it intact. The initialized out-parameters own its reply.
        let status = unsafe {
            let display = self.display.as_ptr();
            let property = (self.api.XInternAtom)(display, name.as_ptr(), xlib::True);
            if property == 0 {
                return Ok(None);
            }
            (self.api.XGetWindowProperty)(
                display,
                window,
                property,
                0,
                limit,
                xlib::False,
                kind,
                &mut actual_kind,
                &mut format,
                &mut count,
                &mut remaining,
                &mut buffer.data,
            )
        };
        if status != i32::from(xlib::Success) {
            return Err(Error::Geometry);
        }
        if actual_kind == 0 {
            return Ok(None);
        }
        if actual_kind != kind || format != 32 || remaining != 0 || count > limit as c_ulong {
            return Err(Error::Geometry);
        }
        if count == 0 {
            return Ok(Some(Vec::new()));
        }
        if buffer.data.is_null() {
            return Err(Error::Geometry);
        }
        // SAFETY: for format 32, Xlib returns an array of C longs, including
        // on LP64. Read only the verified element count, before XFree.
        let values =
            unsafe { std::slice::from_raw_parts(buffer.data.cast::<c_ulong>(), count as usize) };
        Ok(Some(values.iter().map(|value| *value as u32).collect()))
    }

    fn cardinal<const N: usize>(
        &self,
        window: c_ulong,
        name: &CStr,
    ) -> Result<Option<[u32; N]>, Error> {
        self.values(window, name, xlib::XA_CARDINAL, N as c_long)?
            .map(|values| values.try_into().map_err(|_| Error::Geometry))
            .transpose()
    }

    fn viewable(&self, window: c_ulong) -> Result<bool, Error> {
        // SAFETY: same live Display as the property queries. Xlib initializes
        // the entire result on a successful XGetWindowAttributes call.
        unsafe {
            let mut result = std::mem::MaybeUninit::<xlib::XWindowAttributes>::uninit();
            if (self.api.XGetWindowAttributes)(self.display.as_ptr(), window, result.as_mut_ptr())
                == 0
            {
                return Err(Error::Geometry);
            }
            Ok(result.assume_init().map_state == xlib::IsViewable)
        }
    }

    fn root_geometry(&self, screen: i32) -> Result<(c_ulong, PixelRect), Error> {
        let (mut actual_root, mut x, mut y, mut width, mut height, mut border, mut depth) =
            (0, 0, 0, 0, 0, 0, 0);
        // SAFETY: the screen and Display are from the same Winit handle.
        // GetGeometry returns the current root size after RandR changes.
        let (root, status) = unsafe {
            let display = self.display.as_ptr();
            let root = (self.api.XRootWindow)(display, screen);
            if root == 0 {
                return Err(Error::Geometry);
            }
            let status = (self.api.XGetGeometry)(
                display,
                root,
                &mut actual_root,
                &mut x,
                &mut y,
                &mut width,
                &mut height,
                &mut border,
                &mut depth,
            );
            (root, status)
        };
        if status == 0 || actual_root != root || x != 0 || y != 0 || border != 0 {
            return Err(Error::Geometry);
        }
        let area = PixelRect::from_origin_size([0, 0], [width, height]).ok_or(Error::Geometry)?;
        Ok((root, area))
    }
}

fn selected_work_area(window: &Window) -> Result<PixelRect, Error> {
    static API: OnceLock<Option<xlib::Xlib>> = OnceLock::new();
    let display = window.display_handle().map_err(|_| Error::Unsupported)?;
    let native = window.window_handle().map_err(|_| Error::Unsupported)?;
    let (RawDisplayHandle::Xlib(display), RawWindowHandle::Xlib(native)) =
        (display.as_raw(), native.as_raw())
    else {
        // A Wayland compositor does not expose absolute top-level placement.
        return Err(Error::Unsupported);
    };
    let api = API
        .get_or_init(|| xlib::Xlib::open().ok())
        .as_ref()
        .ok_or(Error::Unsupported)?;
    let properties = Properties {
        api,
        display: display.display.ok_or(Error::Unsupported)?.cast(),
    };
    let (root_id, root) = properties.root_geometry(display.screen)?;
    if !properties.viewable(native.window)?
        || window.is_minimized() == Some(true)
        || window.is_maximized()
        || window.fullscreen().is_some()
    {
        return Err(Error::WindowState);
    }
    let [desktop] = properties
        .cardinal(root_id, c"_NET_CURRENT_DESKTOP")?
        .ok_or(Error::Unsupported)?;
    if let Some([owner]) = properties.cardinal(native.window, c"_NET_WM_DESKTOP")? {
        if owner != desktop && owner != u32::MAX {
            return Err(Error::WindowState);
        }
    }
    let data = properties
        .values(
            root_id,
            c"_NET_WORKAREA",
            xlib::XA_CARDINAL,
            MAX_DESKTOPS * 4,
        )?
        .ok_or(Error::Unsupported)?;
    if !data.len().is_multiple_of(4) {
        return Err(Error::Geometry);
    }
    let [x, y, width, height] = data
        .chunks_exact(4)
        .nth(desktop as usize)
        .ok_or(Error::Geometry)?
    else {
        return Err(Error::Geometry);
    };
    // EWMH stores the signed viewport coordinates in CARDINAL slots.
    let work = PixelRect::from_origin_size([*x as i32, *y as i32], [*width, *height])
        .ok_or(Error::Geometry)?;
    let monitor = window.current_monitor().ok_or(Error::Geometry)?;
    let position = monitor.position();
    let size = monitor.size();
    let selected = PixelRect::from_origin_size([position.x, position.y], [size.width, size.height])
        .ok_or(Error::Geometry)?;
    let single = window.available_monitors().take(2).count() == 1;
    let mut struts = Vec::new();
    if !single {
        let clients = properties
            .values(root_id, c"_NET_CLIENT_LIST", xlib::XA_WINDOW, MAX_CLIENTS)?
            .ok_or(Error::Unsupported)?;
        for client in clients {
            let client = c_ulong::from(client);
            let strut =
                if let Some(values) = properties.cardinal(client, c"_NET_WM_STRUT_PARTIAL")? {
                    Strut::partial(values)
                } else if let Some(values) = properties.cardinal(client, c"_NET_WM_STRUT")? {
                    Strut::full(values, root).ok_or(Error::Geometry)?
                } else {
                    continue;
                };
            let owner = properties.cardinal(client, c"_NET_WM_DESKTOP")?;
            let active = match owner {
                Some([owner]) => owner == desktop || owner == u32::MAX,
                None => properties.viewable(client)?,
            };
            if active {
                struts.push(strut);
            }
        }
    }
    monitor_work_area(root, selected, work, single, struts).ok_or(Error::Geometry)
}

impl From<PixelRect> for DesktopRect {
    fn from(rect: PixelRect) -> Self {
        Self {
            left: rect.left as f64,
            top: rect.top as f64,
            right: rect.right as f64,
            bottom: rect.bottom as f64,
        }
    }
}

fn outer(window: &Window) -> Option<PixelRect> {
    let position = window.outer_position().ok()?;
    let size = window.outer_size();
    PixelRect::from_origin_size([position.x, position.y], [size.width, size.height])
}

fn content_pixels(window: &Window) -> Option<[f64; 4]> {
    let primary = window.primary_monitor()?;
    let position = window.inner_position().ok()?;
    let size = window.inner_size();
    let content = PixelRect::from_origin_size([position.x, position.y], [size.width, size.height])?;
    let primary_position = primary.position();
    let primary_bottom = f64::from(primary_position.y) + f64::from(primary.size().height);
    // X11 offsets and Position use actual screen pixels.
    DesktopRect::from(content).figure_content_pixels(
        f64::from(primary_position.x),
        primary_bottom,
        1.0,
    )
}

pub(super) struct Observation {
    expected: PixelRect,
    requires_work_area_fit: bool,
    deadline: Instant,
}

impl Observation {
    pub(super) fn read(&self, window: &Window) -> Option<Result<NativePlacementReceipt, Error>> {
        if let Some(observed) = outer(window).filter(|frame| *frame == self.expected) {
            if self.requires_work_area_fit {
                // The WM can change state or panel reservations after moving
                // the window. Matching coordinates alone do not prove it fits.
                if !selected_work_area(window).is_ok_and(|area| area.contains(observed)) {
                    return Some(Err(Error::Unconfirmed));
                }
            }
            let content_pixels = content_pixels(window);
            if outer(window) == Some(observed) {
                return Some(Ok(NativePlacementReceipt::X11 {
                    outer_rect: [observed.left, observed.top, observed.right, observed.bottom],
                    content_pixels,
                }));
            }
        }
        (Instant::now() >= self.deadline).then_some(Err(Error::Unconfirmed))
    }
}

pub(super) fn dispatch(window: &Window, request: &PlacementRequest) -> Result<Observation, Error> {
    let area = selected_work_area(window)?;
    let current = outer(window).ok_or(Error::Geometry)?;
    let [x, y] = request
        .placement
        .origin(area.into(), current.into())
        .map_err(|_| Error::Geometry)?;
    let coordinate = |value: f64| {
        let rounded = value.round();
        // X11 ConfigureWindow positions have signed 16-bit wire bounds.
        (rounded >= f64::from(i16::MIN) && rounded <= f64::from(i16::MAX))
            .then_some(rounded as i32)
            .ok_or(Error::Geometry)
    };
    let (x, y) = (coordinate(x)?, coordinate(y)?);
    let width = u32::try_from(current.right - current.left).map_err(|_| Error::Geometry)?;
    let height = u32::try_from(current.bottom - current.top).map_err(|_| Error::Geometry)?;
    let expected = PixelRect::from_origin_size([x, y], [width, height]).ok_or(Error::Geometry)?;
    request.begin()?;
    if current != expected {
        window.set_outer_position(PhysicalPosition::new(x, y));
    }
    Ok(Observation {
        expected,
        requires_work_area_fit: request.placement == WindowPlacement::Onscreen,
        deadline: Instant::now() + OBSERVATION_LIMIT,
    })
}
