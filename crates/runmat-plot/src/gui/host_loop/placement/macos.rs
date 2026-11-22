//! Position the exact winit-owned window using AppKit screen coordinates.

use super::{NativePlacementError, NativePlacementReceipt, PlacementRequest, Window};
use crate::presentation::window_placement::AppKitFrame;
use crate::presentation::WindowPlacement;
use objc2_app_kit::{NSView, NSWindow, NSWindowStyleMask};
use objc2_foundation::{MainThreadMarker, NSPoint, NSRect, NSSize};
use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};

fn frame(rect: NSRect) -> AppKitFrame {
    AppKitFrame {
        origin: [rect.origin.x, rect.origin.y],
        size: [rect.size.width, rect.size.height],
    }
}

fn is_placeable(native: &NSWindow) -> bool {
    // SAFETY: all callers hold the live window on the AppKit owner thread.
    let is_active = unsafe { native.isOnActiveSpace() };
    native.isVisible()
        && is_active
        && !native.isMiniaturized()
        && !native.styleMask().contains(NSWindowStyleMask::FullScreen)
}

pub(super) fn place_window(
    window: &Window,
    request: &PlacementRequest,
) -> Result<NativePlacementReceipt, NativePlacementError> {
    let _main = MainThreadMarker::new().ok_or(NativePlacementError::Unsupported)?;
    let handle = window
        .window_handle()
        .map_err(|_| NativePlacementError::Unsupported)?;
    let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
        return Err(NativePlacementError::Unsupported);
    };
    // SAFETY: winit's borrowed AppKit handle identifies its live NSView.
    // Retain its NSWindow on the main thread; no Objective-C reference crosses
    // the placement queue or survives the live winit handle.
    let view = unsafe { appkit.ns_view.cast::<NSView>().as_ref() };
    let native = view.window().ok_or(NativePlacementError::Closed)?;
    if !is_placeable(&native) || window.fullscreen().is_some() {
        return Err(NativePlacementError::WindowState);
    }
    let screen = native.screen().ok_or(NativePlacementError::Geometry)?;
    let area = frame(screen.visibleFrame());
    let before = frame(native.frame());
    let zoomed = native.isZoomed();
    let expected = if zoomed {
        if request.placement != WindowPlacement::Onscreen {
            return Err(NativePlacementError::WindowState);
        }
        before
            .maximized_onscreen(area)
            .map_err(|_| NativePlacementError::Geometry)?
    } else {
        AppKitFrame {
            origin: before
                .placed_origin(area, request.placement)
                .map_err(|_| NativePlacementError::Geometry)?,
            size: before.size,
        }
    };
    let still_owned = || {
        view.window()
            .is_some_and(|selected| std::ptr::eq::<NSWindow>(&*selected, &*native))
    };
    let same_work_area = || {
        native.screen().is_some_and(|selected| {
            std::ptr::eq(&*selected, &*screen) && frame(selected.visibleFrame()) == area
        })
    };
    let fits_onscreen = |observed: AppKitFrame| {
        request.placement != WindowPlacement::Onscreen
            || native
                .screen()
                .is_some_and(|selected| observed.fits_onscreen(frame(selected.visibleFrame())))
    };
    let active = || is_placeable(&native) && window.fullscreen().is_none();
    if !still_owned() {
        return Err(NativePlacementError::Closed);
    }
    if !active() || native.isZoomed() != zoomed {
        return Err(NativePlacementError::WindowState);
    }
    if !same_work_area() || !frame(native.frame()).observes(before.origin, before.size) {
        return Err(NativePlacementError::Geometry);
    }
    request.begin()?;
    if !before.observes(expected.origin, expected.size) {
        let [x, y] = expected.origin;
        let origin = NSPoint::new(x, y);
        if zoomed {
            let [width, height] = expected.size;
            // AppKit owns the zoom state. Request one complete frame, with
            // no separate zoom/restore, activation or animated transition.
            native.setFrame_display(NSRect::new(origin, NSSize::new(width, height)), true);
        } else {
            // SAFETY: this checked origin belongs to the still-selected
            // NSWindow and the original invocation won position-only dispatch.
            unsafe { native.setFrameOrigin(origin) };
        }
    }
    let actual = native.frame();
    let observed = frame(actual);
    if request.stopped() {
        return Err(NativePlacementError::Closed);
    }
    if !still_owned()
        || !active()
        || (zoomed && !same_work_area())
        || !observed.observes(expected.origin, expected.size)
        || !fits_onscreen(observed)
    {
        return Err(NativePlacementError::Unconfirmed);
    }
    let content_pixels = frame(native.contentRectForFrameRect(actual))
        .figure_content_pixels()
        .ok_or(NativePlacementError::Unconfirmed)?;
    if request.stopped() {
        return Err(NativePlacementError::Closed);
    }
    if !still_owned() || !active() || (zoomed && !same_work_area()) {
        return Err(NativePlacementError::Unconfirmed);
    }
    let final_frame = frame(native.frame());
    if !final_frame.observes(observed.origin, observed.size) || !fits_onscreen(final_frame) {
        return Err(NativePlacementError::Unconfirmed);
    }
    Ok(NativePlacementReceipt::AppKit {
        origin: observed.origin,
        size: observed.size,
        content_pixels,
    })
}
