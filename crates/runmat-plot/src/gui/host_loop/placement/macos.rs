//! Position the exact winit-owned window using AppKit screen coordinates.

use super::{NativePlacementError, NativePlacementReceipt, PlacementRequest, Window};
use crate::presentation::window_placement::AppKitFrame;
use objc2_app_kit::{NSView, NSWindow, NSWindowStyleMask};
use objc2_foundation::{MainThreadMarker, NSPoint, NSRect};
use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};

fn frame(rect: NSRect) -> AppKitFrame {
    AppKitFrame {
        origin: [rect.origin.x, rect.origin.y],
        size: [rect.size.width, rect.size.height],
    }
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
    // SAFETY: the exact retained window is only accessed on the AppKit thread.
    let is_active = unsafe { native.isOnActiveSpace() };
    if !native.isVisible()
        || !is_active
        || native.isMiniaturized()
        || native.isZoomed()
        || native.styleMask().contains(NSWindowStyleMask::FullScreen)
    {
        return Err(NativePlacementError::WindowState);
    }
    let screen = native.screen().ok_or(NativePlacementError::Geometry)?;
    let before = frame(native.frame());
    let origin = before
        .placed_origin(frame(screen.visibleFrame()), request.placement)
        .map_err(|_| NativePlacementError::Geometry)?;
    let still_owned = || {
        view.window()
            .is_some_and(|selected| std::ptr::eq::<NSWindow>(&*selected, &*native))
    };
    if !still_owned() {
        return Err(NativePlacementError::Closed);
    }
    request.begin()?;
    if !before.observes(origin, before.size) {
        // SAFETY: this origin was checked in AppKit screen points immediately
        // above. The retained window still belongs to the pinned view, and
        // the original invocation has won position-only dispatch.
        unsafe { native.setFrameOrigin(NSPoint::new(origin[0], origin[1])) };
    }
    let actual = native.frame();
    let observed = frame(actual);
    if !still_owned() || !observed.observes(origin, before.size) {
        return Err(NativePlacementError::Unconfirmed);
    }
    let content_pixels = frame(native.contentRectForFrameRect(actual))
        .figure_content_pixels()
        .ok_or(NativePlacementError::Unconfirmed)?;
    if !still_owned() || !frame(native.frame()).observes(observed.origin, observed.size) {
        return Err(NativePlacementError::Unconfirmed);
    }
    Ok(NativePlacementReceipt::AppKit {
        origin: observed.origin,
        size: observed.size,
        content_pixels,
    })
}
