//! Usable display geometry selected by the actual AppKit window.

use super::{
    AppKitMonitorWorkArea, AppKitScreenRect, AppKitWindowMode, NativeMonitorWorkArea,
    WindowGeometryError,
};
use objc2::{rc::Retained, ClassType};
use objc2_app_kit::{NSView, NSWindow, NSWindowStyleMask};
use objc2_foundation::{ns_string, MainThreadMarker, NSNumber, NSRect};
use winit::{
    raw_window_handle::{HasWindowHandle, RawWindowHandle},
    window::Window,
};

pub(super) fn observe(
    window: &Window,
) -> Result<(AppKitWindowMode, Option<NativeMonitorWorkArea>), WindowGeometryError> {
    let (mode, area) = with_window(window, window_screen)??;
    Ok((mode, area.map(NativeMonitorWorkArea::AppKit)))
}

pub(in crate::gui::frame_command) fn with_window<T>(
    window: &Window,
    operation: impl FnOnce(&NSWindow) -> T,
) -> Result<T, WindowGeometryError> {
    let _main = MainThreadMarker::new().ok_or_else(|| {
        WindowGeometryError::Unsupported(
            "AppKit window observation requires the main thread".into(),
        )
    })?;
    let handle = window
        .window_handle()
        .map_err(|error| WindowGeometryError::Unsupported(error.to_string()))?;
    let RawWindowHandle::AppKit(raw) = handle.as_raw() else {
        return Err(WindowGeometryError::Unsupported(
            "the native window has no AppKit view".into(),
        ));
    };
    // SAFETY: HasWindowHandle supplies a live NSView for this Window's
    // borrowed handle. AppKit access is fenced to the OS main thread above.
    let view: Retained<NSView> = unsafe { Retained::retain(raw.ns_view.cast::<NSView>().as_ptr()) }
        .ok_or(WindowGeometryError::WindowClosed)?;
    objc2::rc::autoreleasepool(|_| {
        let window = view.window().ok_or(WindowGeometryError::WindowClosed)?;
        Ok(operation(&window))
    })
}

pub(in crate::gui::frame_command) fn window_screen(
    window: &NSWindow,
) -> Result<(AppKitWindowMode, Option<AppKitMonitorWorkArea>), WindowGeometryError> {
    // Winit's is_maximized can temporarily change the style mask on
    // nonresizable windows. Keep this observation entirely read-only.
    let mode = if window.styleMask().contains(NSWindowStyleMask::FullScreen) {
        AppKitWindowMode::Fullscreen
    } else if window.isZoomed() {
        AppKitWindowMode::Zoomed
    } else {
        AppKitWindowMode::Normal
    };
    let Some(screen) = window.screen() else {
        // AppKit reports nil when the real window is offscreen. Do not
        // substitute the primary screen or the entire desktop.
        return Ok((mode, None));
    };
    let description = screen.deviceDescription();
    let number = description
        .get(ns_string!("NSScreenNumber"))
        .ok_or(WindowGeometryError::Unstable)?;
    let mut class = number.class();
    while !std::ptr::eq(class, NSNumber::class()) {
        class = class.superclass().ok_or(WindowGeometryError::Unstable)?;
    }
    // SAFETY: The object is retained by the live dictionary, and its
    // Objective-C class was checked as NSNumber before the cast.
    let number: &NSNumber = unsafe { &*(std::ptr::from_ref(number).cast::<NSNumber>()) };
    let frame = window.frame();
    let area = validate(AppKitMonitorWorkArea {
        display_id: number.unsignedIntValue(),
        screen: project(screen.frame()),
        // The visible frame is dynamic (Dock, menu bar and camera
        // housing). Read it from this NSScreen on each observation.
        usable: project(screen.visibleFrame()),
        window_frame: project(frame),
        window_content: project(window.contentRectForFrameRect(frame)),
        screen_backing_scale: screen.backingScaleFactor(),
        window_backing_scale: window.backingScaleFactor(),
        window_mode: mode,
    })?;
    Ok((mode, Some(area)))
}

fn project(rect: NSRect) -> AppKitScreenRect {
    AppKitScreenRect {
        origin: [rect.origin.x, rect.origin.y],
        size: [rect.size.width, rect.size.height],
    }
}

fn validate(area: AppKitMonitorWorkArea) -> Result<AppKitMonitorWorkArea, WindowGeometryError> {
    let rectangles = [
        area.screen,
        area.usable,
        area.window_frame,
        area.window_content,
    ];
    if area.display_id == 0
        || [area.screen_backing_scale, area.window_backing_scale]
            .into_iter()
            .any(|scale| !scale.is_finite() || scale <= 0.0)
        || rectangles.into_iter().any(|rect| {
            (0..2).any(|axis| {
                !rect.origin[axis].is_finite()
                    || !rect.size[axis].is_finite()
                    || rect.size[axis] <= 0.0
                    || !(rect.origin[axis] + rect.size[axis]).is_finite()
            })
        })
        || (0..2).any(|axis| {
            area.usable.origin[axis] < area.screen.origin[axis]
                || area.usable.origin[axis] + area.usable.size[axis]
                    > area.screen.origin[axis] + area.screen.size[axis]
        })
    {
        return Err(WindowGeometryError::Unstable);
    }
    Ok(area)
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_foundation::{NSPoint, NSSize};

    #[test]
    fn appkit_work_area_keeps_signed_points_and_distinct_backing_scales() {
        let rect = |x, y, width, height| {
            project(NSRect::new(NSPoint::new(x, y), NSSize::new(width, height)))
        };
        let area = AppKitMonitorWorkArea {
            display_id: 2,
            screen: rect(-1280.5, -220.0, 1280.5, 900.0),
            usable: rect(-1250.5, -190.0, 1250.5, 842.0),
            window_frame: rect(-1000.5, -130.0, 800.0, 610.0),
            window_content: rect(-1000.5, -130.0, 800.0, 580.0),
            screen_backing_scale: 1.0,
            window_backing_scale: 2.0,
            window_mode: AppKitWindowMode::Zoomed,
        };
        assert_eq!(validate(area).unwrap(), area);
        assert_eq!(
            validate(AppKitMonitorWorkArea {
                window_mode: AppKitWindowMode::Fullscreen,
                ..area
            })
            .unwrap()
            .window_mode,
            AppKitWindowMode::Fullscreen
        );
        assert!(matches!(
            validate(AppKitMonitorWorkArea {
                usable: rect(0.0, 0.0, 1280.0, 900.0),
                ..area
            }),
            Err(WindowGeometryError::Unstable)
        ));
    }
}
