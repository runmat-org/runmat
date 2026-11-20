# Native Figure placement

Use `movegui(fig, 'northwest')` to move an open, restored Figure to the
upper-left corner of the usable desktop. Use `movegui(fig)` to bring it
onscreen. The native binding accepts all four call forms:

```matlab
fig = figure;
movegui(fig, 'northwest');
movegui(fig);
movegui('center');
movegui;
```

Pass a compass direction, `center`, `onscreen`, or a finite real
two-element offset vector. In `[120 -40]`, the window's left edge is
120 pixels from the left and its top edge is 40 pixels below the top.
Positive offsets start at the left or bottom; negative offsets start at
the right or top. Without a location, `onscreen` picks the nearest point
at which the whole window fits.

Without a Figure argument, the call uses the ordinary Figure selected by
the current callback or session. Outside a callback it opens a Figure
when none is selected. A callback cannot fall through to another window
after losing its original Figure. RunMat also accepts the numeric handle
that its `figure` and `gcf` return. An explicit handle must refer to a live
ordinary Figure.

## How the host confirms a move

The Runtime presents the selected Figure if the window has not opened or
does not yet show its current scene. It does not flush other Figures or
run callbacks. The OS main thread receives a request for that exact window
and scene. The dispatch check runs under the Figure registry lock; the OS
call runs after releasing it. Closing and recreating a Figure invalidates
the old request, even if both Figures have the same number.

The host observes the outer frame before confirming placement. If it can
also express the observed content rectangle in Figure coordinates, the
Runtime updates that Figure's `Position`. A later explicit `Position`
write supersedes the observation. Cancellation before dispatch prevents
the move. If cancellation or host loss happens after dispatch, the
error can report that the move may already have taken effect.

## Platform behavior and remaining checks

Windows uses the selected monitor's work area and converts the nominal
96-per-inch offsets at the window's scale. The host records the observed
Win32 outer rectangle. It supplies `Position` readback only when the
window, its current monitor and the primary monitor use the same scale.
Verify invisible frame borders and secondary monitors in the live Win32
witness before closing this check.

On macOS, the window's own screen supplies the visible frame, which excludes
the Dock and menu bar. The host converts the offsets to 72-per-inch AppKit
points, independent of backing scale. It records the observed outer frame
and converts the content rectangle back to Figure coordinates. Live
acceptance must cover a secondary display and compositor rounding.

X11 places the window in physical pixels. With one monitor, the host
intersects it with the current desktop work area. With multiple monitors,
it applies only panel edge reservations that intersect the selected monitor.
If the window manager reports a desktop-wide reservation without its edges,
the host cannot assign it to a particular monitor. It watches for the
requested outer frame for up to 750 ms so the window manager can process
the change. A redirected or ignored move cannot produce a success receipt.

The current implementation moves visible, restored windows without
resizing, activating or raising them. It refuses hidden, minimized,
maximized and full-screen windows, and windows outside the active
macOS Space or X11 desktop. The browser, a headless session and Wayland
cannot place a top-level window through this host. MATLAB documents a
different behavior for maximized windows, including the `onscreen` case.
That behavior, oversized windows that cannot fit, mixed-DPI Windows
readback, and live macOS and Windows acceptance remain open.

See the [MATLAB R2026a reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/movegui.html),
[Win32 work area](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getmonitorinfow)
and [bounds](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getwindowrect),
[AppKit visible frame](https://developer.apple.com/documentation/appkit/nsscreen/visibleframe),
and [X11 edge reservations](https://specifications.freedesktop.org/wm/latest/ar01s05.html).
