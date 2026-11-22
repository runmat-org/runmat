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

Windows uses the selected monitor's work area and its window's effective
DPI to apply nominal 96-per-inch offsets. The owner thread samples the
native outer rectangle and client area in the same per-monitor-aware
desktop coordinate space. It confirms the requested origin only after
those bounds and DPI agree across two host turns, within 750 ms. At
unchanged DPI, both sizes must stay the same. If Windows changes the
DPI during the move, Winit can rescale the physical client area and
reapply different window borders; the host verifies the original
logical client size instead. If Windows moves the window somewhere
else, the request remains unconfirmed and the host does not move it again.

The receipt supplies Figure `Position` only when the observed monitor
and primary monitor use the same scale. The OS outer rectangle can be
confirmed without that conversion. Live Win32 acceptance still needs
secondary monitors with unequal DPI, work-area edge and invisible-border
checks, and verification of the primary-relative coordinate conversion.

A maximized Win32 window accepts `onscreen` or the omitted location. The
host fits the complete outer frame, including invisible borders, into the
same monitor's work area. It reserves one nominal 96-DPI pixel at the left
and top, rounding each up to a physical pixel. It submits one frame without
requesting a restore or a change in activation or Z order. Success requires
the exact fitted outer frame, original monitor, DPI and work area to agree
across two host turns. If Windows redirects or ignores that frame, the
move remains unconfirmed. A confirmed frame does not promise whether
Windows retains the maximized state.

To qualify these host changes through the language, first pair them with
the existing `movegui` dispatch candidate in an isolated build. On a
Windows qualification desktop, maximize the selected Figure without
entering fullscreen. Call `movegui(fig, 'onscreen')` and repeat with
`movegui(fig)`. Compare the
observed outer frame with its monitor's work area and check both clearances.
Repeat on a nonprimary monitor with a different DPI; the move can be
confirmed without changing the language `Position` when its coordinate
conversion is unavailable. Confirm that an ordinary restored window keeps
its size and that fullscreen or maximized named/vector moves stay gated.

On macOS, the window's own screen supplies the visible frame, which excludes
the Dock and menu bar. The host converts the offsets to 72-per-inch AppKit
points, independent of backing scale. It records the observed outer frame
and converts the content rectangle back to Figure coordinates.

When an AppKit window is zoomed, `onscreen` (including the omitted location)
fits the largest part of its current size in that same screen's visible
frame with at least one AppKit point of clearance at the top and left. It
keeps the nearest position that fits. The host submits the whole frame
to the same window in one call, then checks the observed frame and content
before returning a receipt. It does not request a separate restore or
promise a resulting zoom state. MATLAB R2026a specifies the visible
top-left corner but does not specify the gap in pixels or the resulting
zoom state.

Live macOS acceptance must distinguish zoom from fullscreen: zoom the
selected window without entering a fullscreen Space, call
`movegui(fig, 'onscreen')`, and compare the observed frame against that
screen's visible frame. Check both clearances, the fitted size, and the
Figure's observed content `Position`. Repeat on a secondary display and
record any compositor rounding. A fullscreen window must refuse without
moving, even if its bounds resemble a zoomed frame.

X11 places the window in physical pixels. With one monitor, the host
intersects it with the current desktop work area. With multiple monitors,
it applies only panel edge reservations that intersect the selected monitor.
If the window manager reports a desktop-wide reservation without its edges,
the host cannot assign it to a particular monitor. It watches for the
requested outer frame for up to 750 ms so the window manager can process
the change. Before acknowledging an `onscreen` move, it rechecks the window,
active desktop, and whole-frame fit in the current usable area. It does not
resubmit a move if a panel reservation changes during the request. A
redirected or ignored move cannot produce a success receipt.

The hosts move visible, restored windows without requesting a resize,
activating them or raising them. For `onscreen`, they confirm that the
observed whole frame still fits the selected window's current usable area.
If a reservation changes and the frame no longer fits, the host does not
confirm or repeat the move. Named and vector moves keep their requested
geometry rules. The hosts refuse hidden, minimized or
fullscreen windows and windows outside the active macOS Space or X11
desktop. AppKit and Win32 implement zoomed `onscreen`. X11 `onscreen`
and other maximized calls remain gated. The
MATLAB description does not specify how named and numeric locations
combine with taskbar-relative displacement. Check MATLAB R2026a with
named, vector and `onscreen` requests, including final `WindowState`,
before implementing those transitions. The browser, a headless session
and Wayland cannot place a top-level window through this host. Oversized
restored windows that cannot fit, mixed-DPI Windows readback, explicit
`uifigure` placement on the installed hosts, and live macOS and Windows
acceptance remain open.

See the [MATLAB R2026a reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/movegui.html),
[Win32 work area](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getmonitorinfow)
and [bounds](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getwindowrect),
[Win32 DPI changes](https://learn.microsoft.com/en-us/windows/win32/hidpi/wm-dpichanged),
[AppKit visible frame](https://developer.apple.com/documentation/appkit/nsscreen/visibleframe),
and [X11 edge reservations](https://specifications.freedesktop.org/wm/latest/ar01s05.html).
