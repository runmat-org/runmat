# Native Figure placement

The Windows, macOS and X11 graphics hosts share one Figure placement command.
Runtime first presents the exact selected Figure if its native window has
not opened or its current scene has not reached that window. This does not
flush other Figures or run callbacks. Runtime then captures the host's
window lease and queues a bounded request on the OS main thread. The host
checks that the same window still presents that scene. Runtime admits
dispatch while holding the scene registry lock, then releases the lock
before the OS call. The host reads the actual outer bounds before returning
a receipt. On X11 the main loop observes the window over subsequent ticks,
without blocking the window manager's configuration events. The MATLAB-syntax
builtin is not registered.

The staged `RuntimeContext::place_native_figure_call` entry uses the session's
selected graphics service. Pass an explicit live Figure, or omit the Figure
to use an ordinary callback Figure or the current ordinary Figure. A retired
callback cannot redirect a move to another Figure. Outside a callback, if
there is no current ordinary Figure, Runtime presents a provisional Figure.
It selects that Figure after the native host confirms placement. If the
request fails, Runtime closes that candidate and keeps the previous
selection. Pass a compass name, `center`, `onscreen`, or a finite real
two-element offset vector. Omit the location to keep the Figure onscreen.

RunMat's `figure` and `gcf` currently return double coordinates. The staged bridge accepts that representation for an ordinary Figure, resolves it once to its current live receiver, and still requires the selected graphics host to own that receiver's open window. It does not open a missing Figure or treat its coordinate as a window lease. Closing and recreating the Figure invalidates any pending request, even when the number is reused. MATLAB documents an explicit Figure object; this bridge handles RunMat's representation.

The Windows adapter uses the nearest monitor's working area and the window's scale for offsets. It returns the observed Win32 outer rectangle. The macOS adapter uses the work area from the selected NSWindow's own NSScreen, which excludes the Dock and menu bar. It converts MATLAB's nominal 96-per-inch offsets to AppKit points at 72 per inch, independent of the display's backing scale. The receipt reports the observed bottom-left origin and outer size in AppKit screen points.

Placement does not request a resize, activation, or Z-order change. The
adapters refuse hidden, minimized, and maximized windows. AppKit also
refuses full-screen windows, windows outside the active Space, and windows
without an associated screen. X11 refuses full-screen windows and windows
on another virtual desktop. The OS thread checks the original cancellation
token before submitting a move. Cancellation after a submission can leave
the effect uncertain.

Before exposing `movegui`, qualify opening and moving Figures on both hosts,
with multiple display scales and an off-center secondary monitor. Check
Windows invisible resize borders and AppKit rounding of fractional origins.
Both adapters check the observed position and size before confirming a move.
The placement receipt includes the window's content rectangle when it can
be expressed in the Figure's nominal pixels relative to the primary display.
The Runtime uses that observation for `Position` on the same selected Figure;
a later explicit `Position` write supersedes it. AppKit converts the native
content rect from screen points. The Windows adapter currently reports
content pixels only when the selected and primary displays share the same
effective DPI. Mixed-DPI Position behavior, oversized and maximized
windows, and app callbacks without an ordinary Figure still need work.

The staged X11 adapter borrows Winit's display and window handles. For a
single monitor it intersects that monitor with the current EWMH desktop
work area. For multiple monitors it applies the active panels'
[edge reservations](https://specifications.freedesktop.org/wm/latest/ar01s05.html)
to the sides of the selected monitor they intersect. It refuses to assign a
desktop-wide reservation to an arbitrary monitor when the window manager
reports no struts. Offsets and the content rectangle use actual X11 pixels.
The event loop waits up to 750 ms for the exact requested outer rectangle.
It cannot confirm a move redirected or ignored by the window manager.
Qualify the adapter on a real EWMH window manager, including decorations,
secondary monitors and a refused move, before enabling the builtin.
Wayland and the browser do not expose absolute top-level placement.

References: [MATLAB R2026a `movegui`](https://www.mathworks.com/help/releases/R2026a/matlab/ref/movegui.html); [Win32 working bounds](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getmonitorinfow), [position changes](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwindowpos), and [window bounds](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getwindowrect); [AppKit work area](https://developer.apple.com/documentation/appkit/nsscreen/visibleframe), [frame origin](https://developer.apple.com/documentation/appkit/nswindow/setframeorigin(_:)), and [coordinate units](https://developer.apple.com/library/archive/documentation/Cocoa/Conceptual/CocoaDrawingGuide/Transforms/Transforms.html).
