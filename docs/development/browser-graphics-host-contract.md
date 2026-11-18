# Exact browser surface presentation prerequisite

An explicitly selected same-worker host can capture a
`WebSurfacePresentationPort` for an already installed WebRenderer surface and
its original Runtime. This Rust-only port is a prerequisite for a browser
Runtime graphics service; it does not install that service or enable Figure
property mutation in ordinary Wasm sessions.

The surface map owns lifetime and binding-issuance tokens. The port keeps weak
tokens, the exact Figure receiver and immutable Runtime identity. Capture requires
an already bound typed Figure. Destroying/replacing the surface or rebinding it
invalidates the old attachment, including a Figure A-to-B-to-A transition. The existing
plot domain remains SharedGlobalRegistry. The port does not claim a private
session registry, cross-worker authority or callback authority.

`admit_scene_update` validates the original Runtime, surface lifetime, current
Figure target and exact receiver/scene lease without rendering. The later
`present_scene_update` independently checks the resulting exact scene and
returns its lazy owning operation. Its first poll renders that retained Figure
directly. It never rebinds a numeric target or
refreshes a newer registry scene. Both methods require unrestricted workspace:
the current WebRenderer's clone, preparation and GPU work do not have a complete
finite admission contract. No caller receives a larger resource grant.

The operation owns validation, dispatch, abandonment and receipt disposition.
Abandonment before its first poll drops the queued scene and leaves NotPublished.
Port retirement prevents queued operations from starting. The selected
presentation path returns a receipt only after the existing
WebRenderer reports actual surface presentation. Hidden scenes clear through
the same real renderer and return NoFigure. Callbacks remain Deferred. This is
surface submission/presentation evidence, not browser compositor scanout or
callback execution. The WebRenderer's additive receipt distinguishes Presented
from acquisition timeout. Existing unit-returning renderer APIs preserve their
legacy timeout behavior; their success must not be used as an exact receipt.

Pre-dispatch errors carry NotPublished. Renderer failure or timeout carries
Indeterminate because staging can survive for a later redraw. A successful
render followed by cancellation or scene retirement carries Published on its
error. The numeric cache is invalidated on renderer entry so a later legacy
draw cannot trust a previous cached revision after selected preparation.

## Remaining session and application integration

A real browser RuntimeGraphicsPresentationService must retain these ports in
the selected session host, preflight property proposals and invoke presentation
only from a lazy flush operation's first poll. Its operation must use the
existing atomic abandon/disposition and cancellation completion contract. Host
replacement, session close, surface destruction and pending acknowledgement
loss must retire the exact outstanding work. Drawnow rate/busy behavior and the
actual callback queue still need their existing owner; this prerequisite
certifies neither. No service is silently attached to a Wasm session.

Desktop's browser client currently sends numeric canvas operations through
`enqueuePlotCommand`; its canvas adapter calls `presentFigureOnSurface`.
Figure events, touched handles, exported scenes and ordinary worker RPC success
do not establish an exact frame receipt. A callback from suspended execution
cannot wait on an execution queue that the same execution holds. Desktop and
Website must coordinate the selected out-of-queue request/ack path before
installing the service.

For a same-worker renderer, dispatch can use the retained port and actual
WebRenderReceipt. For a separate view worker, an immutable scene transfer needs
an exact originating run/session, selected domain, receiver/scene correlation,
bounded transfer and selected surface lifetime. The host must acknowledge only
the matching view-side renderer's real presentation, preserve stale/replaced
surface refusal, and propagate cancellation/late response disposition. The
current export/import API and numeric IDs do not issue that authority.

## Qualification

The focused synthetic lifetime fixture checks original versus foreign Runtime,
replacement with the same numeric surface ID, weak retirement and cancellation.
It creates no GPU renderer and is not a browser presentation proof.

Run the normal Runtime/Plot/Wasm compile gates, then an actual browser renderer
fixture covering selected preflight, exact scene mutation, target rebinding,
surface destruction/replacement, acquisition timeout, real present and hidden
clear. Verify the ordinary unit-returning APIs keep their behavior. After a
selected host service and out-of-queue path exist, replay Figure Name mutation
and drawnow through that actual session. Until then the Runtime host gate
continues to refuse the missing service.
