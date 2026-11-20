# Exact browser surface presentation prerequisite

An explicitly selected same-worker host can capture a
`WebSurfacePresentationPort` for an already installed WebRenderer surface and
its original Runtime. Core can install the same-worker WebGraphicsAttachment
only through explicit host selection. Ordinary Wasm sessions still have no
default presentation service.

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

## Explicit same-worker installation

The Wasm session's idle-only `attachGraphicsSurface(surfaceId)` calls Core's
staged attachment owner. A real surface must already be bound to an existing
typed Figure in the same worker. The supplied number chooses that installed
host surface; it does not bind a Figure or issue a receiver. Core captures the
exact port, creates its ordinary selected callback queue, stages retained
properties and publishes both ports together. Failure closes only the fresh
queue/attachment. Successful replacement retires the previous service and queue.
The configured scene-retention and callback capacities keep their existing owners.

`WebGraphicsAttachment` stores the exact port and weak callback queue, without a
long-lived Runtime/session reference. Context-aware flush preparation validates
the actual invocation before allocating a box or snapshot. Existing providers
default to their original flush behavior through this additive method. Bare
legacy Web flush returns a zero-sized refusal operation; it cannot silently
allocate an unadmitted real operation. Core's host flush uses its canonical
prepared poll/drop scope around the provider's existing box, without a second
box allocation. Property presentation uses the active selected invocation,
fenced by its original Runtime identity and actual surface/binding issuance.

Immediate flush captures only the selected Figure's actual bounded scene.
Frame disposition comes from its owning operation, including Published for a
real hidden clear. Process requests invoke the existing callback queue and
report Processed only after its drain completes; Defer requests leave it alone.
Busy Immediate flush and unsupported rate modes refuse. Limit-rate/update timing
and multi-surface selection are not implemented by this service. No canvas
receipt establishes title/layout, browser compositor or callback completion.

`detachGraphicsSurface()` retires the exact service/queue. Publishing the detached
service snapshot requires the unbounded host policy; retirement still happens
if that later replacement is refused. Normal Core shutdown/drop, Wasm disposal
and reset retire the attachment through existing hooks. Reset creates a new
Runtime and clears Figure state; it deliberately requires a fresh explicit
selection instead of rebinding an old numeric surface. The application retains
its own canvas lifetime. Attachment retirement does not claim to destroy it.

## Remaining application integration

The SDK session exposes explicit `attachGraphicsSurface(surfaceId)` and
`detachGraphicsSurface()` passthroughs. A same-worker host creates a surface,
binds it to the existing Figure, then attaches that surface to the session.
Initialization does not attach a surface. The SDK forwards missing-export,
unbound-surface, in-flight and retired-surface errors from the existing owner.
These methods do not create a worker RPC or select the normal Desktop presenter.
Figure property operations can use the selected same-worker service, and an
explicit Immediate drawnow can flush staged plots/callbacks. Wasm execute does
not yet call Core's host flush automatically at completion; its cancellation
and prefix-publication semantics need review before adding that hook. A normal
browser replay with no selected surface still reports the missing service.

Desktop's browser client currently sends numeric canvas operations through
`enqueuePlotCommand`; its canvas adapter calls `presentFigureOnSurface`.
Figure events, touched handles, exported scenes and ordinary worker RPC success
do not establish an exact frame receipt. A callback from suspended execution
cannot wait on an execution queue that the same execution holds. Desktop and
Website must coordinate their selected out-of-queue request/ack and surface
selection path before enabling it in the application.

For a same-worker renderer, dispatch can use the retained port and actual
WebRenderReceipt. For a separate view worker, an immutable scene transfer needs
an exact originating run/session, selected domain, receiver/scene correlation,
bounded transfer and selected surface lifetime. The host must acknowledge only
the matching view-side renderer's real presentation, preserve stale/replaced
surface refusal, and propagate cancellation/late response disposition. The
current export/import API and numeric IDs do not issue that authority.

### App table font families

The native and browser overlays resolve a table Style's `FontName` against the
font registry of the rendering context. The overlay provides `proportional`
and `monospace` and can use named families a host has already installed in
that context. An unavailable name uses the configured proportional family.
An empty name adds no override. Style readback retains the requested name;
scene replay resolves it against the replaying renderer's registry.

The current product contexts do not discover system fonts. Matching
[MATLAB's system-family selection](https://www.mathworks.com/help/matlab/ref/matlab.ui.style.style-properties.html)
across native and browser hosts requires a host-owned way to supply those
families. A Style name does not request a file read, download or font
registration. The table Style language APIs remain staged.

### App table status icons

The shared painter draws `question`, `info`, `success`, `warning` and `error`
as fixed RunMat status marks. An empty Icon adds no override; explicit
`none` clears an earlier icon. `left` and `right` place the mark beside
the visible text; margin placements keep it at the cell margin and reserve
room for it. `center` paints the mark behind the text. If no alignment is
specified, RunMat places the mark to the left of the text. The exact MATLAB
default placement still needs a pinned comparison.

The staged selected-table route accepts a dense grayscale matrix or a
three-plane RGB array up to 128 × 128 pixels. It accepts `uint8` and
`uint16`, and finite `single` and `double` values within [0, 1].
Grayscale also accepts `int16`. Readback retains the authored array; the
table scene receives only interleaved RGBA8 pixels after the original
invocation's allocation-policy check. Finite-managed table updates, GPU
arrays, and other image classes remain unavailable.

For a [documented Icon filename](https://www.mathworks.com/help/matlab/ref/matlab.ui.style.style-properties.html),
the staged route accepts PNG, JPEG, or the first GIF image. A bare name searches
the selected working directory and then the session search path. An explicit
workspace path is read directly through the same provider. Files must match
their extension, fit within 256 KiB, and decode to at most 128 × 128 pixels.
The provider must support a bounded opened read; a missing capability or
denied read cannot trigger a host-path fallback. No URL is fetched. The
Style retains the filename for readback and the scene retains decoded pixels.

SVG, `Interpreter="html"`, and file icons on providers without bounded
opened reads remain unavailable. The Style language route remains gated.

The renderer can paint prepared RGBA8 pixels up to 128 × 128. It allocates
one texture per retained image in the selected overlay texture manager.
Removing the image or replacing the context releases that lease. Figure
scene version 18 records the pixels so replay can upload them in its own
context. If a context cannot fit an image, replay omits its mark and reserved
space. Texture IDs and filesystem permissions are not part of the scene.

## Qualification

The focused synthetic lifetime fixture checks original versus foreign Runtime,
replacement with the same numeric surface ID, weak retirement and cancellation.
It creates no GPU renderer and is not a browser presentation proof.

The existing Wasm `app_axes_keep_their_class_parent_and_plot_policy_in_a_browser_session`
fixture now creates a real canvas surface, refuses attachment before binding,
and explicitly binds/attaches the originating UI Figure before its parent `Name`
mutation. It preserves the existing axes, replacement and close assertions and
executes visible presentation with `drawnow nocallbacks`. After detaching the
language session owner, it selects the same real surface through a separate
fixture-owned `WebGraphicsAttachment` to observe an actual `Presented` receipt,
`Published` disposition and rendered pixels. This second observation uses the
existing selected service and snapshot owner; it constructs no synthetic scene
or acknowledgement and leaves callbacks deferred. The fixture then retires that
owner and explicitly restores the session attachment for the original close
checks. A canvas-compatible WebGPU adapter is required; absence fails this
acceptance case rather than skipping its presentation assertions.

Coordinator qualification commands (not run in this source lane):

```sh
# From crates/runmat-wasm; use the product Chrome wrapper/driver environment.
wasm-pack test --chrome --headless . --features occt-wasm-host --test symptom_browser_regressions app_axes_keep_their_class_parent_and_plot_policy_in_a_browser_session
# From bindings/ts; this checks passthrough behavior with a synthetic module.
npm test -- src/index.spec.ts -t 'selects graphics only by explicit session attachment'
```

The Wasm fixture runs the browser renderer in the same JavaScript realm. It
does not prove an application Worker-to-Window or view-worker queue bridge.
The SDK unit fixture proves forwarding and refusals, not GPU presentation.

Run the normal Runtime/Plot/Wasm compile gates, then an actual browser renderer
fixture covering selected preflight, exact scene mutation, target rebinding,
surface destruction/replacement, acquisition timeout, real present and hidden
clear. Verify the ordinary unit-returning APIs keep their behavior. Replay the
explicit same-worker setup, Figure Name mutation and Immediate drawnow through
that actual session. Separately qualify the application's future out-of-queue
path. Without explicit selection the Runtime host gate still refuses the
missing service.
