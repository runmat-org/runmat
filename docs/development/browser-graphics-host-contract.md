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

## Menu keyboard input

The focused app surface can route a menu key through the same input turn as a
pointer gesture. The turn checks the original attachment and its active Figure
before calling the renderer. Camera input and replay do not carry menu keys.
The renderer selects a mnemonic only from rows painted for the current menu
revision. A branch opening or leaf selection can reach the callback queue only
after its frame presents. Changing the scene or losing the surface retires the
previous input receipt.

The selected input wire distinguishes Alt hint changes, mnemonic characters,
accelerator characters and dismissal. The embedding host must listen to its
own focused canvas, ignore composition and repeated strokes, and leave text
input to the focused editor. A pointer-only embedding does not expose keyboard
navigation. This transport does not enable the language constructors or establish
access to screen coordinates for context-menu callback data.

The selected popup owner polls the original opening callback ticket. A pending
ticket keeps its popup pending, and retiring the exact attachment prevents
mounting. The idle caller drains the existing queue before polling; a
foreground caller must leave draining to the admitted execution. The popup is
acknowledged only after its own paint, even if the Figure presented an earlier
sizing pass. Programmatic opening uses the same selected canvas and renderer.
It skips the opening callback and can return an outside-viewport or
no-visible-items result without a paint claim. A bare selected `uifigure`
records its viewport even before controls or a menu bar are attached.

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
and multi-surface selection are not implemented by this service. The surface
receipt does not establish browser compositor timing or callback completion.

The shared app renderer reports measured child bounds in logical pixels. The
selected surface makes a rectangle readable only after it presents the exact
Figure scene at its current viewport. Resize, scale changes, and rebinding
invalidate older rectangles. A grid-managed label reads the same measured
rectangle from `Position`, `InnerPosition`, and `OuterPosition`. Labels
outside a grid use their assigned rectangle. A missing measured rectangle
produces an error.

On a selected Figure host, pass a live Figure, Panel, Tab, ButtonGroup, or
GridLayout to `uilabel`, either positionally or as the `Parent` name-value
argument. Omitting the parent asks the host to mount a new app Figure. Labels
in a ButtonGroup are passive children and do not change its selection.
`Enable` accepts the shared on/off inputs and dims a disabled label in both
native and browser rendering. Runtime returns the on/off state as logical.
These forms use the existing Figure owner in the selected profile.

The shared renderer aligns label text at the top, center, or bottom of
the assigned rectangle. It uses the same italic text layout for painting
and grid fit measurements. Set `FontColor` or `BackgroundColor` with an RGB
row, a supported color name, or a three- or six-digit hex code. Reading an
assigned color returns a double RGB row; `'#F80'` and `'#ff8800'` produce the
same row. Set `BackgroundColor` to `'none'` to make the label transparent.
Reading a transparent background returns `'none'`. If you leave
`FontColor` unset, both the property and the shared native and Browser
painter use the effective RunMat Figure palette. A saved scene keeps
an unset color theme-dependent and retains an assigned RGB color.
Figure scenes with nondefault label text styling use scene version 10;
ordinary controls retain version 9 and restore without the additional
fields. `FontWeight` defaults to `'normal'`. For `'bold'`, the renderer
uses the same heavier glyph fill as plot text, and grid fit measures those
painted bounds. Scenes that use bold label text require version 11.

The live label retains the class and shape of its assigned `Text` value.
The renderer receives plain text: string and character-cell arrays contribute
one line per element in MATLAB linear order, and a categorical vector
contributes its observations in order. Missing string and undefined
categorical elements display as `<missing>` and `<undefined>`. The renderer
does not receive the original object, a dictionary of unused categories, or
any handle authority. Text exceeding the scene's 4,096-byte limit is refused
before changing either the live property or the frame.

`Tooltip` uses the same typed text input and limits as `Text`. A visible
label displays its tooltip under the pointer even when the label is disabled.
The shared overlay emits no callback or input claim for a tooltip. A saved
figure carries only the plain tooltip text, which requires scene version 12
when nonempty. Browser canvas hosts must forward a `mouseLeave` plot event on
pointer exit so the renderer can dismiss the tooltip without another move.

`UserData` starts as an empty double matrix. A live label can keep a MATLAB
value in this property, preserving its type and shape. The originating
Runtime retains it until replacement or deletion. A `UserData`-only update
does not repaint the Figure, and scene snapshots never include the value.

Assign `Parent` on its own to move a live label to its Figure or to
another panel, tab, button group, or grid in that same Figure. The label keeps its
receiver and slot. Assigning its current parent leaves the order and
`Layout` unchanged. Entering a new grid uses that grid's automatic placement
and a new `Layout` object. A precommit refusal leaves the old parent and
`Layout` live. The old grid's options retire when the new parent and scene
commit together. If paint fails after commit, Runtime tries to stage a
repaint of the committed scene through the selected host.

The live `Parent` property and scalar `ancestor` queries follow the same
owned app-control hierarchy. A matching app control or Figure returns its
live receiver; frame slots and numeric handles do not stand in for an app
control. Reading `Children` on a live app container returns its direct
children as graphics handles, with stacking order for ordinary controls
and display order for tabs. Mixed collections keep the concrete handle of
each child. Empty containers return a graphics placeholder array. This does
not change legacy numeric Figure children or `findobj` results. Reordering
through `Children` is not supported. Use `findobj(parent,"Tag","temperature")`
to find a tagged control. Tag matches are case-sensitive and support regular
expressions and combinations with `Type` filters. `Tag` belongs to the live
control; changing it leaves the painted scene unchanged. A search uses each
live Figure or control's tag. Tables, axes and chart handles do not expose
`Tag` through this route. Numeric searches still use the legacy hierarchy.
A typed axes root is still unsupported.

`HandleVisibility` controls whether a live app-control handle appears in
`Children` and `findobj`. Use `"off"` to hide it without hiding the control
itself, or `"callback"` to expose it during a live graphics callback. A
handle you already hold remains usable. `ShowHiddenHandles` on the root
exposes hidden handles during discovery. `findobj` skips a hidden handle
and its subtree. Ordinary `clf` keeps top-level controls marked `"off"`
or `"callback"`; `clf(...,"reset")` clears them too.

`clf(appFigure)` clears app Figure children and keeps the Figure settings.
`clf(appFigure,'reset')` clears all children and resets the settings except
position and identity. The selected host stages the new scene for the next
flush. Numeric and implicit `clf` targets still use the legacy path. See
[MathWorks' clear semantics](https://www.mathworks.com/help/matlab/ref/clf.html).

Stock `uilabel` registration still requires text interpreters, the remaining
appearance and callback properties, and native and Browser acceptance.
Moving a label between separate Figures is outside the current scene
transaction. See the
[R2026a constructor](https://jp.mathworks.com/help/matlab/ref/uilabel.html)
and [R2026a Label properties](https://jp.mathworks.com/help/matlab/ref/matlab.ui.control.label.html).

### Classic radio controls

The selected classic fixture can create a standalone
`uicontrol(parent,"Style","radiobutton")` in an admitted Figure, Panel,
or Tab. It retains the `UIControl` class, the authored type and shape of
`String`, and numeric `Value` endpoints `Min` and `Max`. A cell or
categorical label displays its first element. The shared control painter
draws the radio mark and submits only clipped, enabled clicks. Runtime
switches the numeric endpoint, runs the retained classic `Callback`
with the control receiver (empty event data for function handles), and
waits for the successor frame. Setting `Value` directly does not run
the callback. Use `Callback` to read or change the action. This classic
control does not expose the modern `ValueChangedFcn` alias.

The selected fixture also supports programmatic selection of direct
classic radio children of a ButtonGroup. The first member starts at its
own `Max`. Set another member's `Value` to its `Max` or set the group's
`SelectedObject` to that live member. One Figure update selects the new
member, restores the previous member's own `Min`, and notifies both
members' property waiters. This operation does not fire a callback. An
empty group returns the empty graphics placeholder for `SelectedObject`.

Grouped controls do not accept `Value` or `Callback` in the constructor
for this fixture. They reject clearing the selected member through
`Value`, assigning empty `SelectedObject`, moving classic controls
between parents, and deleting the selected member directly. You can
remove an unselected member or delete the whole group. Check the pinned
MATLAB release for clear and deletion behavior before extending these
forms. The group paints its selection but does not accept gestures yet.
User input needs a group-specific role on the existing callback queue so
`SelectionChangedFcn` receives the group and the exact old and new
members. Stock constructor and Figure replay admission stay closed. See the
[R2026a constructor](https://www.mathworks.com/help/releases/R2026a/matlab/ref/uicontrol.html)
and [UIControl properties](https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.ui.control.uicontrol-properties.html).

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
