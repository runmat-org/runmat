# Read a group in the selected Property Inspector

The [MATLAB R2026a reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/propertyinspector.html)
specifies that a vector of graphics objects displays their common properties.
The Runtime host binding accepts a nonempty slice of exact Figure and Axes
receivers. It admits each receiver through the owning Figure's existing
native or Web presentation port. A numeric Figure or axes coordinate is not
an edit or inspection grant.

Use `open_graphics_inspector` to begin a panel, and `reselect_objects` or
`refresh_objects` to get common fields from the same panel. Up to 64
received objects are accepted. Repeated copies of the same receiver lease
select one object. Each exposed field is either uniform or mixed; fields
missing on any selected receiver are omitted. Figure-only selections can
share `Name`, `NumberTitle`, and `Visible`. Figure/Axes and Axes-only
selections share `Visible` in this projection.

Use `can_edit_visible` to show a shared visibility control when all selected
objects belong to one Figure scene. `apply_visible` consumes the displayed
receipt. Runtime validates all exact receivers and their original scene
while holding the property transaction lock. It commits the values
together, notifies observers, and submits one scene to the selected
presenter. Missing, stale, or unsupported receivers fail before mutation.
An error after the commit can leave the new values in the model; refresh
before retrying.

A successful reselect retires all earlier edit receipts, even when the
receivers and scene are unchanged. A failed reselect keeps the previous
selection. After reselecting one Figure, the host can obtain a new scalar
edit receipt through the same panel.

The MATLAB reference describes vectors of objects and edits to common
properties without specifying a same-Figure restriction. This Runtime host
binding edits only `Visible` on one Figure scene. Selections across distinct
Figures can be read when the presenter owns them all, but cannot use the
single-scene edit. Cross-Figure writes need a transaction over their
independent scenes. The host's Figure-only scalar receipt still edits
`Name`, `NumberTitle`, and `Visible`.

## Read a Browser Figure from Desktop

The SDK exposes optional `captureAppFigureInspector(surfaceId)` when the
loaded WASM supplies both the attachment epoch and the inspector read. Retain
the returned reader in the selected app-canvas route. Each call runs on the
idle session and checks the captured attachment epoch, the exact bound
Figure receiver, the current scene and the renderer's last successful
presentation of that scene by the same attachment. The foreground command
keeps exclusive session access. The returned fields are `name`,
`numberTitle`, and `visible`.
It does not open or replace a Runtime panel. A hidden, retired, nonpresented,
replayed, or rebound Figure is not a read target.

The renderer uses that same frame receipt to admit no-button hover on a
control-free UI Figure. Control gestures still require their own interaction
geometry. Theme changes redraw a current selected scene in place and do not
give a replacement attachment access to an earlier frame.

The paired private Desktop baseline is
`49815a344a62511b1e32cfdce1c024fbeda58b51`. In
`desktop/src/runtime/clients/browser/worker/worker.ts`, keep the reader on
the existing `SelectedAppCanvas`; use the same worker transport and
exclusive scheduler as `selectedAppPlotPointer`. Match the original canvas
metadata, surface ID, monotonic route, session and project before and
after the read. Use the canvas and worker-generation check in
`desktop/src/runtime/clients/browser/index.ts`'s `makeAppSurfaceInput` to
release stale responses. Do not send a receiver or an epoch from the UI, or
use the active-execution input path for reads. Drop the UI's live read on pane
close or route retirement. The existing `FigureDetailsPopover` and
`FigureDetailsPanel` can render these fields on the exact live Figure pane;
their exported/replayed snapshot input can remain independent.

The existing WASM fixture `visible_uifigure_mounts_the_selected_canvas_during_its_original_run`
checks the real lazy canvas, busy rejection, passive hover and inspection after
theme redraw, and retirement. The existing
`app_axes_keep_their_class_parent_and_plot_policy_in_a_browser_session`
checks that a Figure/Axes visibility edit advances one scene and changes
both properties; stale edits are rejected after a commit and a reselect.
It also checks that reattachment of the same canvas cannot use the old epoch.
After Desktop mounts the panel, extend its existing
`desktop/e2e/execution/app-figure-canvas.spec.ts` with a live Figure-details
open/read/close and a replacement-canvas rejection. These are separate from
native Tauri, which still needs a window-owned presenter route.

These bindings do not open UI or expose an `inspect` language entry. The host
still needs to present the object hierarchy and the common fields in its
existing RunMat view and keep the group edit receipt in its selected Runtime.
Plot children, other object classes, cross-Figure edits, and
current/empty/close language forms are separate work.
