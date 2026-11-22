# Selected Menu and ContextMenu

The Figure registry owns menu objects, their order, attachments and callback
claims. A renderer presents the registry's current scene. It can dispatch only
an interaction it observed on that Figure and attachment. Neither constructor
is registered in the public language catalog yet.

## Construction and properties

`uimenu` and `uicontextmenu` take an optional parent and name-value arguments.
The default is the current Figure, or a new ordinary Figure if none exists.
`uimenu` can use a Figure, Menu or ContextMenu parent. `uicontextmenu` uses a
Figure parent. The staged constructors return the typed Menu or ContextMenu
receiver. Tests exercise both classes, same-Figure reparenting and child
reordering, callback replacement, visibility, and receiver retirement.

Menu presentation projects authored `Text`, `Tooltip`, `ForegroundColor`,
`Enable`, `Visible`, `Checked` and `Separator` from the same tree. The renderer
uses the RunMat palette and menu layout. The authored ampersands remain in
`Text`; the renderer uses them for hints and supports literal `&&`.
`HandleVisibility` hides handles from discovery without disabling their menu
rows. `Parent`, `Children`, `Tag`, `Type` and `UserData` follow the owned
receiver. Calling `get` with just a selected Menu or ContextMenu returns its
canonical property struct. Read an older property by its name: Menu `Label`
aliases `Text`, and `Callback` aliases the receiver's selection or opening
callback. Assigning `ContextMenu` on a Menu does not attach a popup. On
supported graphics targets, `UIContextMenu` and `ContextMenu` use the same
attachment. A menu item's shortcut is active only when its own and ancestor
state permits it.

Read a ContextMenu's legacy `Visible` property on an acknowledged Figure
viewport. It reports whether that exact menu is currently painted. Setting
it to `'off'` withdraws the selected opening and waits for the next paint to
confirm its absence. If the menu's own opening callback sets it to `'off'`,
the callback still runs to completion, but that opening never paints. The
same call on a different menu does not dismiss the posted popup. Use
`open(cm,x,y)` or `open(cm,[x y])` to post a selected uifigure menu
programmatically. Legacy `Position` and posting a hidden menu through
`Visible='on'` remain unavailable until their placement behavior is verified.

Menu `Position` is a one-based sibling rank in paint order. A read includes
siblings hidden from handle discovery. Construction and assignment accept an
integer in the destination's sibling range and commit the same order they
submit to the renderer. Menu and ContextMenu `Children` list discoverable
handles in reverse paint order. Assign a permutation of that list to reorder
it while leaving hidden siblings at their existing positions. Once a subtree
is reserved for deletion, its callback can still read it; attempts to
reorder its reserved children are rejected. Retiring a child compacts the
remaining ranks.

Figure `Children` returns live Menu and ContextMenu roots alongside the
Figure's owned controls, tables, and axes. Menus follow the same reverse paint
order as their own `Children`. Popup attachment never makes an additional
parent edge. `findobj` follows those live child edges and stops at a parent
hidden from discovery. A selected Figure or menu root supports `Type` and
`Tag` predicates and the usual depth options. A search restricted to menu
types can also start at a legacy Figure number or the graphics root. It
returns the original owned handles. See [findobj](https://www.mathworks.com/help/matlab/ref/findobj.html).

Setting a staged `ContextMenu` object's `Parent` to another Figure in the
same session moves its whole subtree. A `Menu` can also move to another
Figure, Menu, or ContextMenu in that session. The registry retains the same
handles and callback claims, assigns destination-local paint slots, detaches
the old components, and retires stale input in one write. Both menu bars pass
presentation admission before either tree changes. A bare ContextMenu moved
to another Figure does not open a surface there. A callback still cannot
mutate a Figure outside its admitted scene.

The staged constructor runs `CreateFcn` after it publishes the initial
properties. Replacing the property does not run it again. Selected language
`delete`, `close`, and clear on an explicit app Figure admit `DeleteFcn`
before retiring the affected menu. Its properties remain readable with
`BeingDeleted` set during the callback. The retained callable or session
source evaluator runs on the foreground lane. Cancellation after deletion
begins retires the reserved subtree without replaying the callback.

Selected `uitabgroup` and `uitab` use the same retained AppControl
lifecycle as Label and GridLayout. Their `CreateFcn` runs after the
control is published; changing the property later does not run it.
Deletion runs `DeleteFcn` while the original receiver is live and
`BeingDeleted` is true. Deleting the selected tab chooses a surviving
tab without firing a new `SelectionChangedFcn`. Deleting the group
runs its descendants' deletion callbacks before retiring the subtree.
This does not add a Tab or TabGroup callback scheduling policy.

In the selected native qualifier, the window manager's close request uses
the last acknowledged frame and the exact live window. The existing session
queue admits one close at a time for that window. The frame owner rejects a
request when a repaint or forced retirement wins before dispatch. The
session retires the original Figure through the same selected lifecycle as
`close(fig)`; that receiver retirement then closes the physical window.
Raw OS destruction, a programmatic hide, and provisional or shutdown
teardown run no callbacks. This path does not add a Figure
`CloseRequestFcn` property. A busy callback defers close according to the
existing queue policy. A nested wait cannot close the Figure whose live
scene it borrowed from its own callback; that request is currently refused.

On that selected Figure, `clf(fig)` removes direct menu children with
`HandleVisibility='on'` and their descendants. A protected direct child
retains its subtree, presentation order, and attachments to surviving
receivers. `clf(fig,'reset')` removes every menu. The same clear transaction
publishes the remaining menus and controls under the original Figure
receiver. The ordinary numeric and registry teardown paths are unchanged.
See the [MATLAB clear reference](https://www.mathworks.com/help/matlab/ref/clf.html).

On the selected native and Browser hosts, a callback-processing `drawnow`
reads `Interruptible` from the running Menu or ContextMenu. If it is on,
another admitted callback can run on the same session lane before the original
callback resumes. If it is off, an incoming object's `BusyAction` determines
whether its event stays queued or is cancelled before invocation. A deferred
event still occupies its original queue slot. `drawnow nocallbacks` does not
classify or dispatch the pending events. For an interrupting callback, the
running VM frame publishes its admitted workspace changes before dispatch.
It then refreshes that same frame from the canonical workspace before it
resumes. Native `waitfor` retains its separate
interruption rule. Other callback-processing commands and native window-close
lifecycle delivery still require their own selected admission. See the
[MATLAB R2026a Menu reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.ui.container.menu.html).

Legacy `Position` on Menu, legacy `Visible`/`Position` on ContextMenu and
Menu's no-effect `ContextMenu` property need their documented compatibility
treatment. The language reference must distinguish direct property access
from the default `get` listing.

## Opening and selection

The Figure, selected app controls and UI tables accept same-Figure attachments.
Opening uses the exact target at the physical secondary hit and resolves the
current attached ContextMenu. No menu opens if the attachment or scene has
retired or there are no visible children. The existing presenter paints the
same menu tree as the bar, anchored to that hit.
An ordinary Figure can own that input route even with no menu bar or app
controls. The native host and an already selected Browser surface consult the
live registry attachment for the exact published scene. Detached presentation
and replay cannot grant the same input route.

The mounted Browser text editor forwards a secondary press and release only
from its own focused input. Composition stays in the editor. The menu request
must match the original focus and the painted field. If the opening callback
updates the scene, the presenter can retain the draft and caret when the next
frame acknowledges the same field, bounds and input mode. A moved, retired or
replaced field cannot inherit the popup. The DOM input stays mounted and
temporarily yields paint and hit testing only after the popup is visible. It
resumes editing after the renderer acknowledges dismissal. Escape during
opening requests one dismissal after the original popup is painted.

Shift+F10 and the Context Menu key use the same mounted editor route while
that input owns focus. The presenter uses the acknowledged field's visible
geometry for placement. A key supplies no pointer or primary display
coordinates.

On the selected host, use `set(ax, 'ContextMenu', cm)` and
`get(ax, 'ContextMenu')` with an ordinary `axes` or `gca` result.
`UIContextMenu` is the legacy property name. These calls resolve the
published alias to the exact live Axes on its original Figure. They do not
look up a replacement in the current Figure. The menu must belong to the
same Figure; use `set(ax, 'ContextMenu', [])` to detach it. The same
single-property route exposes `HitTest` and `PickableParts`.

An unambiguous, direct Cartesian Axes with no visible series or world-text
overlay uses the viewport that the shared renderer just painted. The Runtime
resolves the exact live Axes in that scene. `PickableParts` defaults to `all`
as of MATLAB R2026a. `visible` checks the actual Axes visibility. An ineligible
Axes, including one with `HitTest` off, passes through to its direct parent
Figure. Overlapping, nested, and unclassified data-bearing viewports do not
guess a Figure or Axes target. A click on a Line or other series still needs a
renderer-owned hit. Carry each exact series binding with its existing clipped
stroke, marker, or raster draw; a bounding box or nearest sample cannot prove
which plotted object owns the click. Store attachments on their existing
graphics entries and check the same scene before dispatch.

The shared native and Browser renderer retains the Figure plot index and draw
kind on the actual scene node. Both the stroke and marker draws carry the
same Line index. This index is local to the scene, not a graphics handle.
The direct planar camera pass can record actual coverage at one physical pixel
without changing its color output. It uses the same stroke and marker shader
routines and reads back a bounded mask in paint order. Each covered draw
remains available, so an ineligible top draw cannot hide the next eligible
target from input policy. Mixed, depth-tested, indirect and over-capacity
passes return no receipt. The selected Native and Browser input owners still
require the same camera and physical pixel for the press and release in one
direct Line viewport. They bind the GPU receipt to the actual presented
surface and scene. The native window polls without waiting on its render
thread; the Browser session waits under the original input epoch before it
admits any opening callback to its existing queue. Resize, rebind, a newer
frame and input retirement cancel the old observation. Runtime resolves the
covered draw order to live PlotChild receivers. `PickableParts='none'` passes
to the next covered draw; `HitTest='off'` selects the eligible ancestor.
The color pass cannot prove `PickableParts='all'` on unpainted geometry; it
does not fall through or fabricate a miss. The Browser continuation uses the
ordinary selected session input route. The pending GPU observation returns
the exact frame trigger without carrying a callback resolver. The Browser
revalidates the original surface before it resolves that trigger and admits a
callback. The focused GPU fixture checks coverage and frame retirement; native
window and paired Browser canvas acceptance remain separate.

For the menu bar, pointer and mnemonic input share one popup path. Alt hints,
mnemonics in nested branches and per-platform leaf accelerators use the actual
focused host input. A popup opening or leaf selection gets a receipt only after
the selected frame presents. A context submenu likewise issues its branch
callback once after a real pointer expansion. Repainting an already-open
branch does not invoke it again. The Desktop Browser host maps Shift+F10 and
the Context Menu key to the existing selected-input request only when the
issuing canvas owns keyboard focus. The renderer requires the same visible,
focused control in the prior and current acknowledged frames. No keyboard
callback borrows pointer coordinates. An opening without a callback succeeds
only when the selected surface reports that it painted the popup. A browser that cannot supply the
unmodified keyboard-layout character cannot interpret a macOS Option chord as
a mnemonic. Browser-reserved shortcuts remain under browser control.

The retained Browser execution lane must pass the exact foreground ingress to
both ordinary gesture and context-opening tickets. Its input request checks the
current run, surface and attachment epoch before rendering and again before a
pending paint observation can admit a callback. It waits on that ticket; the
existing foreground command remains the only callback driver. An input request
must not reacquire the session or fall back to idle after the execution retires.
The paired packaged fixture `the paused Browser opens one real selected
ContextMenu per pointer and focused key` requires that combined input lane and
the internal Menu and pressable-control qualifiers. It checks two real opening
callbacks, a paused original command, unchanged canvas identity and rejection
of the retired request. The ordinary package does not enable those qualifiers.

The staged `open(cm,x,y)` and `open(cm,[x y])` preparations select the original
`uifigure` and its exact menu tree. The renderer converts integer coordinates
from the Figure's lower-left corner using its acknowledged viewport. An
explicit menu can be unassigned. The renderer distinguishes an out-of-bounds
coordinate or an empty menu from a popup it actually painted. The native frame
port and selected Browser surface both use that receipt. They do not create a
window or canvas to satisfy this request. An explicit open does not request
`ContextMenuOpeningFcn`; a later selection still goes through the original
menu item's receipt.

Each programmatic popup also retains the menu order it displayed. Editing the
tree retires that order, even for an unassigned menu whose Figure needs no
scene update. The input queue checks the retained order before it invokes a
callback. A queued click on the old order cannot invoke an item in the new
order; reopen the menu to act on the revised rows.

The existing `open` dispatcher admits the two zero-output ContextMenu forms in
the Runtime qualification fixture only. Production file and workspace `open`
retain their existing output behavior. The qualification fixture verifies the
original receiver, both argument forms, and refusal to claim paint on a host
that did not render a popup. Live window and packaged canvas acceptance remain
separate from this fixture.

Native `Shift+F10` captures the visible focused component. The same focus must
survive the key's acknowledged frame before its attached menu can open. An
opening callback runs on the existing graphics queue, and the original
attachment, focused placement and callback successor must still agree before
the renderer mounts the popup. A focus event supplies no pointer or primary
display coordinate. The retained Browser renderer follows the same focus and
attachment checks through its selected run input route.

The staged callback path passes an empty event array to functions and callback
cells for ordinary graphics, including an Axes or Line inside a `uifigure`.
Callback arguments retain their exact Menu or ContextMenu receiver. Authoring a
callback and attaching a menu are separate operations. At the time of a gesture,
the selected hit determines whether its event is ordinary or typed. Qualifying
UI controls and UI-only containers require `ContextMenuOpeningData` or
`MenuSelectedData`. The staged opening callback for a Label can pass
`ContextMenuOpeningData` to a function handle or callback cell when the selected
renderer proves both coordinates. The event contains the original ContextMenu
as `Source`, the hit Label as `ContextObject`, and the coordinates in the
`InteractionInformation` struct. Typed menu-item selection and typed opening
events for other controls remain gated.

A typed event needs the exact `ContextObject`, `Location` relative to the
bottom-left of that object's parent, `ScreenLocation` relative to the
bottom-left of the primary display, and target-specific data. The gesture
receipt retains the original hit for both opening and selection. The table
painter records the clipped grid with the selected scene. A painted cell or
column header supplies one-based indices. The current table preview paints
source order and has no row headers; clicks in its footer carry no indices.
A later sorted or reordered view must supply both displayed and source indices.
The native host can supply screen-coordinate evidence for a right-click only
when it can revalidate the same window and primary display at 1× scaling.
Browser canvas coordinates, a focus-triggered opening, and native placements
without that authority cannot substitute for `ScreenLocation`.

The selected native and Browser `menu-qualification` profile can attach an existing
ContextMenu during `uilabel` construction. Pass an explicit parent in the same
Figure as the menu. The constructor validates the source Runtime and menu before
preparing the scene and under the commit lock. A bad attachment leaves the
Figure unchanged. On Browser the live canvas may dispatch a command-form
opening callback, which does not need a typed pointer event. No catalog or
stock binding is added.

The app Figure retains its original language handle. Reading a Label's
`Parent`, receiving it as a context callback's `ContextObject`, or reading a
surviving Figure after clear returns the original handle to its owning Runtime.
An ordinary numeric Figure still uses its existing alias.

Label `CreateFcn` runs after its initial properties publish. A fresh visible
Figure also acknowledges its first frame before the callback. Direct and
containing-control deletion keep the original Label readable with
`BeingDeleted` set. Figure `delete`, `close` and the selected native title-bar
close share the same whole-Figure reservation for Menu and Label callbacks.
They retire that Figure once, even if a callback requests deletion again.
Raw shutdown does not run authored callbacks.

The selected `clf` path reserves the subtrees it will remove, then runs
their Label `DeleteFcn` callbacks before retiring their receivers.
Ordinary clear keeps protected subtrees and their callbacks; reset clears
them too. If the host refuses the initial scene, no deletion callback runs.
In an ordinary selected foreground invocation, Label lifecycle callbacks
use the same queue as GridLayout. A callback's `drawnow` can process an
admitted Menu event and then resume the exact Label and Figure. A lifecycle
already inside a host callback, including native title-bar close, keeps
its existing retained invocation path.

Remaining form and evidence gaps include Label `Interpreter` markup,
configurable Label `Interruptible` and `BusyAction`, legacy ContextMenu
`Position`/posting via `Visible='on'`, the reference class of nested
`InteractionInformation`, Browser/non-1× typed opening coordinates, and
typed context item selection.

In that profile, a visible `uifigure` in the native GUI session uses the
installed presenter and its exact callback queue. The host admits window
capacity and retained scene bytes, paints the provisional Figure, and
acknowledges the first frame before the Runtime returns the handle. Retired
queues, refused capacity, and cancelled presentations cannot return an
unpresented substitute. Explicitly hidden Figures do not request a window.

## Acceptance and reference

Keep both constructors gated until the applicable rows have source coverage
and the selected native and stock Browser probes pass.

| Contract | Staged source | Remaining before public registration |
| --- | --- | --- |
| Creation and inputs | Default/current Figure, explicit parent, name-value validation, typed handles, canonical property structs and bounded rooted data. The internal `menu-qualification` feature uses the actual selected language bindings. | Qualify constructor syntax, output counts and property listings. Compare legacy edge inputs and Menu `ContextMenu` assignment readback with an R2026a oracle. |
| Parent, children and deletion | Same-Figure and cross-Figure subtree changes, mixed Figure Children and Type/Tag discovery through the live tree. Selected `delete`, `close`, native title-bar close, and explicit app-Figure clear/reset use the original lifecycle owner. | Qualify mixed discovery; same-Figure nested wait retirement; object-array inputs, other typed search predicates and unsupported chart/decorations; ordinary numeric clear and live clear/close/cancel proof |
| Menu bar | Existing themed paint, state, native pointer and shortcuts, selected Browser input, legacy item rank | Run the paired retained-run keyboard activation and dismissal proofs. |
| Context popup | Same-Figure attachments for Figure, supported controls, UI table, eligible Axes and an admitted painted Line. Both explicit `open` forms, selected focus, legacy `Visible` readback, exact withdrawal and opening-callback veto are wired. | Exercise real native and Browser surfaces, including posting, withdrawal and veto. Verify legacy `Position` and `Visible='on'` placement before enabling them. |
| Callback event and scheduling | Exact command/handle/cell ownership and empty ordinary event; selected native Label opening payload and table hit data; foreground `CreateFcn` and `DeleteFcn` with `BeingDeleted` | Exercise a measured native Label right-click; verify the interaction object identity against R2026a; qualify other typed hit roles and screen-coordinate owners; exact `gcbo` exposure for command callbacks; `Interruptible` and `BusyAction` |
| Documentation | Development contract and reference links | Public catalog and user docs once product call forms are available |

For the dispatch fixture, run `cargo test -p runmat-runtime --features
gui,menu-qualification --lib receiver_object_has_canonical_class_and_retires_with_figure`.
The existing fixture covers the selected native constructor call and original
owner, output-count rejection, attachment admission, callback-cell payload,
direct Label deletion, and shared Figure retirement. Also run
`selected_app_clear_preserves_protected_subtree_until_reset` for Figure identity
and typed Axes properties after clear. The fixtures do not create OS windows.
`selected_control_read_delete_and_slot_reuse_are_exact` checks TabGroup and
Tab creation, direct and subtree deletion, and silent fallback selection.

For native acceptance, use the ordinary GUI CLI built with
`runmat-runtime/menu-qualification` on a primary display at 1× scaling:

1. Create a visible `uifigure`, then a `uicontextmenu` and its `uimenu` item.
   Create a label with `uilabel(fig,'Text','Right-click','ContextMenu',cm)`.
   Verify the first Figure frame, the displayed label, and the label's
   `ContextMenu` readback. Try the same menu on another Figure and verify the
   original scene and window count are unchanged.
2. Give the ContextMenu a callable opening callback and right-click the visible
   interior of the label. Confirm the callback executes once with the exact
   label and menu, a location relative to the label's parent, and a location
   relative to the primary display. Verify the popup uses the callback's
   resulting menu rows. Detach the menu, then confirm the same hit does not
   dispatch again. Repeat with a handle-plus-extra-arguments callback cell.
3. On an ordinary `figure`, create `ax = axes;` and attach a ContextMenu
   with `set(ax, 'ContextMenu', cm)`, without a menu bar or any controls.
   Right-click the unambiguous Axes interior and confirm its callable
   receives the ordinary empty event. Turn off `HitTest` and confirm the
   Axes menu does not open. Close each window and confirm no retained
   queue or context attachment survives. Run the stock CLI separately
   to verify the qualification-only names are absent.

Native and Browser `drawnow` use the existing callback driver and preserve
the active frame while an admitted child runs. The original workspace is
published before nested work and reloaded afterward. `BusyAction="queue"`
defers an event when the parent is not interruptible; `BusyAction="cancel"`
settles it without invoking. `waitfor` retains its explicit interruption
override. Other documented queue-processing boundaries still need individual
source and live acceptance before claiming the full policy.

Qualify the existing registry and popup fixtures, then real native and
packaged Browser figures. The Browser witness must verify trusted focused
keys while the owning run waits, the original mounted canvas after execution,
and rejection of a retired route. For this internal run, pair Desktop with the
same public source and enable `menu-qualification` on `runmat-wasm` while
building the Browser asset. The paired Worker selects the staged editor opener
only when the SDK sees the matching idle and active editor, pointer, context,
and surface retirement methods. The standard canvas opener leaves
`uieditfield` off, even in a qualification build. Set
`RUNMAT_E2E_APP_MENU_TEST_CONSTRUCTOR=1` for the paused ContextMenu selector.
The qualifier adds no public catalog entry or default feature. The fixture
creates real menu objects in a script. It checks
attachment readback, right-click, Escape, Shift+F10, and a command callback that
changes a menu row without replacing the focused field or committing its draft.
The same fixture creates a passive Label on that canvas, verifies its exact
parent and ContextMenu in `CreateFcn`, right-clicks the painted Label, and
deletes it after the run resumes. It checks that `DeleteFcn` can read the
original Label while it is marked `BeingDeleted` and that the parent Figure
and ContextMenu survive.
The paired visibility fixture also checks that a right-click opening
callback can veto its own paint, and that both explicit `open` forms paint.
It reads the posted state, withdraws the exact menu, and reopens it for
selection. Typed UI callback arguments and stock enablement still need
separate evidence.

For the native title-bar check, run this script in an interactive CLI with
the `menu-qualification` feature and the selected native graphics host:

```matlab
f = uifigure('Name', 'Native close qualification');
m = uimenu(f, 'Text', 'Witness', 'DeleteFcn', 'disp(''native-menu-deleted'')');
drawnow nocallbacks
input('Close the Figure from its title bar, then press Enter: ', 's');
assert(~isvalid(f) && ~isvalid(m));
```

Verify that the original window disappears, the terminal reports the
marker once before Enter, and the assertion passes. Repeat with a fresh
Figure and exit the owning CLI without clicking the title bar to check that
shutdown alone does not print the menu marker.

MathWorks documents the constructor forms and release history on
[`uimenu`](https://www.mathworks.com/help/matlab/ref/uimenu.html) and
[`uicontextmenu`](https://www.mathworks.com/help/matlab/ref/uicontextmenu.html).
The archived R2026a [`Menu`](https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.ui.container.menu.html),
[`ContextMenu`](https://www.mathworks.com/help/matlab/ref/matlab.ui.container.contextmenu.html),
and [`open`](https://www.mathworks.com/help/matlab/ref/matlab.ui.container.contextmenu.open.html)
references supply the property, event and method contracts. The archived
`ContextMenu` and `open` pages were unavailable. The live version histories
date programmatic open and typed interaction data to earlier releases.

Run [the R2026a UI probe](menu_context_r2026a_probe.m) with a fresh, disposable
output path. Right-click the labeled targets, use the focused shortcut, then
select a menu item after each explicit open. The probe records callback and
event source identities separately, the two coordinate spaces, table interaction
fields, and display geometry. It distinguishes a clicked Line in a `uifigure`
from the UI controls next to it. The [Root reference](https://www.mathworks.com/help/matlab/ref/matlab.ui.root-properties.html)
documents 1-based screen pixels for `PointerLocation`. Its live value can
change before a callback runs, so the probe records it separately from the
original event rather than using it as a replacement. Use the results to
confirm the event class, keyboard fields, screen units and explicit-open
selection behavior before enabling typed delivery.

The [MATLAB App Building guide](https://www.mathworks.com/help/pdf_doc/matlab/creating_guis.pdf)
documents the empty event array when event data is unavailable. The
[Symbolic Math Toolbox guide](https://www.mathworks.com/help/pdf_doc/symbolic/symbolic_ug.pdf)
shows that convention for an ordinary context-menu callback.

### Attachment and hit ownership

An attachment uses an exact graphics receiver. To open its menu, the selected
host must also prove which receiver was hit or focused in the presented frame.

| Reference target | Existing receiver and hit path | Remaining coverage |
| --- | --- | --- |
| Figure and Axes | Selected Figure and exact Axes in the committed scene | Live native and Browser proof for each target |
| Plotted objects | Exact plot-child receiver; the renderer can attest an admitted Line's painted stroke or marker | Other plot-child kinds and geometry without an admitted paint receipt |
| Buttons, labels, sliders, panels, button groups, tabs, tab groups and grids | Existing AppControl receiver and selected clipped control hit | Typed callable events, including the correct parent origin for nested targets |
| Edit fields | The native field, Browser preview and focused Browser DOM editor select the exact receiver. An unbound or disabled field blocks fallback to underlying graphics. | Typed events and live host qualification |
| Table | Exact selected table receiver and visible grid hit | Typed event and future display-to-source row and column mapping |
| Trees, tree nodes, list boxes and hyperlinks | No matching live receiver and input path in the staged presenter | Their actual component owners and committed hit targets |
| Menu item | R2026a documents `Menu.ContextMenu` as having no effect on the item | Confirm assignment/readback; do not route it as a secondary-click attachment |

The Browser fixture right-clicks the canvas preview and then the focused DOM
editor. It verifies that the same input regains precedence with its unsaved
draft intact after the popup closes. The editor routes a matched physical
secondary press and release through its original focus generation; an
unattached field or an active IME composition keeps the Browser's own input
behavior.

The editor yields canvas precedence only after the original popup has
painted. The input stays mounted and focused. The next acknowledged frame
without that popup restores the field. Detaching the surface or retiring the
run retires the observation instead; it cannot restore a DOM input on a new
Figure. The close receipt travels on a one-shot reply port, leaving the
original input queue free to process Escape and menu selections. A callback
that replaces the selected editor's scene can retire the original focus;
only a separately admitted, unchanged editor continuation can carry a draft
to another acknowledged scene.

### Runtime integration checkpoint

The isolated intake overlays the selected graphics changes from
`dcbed3faf9` and the primary-click focus repair `925283edb4` onto
`8652e36b24`. It uses `3eb205b931` as the common source baseline
instead of merging the experimental branch's general history.

| Owner | What the intake carries |
| --- | --- |
| Renderer and Runtime Menu registry | The native and Web popup painter, exact hit and focus receipts, lifecycle callbacks, child discovery, and canonical Menu and ContextMenu property handling. |
| Core, Runtime, Wasm, and SDK | The retained foreground callback driver, exact per-surface route and run epochs, selected editor continuation, nested callback workspace handoff, and matching internal registry flags. The unchanged paired Desktop acceptance uses these capabilities. |
| Shared scene and property owners | Figure, Axes, and control waits and inspector projections used by the joined host; exact Axes and decoration identity, managed AppData, and root retirement from the integration base. The composed commit path issues one scene successor and rechecks the original managed allocation owner. |

The intake leaves the separate MoveGui catalog and language entry, table style
removal behavior, BuildTool dispatcher and compiler changes, selected-class
constant properties, BERT and numeric changes to their owning lanes. It
does not replace the integration lock or bring in the experimental dependency
upgrade. No public Menu or EditField catalog entry is added. Existing AppData
forms keep the same admitted receivers; the gated Menu classes do not gain
AppData storage in this intake.

The source comparison does not qualify this combination. Rerun the Runtime
`receiver_object_has_canonical_class_and_retires_with_figure` and
`selected_control_read_delete_and_slot_reuse_are_exact` cases, the
`selected_table_publishes_exact_data_and_rolls_back_if_host_refuses` case,
and the Core nested callback workspace fixture. Qualify the Browser build
with the same internal feature set and unchanged Desktop
`app-figure-canvas.spec.ts` Menu and editor assertions. The existing AppData
Browser regression remains part of that combined validation. Run the native
window-close check separately.
