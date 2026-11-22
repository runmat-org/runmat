# Qualify GridLayout on the selected app host

Use the native GUI or Browser plotting build with its existing
`menu-qualification` app-scene opt-in. Its presenter must own the
requesting Runtime. A normal build does not register `uigridlayout`.
The selected binding uses the real AppControl constructor and the same
Figure and geometry owners as the other controls.

## Construct and arrange an exact grid

- `g = uigridlayout` and `g = uigridlayout()` open a new UI Figure with
  two rows and two columns of equal weight. `uigridlayout([r c])` sets
  the dimensions. Parenthesized calls accept trailing property pairs or
  `Name=Value` arguments. An invalid argument or failed first-frame
  admission leaves the current Figure unchanged. The bare form is
  available in the selected foreground session; variables and local
  functions keep their usual precedence.
- `uigridlayout(parent)` and `uigridlayout(parent,[r c])` use that
  exact selected Figure, Tab, Panel, ButtonGroup or GridLayout. The
  `Parent` constructor property is an alternative to the positional
  parent. A regular Figure stays in plotting mode when its existing
  graphics owner admits the grid.
- The opted-in Native and Browser language fixtures can create these
  parents with `uipanel(f)` or `uipanel("Parent",f)`,
  `uibuttongroup(f)`, and `uitab(uitabgroup(f))`. A TabGroup is not
  itself a grid parent; use one of its Tabs. These fixture bindings do
  not register the container constructors in stock.
- `RowHeight` and `ColumnWidth` accept fixed sizes, weights such as
  `"2x"`, and `"fit"`. Set `Padding`, `RowSpacing` and
  `ColumnSpacing` to adjust the content area. Changing track count
  does not move children or remove their occupied tracks.
- Use a child's owned `Layout.Row` and `Layout.Column` to place
  or span it. Setting `Children` to a permutation of the discoverable
  direct children changes stacking. The grid measures overlapping fit
  spans in geometric order independently of stacking.
- Set `Parent` to move the subtree within the same Figure. The new parent
  gives the root its own layout-options lease; the original root options
  retire. Descendants retain their handles, parent, and cells. A cycle,
  retired destination, failed host admission or transfer to another
  Figure is rejected before publishing the prepared scene.

An authored grid starts with an opaque `BackgroundColor` from the
Figure's current palette and follows theme changes. To use a custom
parent color, set the grid's color explicitly. An explicit RGB, named
color, or hexadecimal color stays fixed through theme changes. See
[MATLAB R2026a GridLayout properties](https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.ui.container.gridlayout.html).

The grid also supports `Visible`, `Tag`, `HandleVisibility`, and
retained `UserData`. Read `Position`,
`OuterPosition` or `InnerPosition` only after the selected host measures
the current scene. `CreateFcn`, `DeleteFcn`, and `BeingDeleted` use
the same retained lifecycle owner as labels. `Scrollable` defaults to off.
The selected Native and Browser hosts can turn it on; other hosts
reject the change before publishing a scene.

Wheel input over a painted scrollable grid moves its visible content
within the measured track bounds. The nearest grid gets first refusal,
then its containing scrollable grids can take the event. If no grid
can move, the existing input path handles it. A grid that consumes an
event does not also pan or zoom an underlying chart. Ctrl/Cmd wheel
continues to use the host's existing gesture behavior.

For a selected, already presented grid, use `scroll(g,"top")` or
`scroll(g,"right")` to move one axis and `scroll(g,"bottom","right")`
to move both. Pass two numeric scalars or a two-element row vector to
place the viewport at pixel coordinates: `scroll(g,100,-30)` moves the
view 100 pixels right and 30 pixels down unless the measured overflow
ends sooner. `scroll(g,child)` brings an exact direct app control, table,
or UI axes into view. A hidden component without a painted placement
cannot produce a successful reveal. See [MATLAB R2026a scroll](https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.ui.container.tree.scroll.html).

These commands return no outputs. They require `Scrollable="on"` and a
current viewport on the owning Figure. A retired receiver, unpresented
scene, or cancelled request cannot acknowledge completion.

Use `isInScrollView(g,component)` to read which descendants intersect
the grid's currently presented view. The selected path accepts an
app control, mounted table, or UI axes anywhere in that grid's subtree.
For a row or column vector, the logical result keeps its shape and
order. A component with only part of its bounds in view counts as
visible. A hidden or fully clipped component does not. Sibling stacking
does not change this geometry result. A missing or retired viewport
raises an error. This query does not scroll and reads the current view
even if `Scrollable` is off. See the
[MathWorks method reference](https://www.mathworks.com/help/matlab/ref/matlab.ui.figure.isinscrollview.html).

Set `ContextMenu` at construction or afterward to attach a menu from the
same Figure. Right-click a blank part of the grid to open it. Children
retain their own input targets. A function-handle opening callback for a
grid containing only UI components gets the GridLayout as
`ContextObject` when the host proves the pointer's parent-relative and
screen coordinates. This selected path does not supply typed opening
data for grids containing axes or in a browser without screen coordinates.

## Keep the release boundary visible

Before registering in stock, qualify the compiled script and actual
presented geometry on the native and Browser hosts. The parent constructors
above still need stock admission through their owning APIs. Other
container classes do not yet provide these scroll operations. Cross-Figure
transfer, Grid context-menu hit and callback behavior, and the documented
callback queue policies still need qualification. The ordinary finite
managed-coordinate refusal still applies.

A top-level foreground Grid lifecycle callback runs on the same selected
callback stack as host events. A plain cooperative yield keeps queued
input pending. At `drawnow`, `Interruptible` controls whether the
callback yields to admitted host input. The initial setting is on. If
off, an incoming menu applies its own `BusyAction`; queued work waits for
the active Grid lifecycle to exit. A same-Figure child must use the
suspended scene; the callback resumes only on that scene or its admitted
successor. No host input receipt is created for the Grid lifecycle.

Direct deletion and Figure close reserve the Grid until its `DeleteFcn`
returns. The callback can read `BeingDeleted` and suspend at `drawnow`
while the original Grid and Figure are live. Recursive deletion of that
Grid reuses the reservation; it does not invoke `DeleteFcn` again.
Closing the parent retires both handles after the callback. Direct
deletion retires the Grid and keeps its Figure.

GridLayout itself does not accept `BusyAction` yet: its foreground
creation and deletion do not enter as pending host events. Native and
Browser product evidence and processing commands other than `drawnow`
still need qualification. A noninterruptible Grid lifecycle refuses to
run inside a different active callback. A Native
`waitfor` uses the same verified foreground frame before yielding; that
route still needs host qualification.

GridLayout itself does not provide `SizeChangedFcn` or
`AutoResizeChildren`. Those are properties of other containers such as
Panel. The grid's weighted tracks reflow from the parent viewport measured
by the presenter.

The shared Native and Browser painter can project a selected Grid scroll
attempt without changing track sizes. It clamps pixel and edge requests to
measured overflow, or reveals an exact direct child through the existing
paint and clipping path. A frame that never presents cannot change the
acknowledged offset. The qualification fixture drives this presenter API
directly. The selected `Scrollable` property, wheel wiring, programmatic
forms, and visibility readback still need real Native and Browser evidence. A resize
or selected scene change retires the old hits and pending requests.
The next frame preserves the last painted offset only for the same
live grid and its exact parent on the same Figure and host attachment.
New measurements clamp that offset to the available scroll range.
Moving the grid to a different parent or reusing its slot starts at the
default position.
Figure replay uses schema 25 when a grid has `Scrollable` on. Earlier
scenes default to off and retain their original schema. A theme-resolved
grid background requires schema 26. Earlier scenes keep explicit colors
and replay grids without a saved background as transparent.

## Place a live table

`uitable(g,"Data",data)` and `uitable("Parent",g,"Data",data)` attach the
existing live table to a selected grid in a UI Figure. The table retains
its original `Data` and handle. Read its exact `Parent` and edit
`Layout.Row` and `Layout.Column` to place or span it. Grid owns
`Position`; read it after the matching viewport measures the scene.

The native and Browser overlays paint the existing bounded table preview in
the grid cell. Fit tracks measure the preview's cells, header, and footer.
The renderer clips the table to the available parent viewport and keeps
table hits in the same stacking order as the grid's other children.
Reassigning `g.Children` changes that order without changing any cell.
Deleting the grid retires its tables and their layout-options handles.

Figure replay uses schema 23 for scenes with grid-table placement or mixed
stacking. Older scenes with direct Figure tables still restore under their
original schemas. Replay restores paint state; only the live Runtime can
issue table or layout-options handles.

Qualify the Runtime constructor and exact handle behavior with
`selected_table_publishes_exact_data_and_rolls_back_if_host_refuses`.
Use the `overlay_emits_a_real_fill_for_an_attached_cell_style` Plot test
for the actual shared painter, fit, and clip behavior, and
`app_table_scene_roundtrip_preserves_bounded_literal_display` for the
versioned replay. Native and Browser live presentations also need receipts
from the selected product build before stock registration.

Other Table behavior outside this grid path still uses the existing bounded
live preview, including its current data and property support.

## Place UIAxes on the selected host

`uiaxes(g)` and `uiaxes("Parent",g,...)` create an ordinary UIAxes handle in
the selected UI Figure. Plot into that handle and use its retained
`Layout.Row` and `Layout.Column` to arrange or span the axes. The measured
cell sets `Position` and `OuterPosition`; the rendered plot box sets
`InnerPosition`. Query these after the host presents the current scene.
Set `Units` at construction or afterward to read those rectangles in
pixels, normalized units, inches, centimeters, or points. Normalized
coordinates use the measured size of the axes' direct GridLayout. Units
do not move the cell. Character units require host control-font metrics.
Use the cell properties to change placement; this selected path does not
accept authored rectangles.
The Figure scene codec requires version 24 to replay this relationship and
still accepts older scenes under their original versions.

The native, Browser, and raster hosts render the axes into a texture the
size of its full plot viewport. The app overlay draws that texture and
the original axes decorations at the child's position in the paint
order. An opaque grid or panel can sit below the axes, and a sibling in
front of it can cover it. If an ancestor clips the cell, the overlay
shows only the visible texels. It does not resize the chart projection.
Pointer hits use the same visible stacking order. Fit uses the standard
RunMat UIAxes size.

Set `ax.Parent` to another GridLayout in the same selected Figure to move an
existing axes. The destination allocates the next free cell. The axes and
its chart children keep their handles; read `ax.Layout` again because the
new parent issues a new layout-options handle.

The selected figure cannot yet mix direct Figure axes with grid axes.
Transitions to other parent classes or Figures remain open. The existing
context-menu path still requires separate exact chart-object hit evidence.
GPU tile dimensions and frame texture storage are bounded. A frame that
exceeds either limit fails without acknowledging a presented scene.

An ordinary `clf(f)` keeps axes in a protected direct child subtree of
`f`, such as a grid with `HandleVisibility` off. Their layout, chart and
decoration handles stay valid. Links between surviving axes keep working.
`clf(f,"reset")` also deletes protected descendants. If the host refuses
the selected clear or the invocation is cancelled before publication,
the original grid scene and its handles remain live.
Clearing a grid with a `DeleteFcn` runs the callback while the grid and
its children are still live. The grid reports `BeingDeleted` during that
call. Ordinary clear skips callbacks in retained subtrees; reset runs
them for the grids it removes. Changes made by the callback itself are
not rolled back if a later check abandons the clear.
Run `selected_app_clear_preserves_protected_subtree_until_reset` to
qualify these rules, including chart-index compaction and link membership.

Deleting the axes or its containing Grid retires the original axes,
Layout, and registered chart children. The focused Runtime and Plot
selectors above cover this state and shared measurement. Also run
`uiaxes_creates_an_exact_parent_and_shares_plot_dispatch` to confirm its
existing direct-Figure behavior. Run the existing ignored GPU selector
`native_snapshot_pixel_parity` explicitly on a native adapter: it checks
the chart against an opaque Panel and Grid, changes the stacking order,
and compares pixels across a partial clip and BGRA/RGBA targets. Native
and Browser product evidence must measure and pick the rendered chart
before a release enables this path.

Run `selected_control_read_delete_and_slot_reuse_are_exact` with the
Native `gui,menu-qualification` features so it exercises the selected
language dispatcher as well as subgroup construction, lifecycle and
reparenting. Run the existing Plot
`grid_hit_targets_reflow_without_resizing_fixed_tracks` selector for
intrinsic and presented geometry. A Runtime presenter fixture is not a
Native or Browser product receipt.

Compare the [R2026a GridLayout constructor](https://www.mathworks.com/help/releases/R2026a/matlab/ref/uigridlayout.html),
[GridLayout properties](https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.ui.container.gridlayout.html)
and [UIAxes properties](https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.ui.control.uiaxes-properties.html).
