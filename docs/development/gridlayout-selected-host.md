# Qualify GridLayout on the selected app host

Use the native GUI or Browser plotting build with its existing
`menu-qualification` app-scene opt-in. Its presenter must own the
requesting Runtime. A normal build does not register `uigridlayout`.
The selected binding uses the real AppControl constructor and the same
Figure and geometry owners as the other controls.

## Construct and arrange an exact grid

- `uigridlayout()` opens a new UI Figure with two rows and two columns
  of equal weight. `uigridlayout([r c])` sets the dimensions. Both forms
  accept trailing property pairs. An invalid argument or failed
  first-frame admission leaves the current Figure unchanged.
- `uigridlayout(parent)` and `uigridlayout(parent,[r c])` use that
  exact selected Figure, Tab, Panel, ButtonGroup or GridLayout. The
  `Parent` constructor property is an alternative to the positional
  parent. A regular Figure stays in plotting mode when its existing
  graphics owner admits the grid.
- `RowHeight` and `ColumnWidth` accept fixed sizes, weights such as
  `"2x"`, and `"fit"`. Set `Padding`, `RowSpacing` and
  `ColumnSpacing` to adjust the content area. Changing track count
  does not move children or remove their occupied tracks.
- Use a nested grid's owned `Layout.Row` and `Layout.Column` to place
  or span it. Setting `Children` to a permutation of the discoverable
  direct children changes stacking. The grid measures overlapping fit
  spans in geometric order independently of stacking.
- Set `Parent` to move the subtree within the same Figure. The new parent
  gives the root its own layout-options lease; the original root options
  retire. Descendants retain their handles, parent, and cells. A cycle,
  retired destination, failed host admission or transfer to another
  Figure is rejected before publishing the prepared scene.

The grid also supports authored `BackgroundColor`, `Visible`, `Tag`,
`HandleVisibility`, and retained `UserData`. Read `Position`,
`OuterPosition` or `InnerPosition` only after the selected host measures
the current scene. `CreateFcn`, `DeleteFcn`, and `BeingDeleted` use
the same retained lifecycle owner as labels. `Scrollable` is off;
requesting on fails because these presenters do not yet own grid offsets.

## Keep the release boundary visible

Before registering in stock, qualify the compiled script and actual
presented geometry on the native and Browser hosts. UIAxes and UITable
need to participate in grid placement and intrinsic measurement through
their existing host owners. Some of the supported parent types still
need their own stock constructors. This path also lacks scroll input and the
`scroll` operation, cross-Figure transfer, complete Grid context-menu
hit qualification, and the documented callback queue policies. The
ordinary finite managed-coordinate refusal still applies.

Run `selected_control_read_delete_and_slot_reuse_are_exact` with the
Native `gui,menu-qualification` features so it exercises the selected
language dispatcher as well as subgroup construction, lifecycle and
reparenting. Run the existing Plot
`grid_hit_targets_reflow_without_resizing_fixed_tracks` selector for
intrinsic and presented geometry. A Runtime presenter fixture is not a
Native or Browser product receipt.

Compare the [R2026a constructor](https://www.mathworks.com/help/releases/R2026a/matlab/ref/uigridlayout.html)
and [GridLayout property reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.ui.container.gridlayout.html).
