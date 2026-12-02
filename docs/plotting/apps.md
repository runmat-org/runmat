# Building Apps with RunMat

A RunMat script can open a window with buttons, menus, sliders, tables and plots, and run your code when someone uses them. The app functions follow MATLAB's `uifigure` family, so an app written for MATLAB runs with the same calls. This page covers the components RunMat provides, how to lay them out, how callbacks work, TeX labels, and where apps run.

![Plate modal analysis app: a mode menu, frequency table and a 3-D mode shape](./apps/modal-light.webp)

The pictures on this page come from five example apps in the [runmat-examples](https://github.com/runmat-org/runmat-examples/tree/main/apps) repository. Each one is a single script you can open and run.

## Components

| Function | What it adds |
| --- | --- |
| `uifigure` | The app window. `'Name'` sets the title bar and `'Position'` the size in pixels. |
| `uigridlayout` | A grid that sizes and places its children. Grids nest. |
| `uipanel` | A titled box that groups controls. |
| `uitabgroup`, `uitab` | Tabs. Each tab holds its own controls. |
| `uibuttongroup` | A box of mutually exclusive radio or toggle buttons. |
| `uiaxes` | Axes for plots inside the app. |
| `uitable` | A table that shows a matrix or a `table`. |
| `uilabel` | Text, with optional TeX markup. |
| `uibutton` | A push button or state button, with an optional icon. |
| `uicheckbox` | A check box. |
| `uieditfield` | A text or numeric entry field. Numeric fields take `Limits`. |
| `uimenu`, `uicontextmenu` | Menu bar menus and right-click menus. |
| `uicontrol` | Classic controls: `'slider'`, `'popupmenu'`, `'listbox'`, `'edit'`, `'text'`, `'checkbox'`, `'radiobutton'`, `'togglebutton'` and `'pushbutton'`. |

RunMat has no `uidropdown` or `uislider` yet. Use `uicontrol` with `'Style', 'popupmenu'` or `'Style', 'slider'` for those jobs, as the examples do.

## Layout

A grid divides its parent into rows and columns. `RowHeight` and `ColumnWidth` take a fixed size in pixels, `'fit'` to size a row or column to its content, or a weight such as `'1x'` or `'2x'` to share the remaining space. Children fill the cells in order, row by row. Set a child's `Layout.Row` or `Layout.Column` to place it in a specific cell or to span several:

```matlab
fig = uifigure('Name', 'Board Thermal Explorer', 'Position', [80 80 1280 720]);
root = uigridlayout(fig, [1 2]);
root.ColumnWidth = {300, '1x'};          % fixed control column, plots take the rest
root.Padding = [12 12 12 12];
root.ColumnSpacing = 12;

side = uigridlayout(root, [3 1]);        % panels stacked in the left column
side.RowHeight = {250, 150, '1x'};

plots = uigridlayout(root, [2 2]);
plots.RowHeight = {'1.3x', '1x'};
ax3 = uiaxes(plots);
ax3.Layout.Column = [1 2];               % the 3-D view spans both columns
ax2 = uiaxes(plots);
ax1 = uiaxes(plots);
```

![Board thermal explorer: operating-point panel, 3-D temperature surface, isotherms and a section](./apps/thermal-light.webp)

Classic `uicontrol` controls cannot go in a grid cell. Put them in a `uipanel` and give each a `Position` of `[left bottom width height]` in pixels, measured from the lower-left corner of the panel's content area. App controls such as `uilabel`, `uieditfield` and `uibutton` take the same `Position` when they share a panel with classic controls:

```matlab
op = uipanel(side, 'Title', 'Operating point');
powerSlider = uicontrol(op, 'Style', 'slider', 'Min', 1, 'Max', 12, 'Value', 6, ...
    'Position', [8 164 280 18]);
uilabel(op, 'Text', 'Air temperature', 'Position', [8 88 120 24]);
ambient = uieditfield(op, 'numeric', 'Value', 25, 'Limits', [-20 70], ...
    'Position', [132 88 156 26]);
```

A panel in a grid cell takes the size of the cell, so choose the grid's row heights to fit the controls you place in the panel.

## Plots in an app

`uiaxes` creates axes inside the app. Pass the axes as the first argument to every plotting and formatting call, so each plot lands in the right place no matter which axes is current:

```matlab
surf(ax, X, Y, T);
shading(ax, 'interp');
colormap(ax, turbo);
view(ax, -35, 38);
colorbar(ax);
title(ax, 'Board temperature');
```

The plotting functions `plot`, `plot3`, `scatter`, `scatter3`, `surf`, `mesh`, `contour`, `contourf`, `imagesc`, `patch` and `stem` take an axes first, and so do `hold`, `grid`, `axis`, `view`, `shading`, `colormap`, `clim`, `colorbar`, `legend`, `title`, `xlabel`, `ylabel`, `zlabel`, `xlim`, `ylim`, `zlim` and `cla`. Axes properties such as `XScale` can be set with `set(ax, ...)` or `ax.XScale = 'log'`.

![Vibration workbench: filter controls beside a waveform, a power spectral density and a spectrogram](./apps/vibration-light.webp)

The impeller viewer draws a triangle mesh with `patch` and computes its own shading: it sums face normals into vertex normals, lights each vertex for the current camera, and passes the colors as `FaceVertexCData`.

![Impeller viewer: a shaded seven-blade pump impeller beside camera and appearance panels](./apps/impeller-light.webp)

## Callbacks

A callback is a function handle that RunMat calls when someone uses a control. Each control type names its callback property:

| Control | Callback property | Runs when |
| --- | --- | --- |
| `uibutton` | `ButtonPushedFcn` | The button is pressed. |
| `uicheckbox`, `uieditfield`, state `uibutton` | `ValueChangedFcn` | The value changes. |
| `uicontrol` | `Callback` | A slider is released, a menu item or list item is picked, or a button is pressed. |
| `uimenu` | `MenuSelectedFcn` | The menu item is chosen. |
| `uitabgroup` | `SelectionChangedFcn` | Another tab is selected. |

The function receives the control as its first argument and event data as its second. Apps with several controls usually collect the handles in a struct and route every callback to one function that reads the current values and redraws:

```matlab
ui = struct('power', powerSlider, 'ambient', ambient, 'cmap', cmapMenu, 'ax3', ax3);
update = @(src, event) solveBoard(ui);
powerSlider.Callback = update;
cmapMenu.Callback = update;
ambient.ValueChangedFcn = update;
solveBoard(ui);                          % draw once at startup

function solveBoard(ui)
    P1 = ui.power.Value;
    Ta = ui.ambient.Value;
    % ... solve and plot into ui.ax3 ...
end
```

Graphics handles refer to the live controls, so the struct can be built once and passed by value. Local functions such as `solveBoard` go at the end of the script.

## Tables

`uitable` shows a numeric matrix or a `table`. Pass the data with `'Data'`. In a grid, the table fills its cell; `Layout.Row` can span it over several rows:

```matlab
tbl = uitable(root, 'Data', results);
tbl.Layout.Row = [1 2];
```

The table shows a preview of the first rows and reports the total, such as "up to 16 of 24 rows".

![Fatigue test log: specimen table beside S-N data and a Basquin fit](./apps/fatigue-light.webp)

## TeX labels

Set a label's `Interpreter` to `'tex'` to write subscripts, superscripts, Greek letters and symbols:

```matlab
uilabel(fg, 'Text', sprintf('f_{%d%d} = %.1f Hz', m, n, f), 'Interpreter', 'tex');
uilabel(lg, 'Text', '25 W/(m^2 K)', 'Interpreter', 'tex');
uilabel(rg, 'Text', '20 \rightarrow 40 Hz', 'Interpreter', 'tex');
```

`^` and `_` raise or lower the next character or a `{}` group. Names such as `\alpha`, `\sigma`, `\rho`, `\times`, `\leq` and `\rightarrow` draw their symbols. `\bf`, `\it` and `\rm` switch to bold, italic and normal text, and `\color{name}` changes the color. Plot titles and axis labels use the same markup by default. The `'latex'` interpreter is not available yet.

## Menus

`uimenu` with a figure as parent adds a menu to the menu bar; a `uimenu` inside it adds an item. Items take `Accelerator` for a keyboard shortcut, `Separator` for a divider line above the item and `Checked` for a check mark:

```matlab
fileMenu = uimenu(fig, 'Text', 'File');
uimenu(fileMenu, 'Text', 'Export spectrum...', 'Accelerator', 'E');
viewMenu = uimenu(fig, 'Text', 'View');
uimenu(viewMenu, 'Text', 'Isometric', 'MenuSelectedFcn', @(src, event) setView(ui, -30, 35));
```

## Light and dark themes

Apps follow the RunMat theme. The same script draws light controls on a light background in the light theme and dark controls in the dark theme, and the plots switch with them. Colors you set yourself, such as a line's `'Color'` or a control's `BackgroundColor`, stay as set.

Component text defaults to `FontSize` 12, the MATLAB default, so a component at its default `Position` fits its default text. Set `FontSize` on a component to change it. Menus keep the RunMat menu text size.

![Board thermal explorer in the dark theme](./apps/thermal-dark.webp)

## Where apps run

RunMat draws an app in the same place it draws figures: a native window when you run a script from RunMat Desktop or the `runmat` command line, and the browser canvas when you run it in the browser. Clicks, typing and menu choices run your callbacks in both. A session with no graphics host, such as a headless batch run, cannot create app controls and reports `RunMat:graphics:AppHostUnavailable`.

## Example apps

| Example | Shows |
| --- | --- |
| [Plate modal analysis](https://github.com/runmat-org/runmat-examples/tree/main/apps/plate-modal-analysis) | A pop-up menu and slider driving a 3-D `surf` and `contourf`; a TeX frequency table. |
| [Vibration workbench](https://github.com/runmat-org/runmat-examples/tree/main/apps/vibration-workbench) | Menus, numeric edit fields and a filter button; waveform, Welch spectrum and spectrogram. |
| [Board thermal explorer](https://github.com/runmat-org/runmat-examples/tree/main/apps/board-thermal-explorer) | A sparse solve on every slider change; 3-D surface, isotherms and a section plot. |
| [Impeller viewer](https://github.com/runmat-org/runmat-examples/tree/main/apps/impeller-viewer) | A shaded triangle mesh with `patch`; camera buttons, sliders and View menu items. |
| [Fatigue test log](https://github.com/runmat-org/runmat-examples/tree/main/apps/fatigue-test-log) | A `uitable` of test records beside an S-N plot with a Basquin fit. |
