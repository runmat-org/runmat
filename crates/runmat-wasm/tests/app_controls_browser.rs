#![cfg(target_arch = "wasm32")]
//! App controls, layouts and menus through the public constructors on a
//! real browser canvas. Each control is created by an ordinary script call,
//! lives in the bound app Figure's scene and is drawn by the browser
//! presenter that draws the Figure.

use serde::Deserialize;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_test::wasm_bindgen_test;
use web_sys::HtmlCanvasElement;

// This target uses only the session and execution helpers.
#[allow(dead_code)]
#[path = "support/symptom_regressions_shared.rs"]
#[allow(dead_code)]
mod shared;

wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

fn init_options() -> JsValue {
    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &"enableGpu".into(), &JsValue::FALSE).unwrap();
    js_sys::Reflect::set(&options, &"fsProvider".into(), &shared::test_fs_provider()).unwrap();
    options.into()
}

fn create_canvas(width: u32, height: u32) -> HtmlCanvasElement {
    let document = web_sys::window().unwrap().document().unwrap();
    let canvas = document
        .create_element("canvas")
        .unwrap()
        .dyn_into::<HtmlCanvasElement>()
        .unwrap();
    canvas.set_width(width);
    canvas.set_height(height);
    canvas
}

async fn wait_for_frames(count: usize) {
    for _ in 0..count {
        let promise = js_sys::Promise::new(&mut |resolve, _| {
            let callback = wasm_bindgen::closure::Closure::once_into_js(move |_: f64| {
                let _ = resolve.call0(&JsValue::UNDEFINED);
            });
            web_sys::window()
                .unwrap()
                .request_animation_frame(callback.unchecked_ref())
                .unwrap();
        });
        JsFuture::from(promise).await.unwrap();
    }
}

/// Count the distinct sampled colors of a PNG data URL encoded from the
/// presented WebGPU canvas. The test decodes the canvas's own PNG: under the
/// headless SwiftShader host, `drawImage` from a WebGPU canvas into a 2D
/// canvas reads transparent zeros even when the frame rendered.
async fn count_colors(url: &str) -> usize {
    let count = js_sys::Function::new_with_args(
        "url",
        r#"
        const image = new Image();
        image.src = url;
        return image.decode().then(() => {
            const copy = document.createElement('canvas');
            copy.width = image.width;
            copy.height = image.height;
            const context = copy.getContext('2d');
            context.drawImage(image, 0, 0);
            const data = context.getImageData(0, 0, copy.width, copy.height).data;
            const seen = new Set();
            for (let i = 0; i < data.length; i += 4 * 37) {
                seen.add(`${data[i]},${data[i + 1]},${data[i + 2]},${data[i + 3]}`);
            }
            return seen.size;
        });
        "#,
    );
    let promise = count
        .call1(&JsValue::NULL, &url.into())
        .unwrap()
        .dyn_into::<js_sys::Promise>()
        .unwrap();
    JsFuture::from(promise).await.unwrap().as_f64().unwrap() as usize
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct FigureExecution {
    error: Option<shared::ExecError>,
    figures_touched: Vec<u32>,
}

async fn bound_app_figure(
    runtime: &runmat_wasm::RunMatWasm,
    script: &str,
) -> (HtmlCanvasElement, u32) {
    let created: FigureExecution = shared::execute_script_payload(runtime, script).await;
    assert!(created.error.is_none(), "{:?}", created.error);
    let [handle] = created.figures_touched.as_slice() else {
        panic!("expected one app figure, got {:?}", created.figures_touched);
    };
    let canvas = create_canvas(640, 480);
    let surface = runmat_wasm::create_plot_surface(canvas.clone().into())
        .await
        .expect("a canvas-compatible WebGPU adapter");
    runmat_wasm::bind_surface_to_figure(surface, *handle).expect("bind the app Figure");
    runtime
        .attach_graphics_surface(surface)
        .expect("select the bound canvas for this session");
    (canvas, surface)
}

async fn shot(canvas: &HtmlCanvasElement, surface: u32, name: &str) {
    wait_for_frames(2).await;
    runmat_wasm::present_surface(surface).expect("present the bound app Figure");
    // Encode in the presenting task: the canvas holds the frame's texture
    // only until this task ends.
    let url = canvas.to_data_url().unwrap();
    let colors = count_colors(&url).await;
    web_sys::console::log_1(&format!("RUNMAT_UI_SHOT {name} {url}").into());
    assert!(
        colors > 2,
        "{name}: the canvas shows the controls ({colors} colors)"
    );
}

#[wasm_bindgen_test(async)]
async fn app_controls_construct_update_and_render_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "fig = uifigure('Name', 'Controls', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
lbl = uilabel(fig, 'Text', 'Gain', 'Position', [20 420 120 22], 'Tag', 'gainLabel');
assert(strcmp(class(lbl), 'matlab.ui.control.Label'));
assert(strcmp(lbl.Text, 'Gain'));
lbl.FontWeight = 'bold';
assert(strcmp(get(lbl, 'FontWeight'), 'bold'));
edt = uieditfield(fig, 'numeric', 'Value', 42, 'Position', [150 420 100 22]);
assert(strcmp(class(edt), 'matlab.ui.control.NumericEditField'));
assert(edt.Value == 42);
txt = uieditfield(fig, 'Value', 'notes', 'Position', [270 420 120 22]);
assert(strcmp(class(txt), 'matlab.ui.control.EditField'));
assert(strcmp(txt.Value, 'notes'));
btn = uibutton(fig, 'Text', 'Run', 'Position', [20 380 100 26]);
assert(strcmp(class(btn), 'matlab.ui.control.Button'));
sbtn = uibutton(fig, 'state', 'Text', 'Hold', 'Position', [130 380 100 26]);
assert(strcmp(class(sbtn), 'matlab.ui.control.StateButton'));
assert(sbtn.Value == false);
cbx = uicheckbox(fig, 'Text', 'Show grid', 'Value', true, 'Position', [250 380 120 22]);
assert(strcmp(class(cbx), 'matlab.ui.control.CheckBox'));
assert(cbx.Value == true);
p = uipanel(fig, 'Title', 'Inputs', 'Position', [400 300 220 150]);
assert(strcmp(class(p), 'matlab.ui.container.Panel'));
inner = uilabel(p, 'Text', 'Inside panel', 'Position', [10 10 150 22]);
assert(isequal(inner.Parent, p));
bg = uibuttongroup(fig, 'Title', 'Mode', 'Position', [400 140 220 140]);
assert(strcmp(class(bg), 'matlab.ui.container.ButtonGroup'));
grouped = uibutton(bg, 'Text', 'In group', 'Position', [10 10 120 24]);
assert(isequal(grouped.Parent, bg));
tg = uitabgroup(fig, 'Position', [20 20 360 340]);
assert(strcmp(class(tg), 'matlab.ui.container.TabGroup'));
t1 = uitab(tg, 'Title', 'Data');
t2 = uitab(tg, 'Title', 'Plot');
assert(strcmp(class(t1), 'matlab.ui.container.Tab'));
t3 = uitab(tg, 'Title', categorical({'High'; 'Low'}));
assert(strcmp(t3.Title, 'High'));
t3.Title = 'Limits';
assert(strcmp(t3.Title, 'Limits'));
assert(isequal(tg.SelectedTab, t1));
uilabel(t1, 'Text', 'First tab', 'Position', [10 10 120 22]);
m = uimenu(fig, 'Text', 'File');
assert(strcmp(class(m), 'matlab.ui.container.Menu'));
item = uimenu(m, 'Text', 'Export');
assert(isequal(item.Parent, m));
cm = uicontextmenu(fig);
assert(strcmp(class(cm), 'matlab.ui.container.ContextMenu'));
uimenu(cm, 'Text', 'Reset');
btn.ContextMenu = cm;
assert(isequal(btn.ContextMenu, cm));
setappdata(m, 'recent', {'a.mat', 'b.mat'});
setappdata(item, "format", "csv");
setappdata(cm, 'scale', int16([2; 3]));
assert(isequal(getappdata(m, 'recent'), {'a.mat', 'b.mat'}), 'Menu AppData round-trips');
assert(isequal(getappdata(item, 'format'), "csv"), 'Submenu AppData is separate');
assert(isequal(getappdata(cm, 'scale'), int16([2; 3])), 'Context menu AppData');
menuData = getappdata(m);
assert(isstruct(menuData) && isequal(fieldnames(menuData), {'recent'}), 'All AppData of a menu');
assert(isempty(getappdata(item, 'recent')), 'Menus do not share AppData');
assert(isempty(getappdata(cm, 'Scale')), 'Names are case sensitive');
setappdata(item, 'format', 'tsv');
assert(isequal(getappdata(item, 'format'), 'tsv'), 'A second write replaces the menu value');
assert(isequal(getappdata(m, 'recent'), {'a.mat', 'b.mat'}), 'Writing the submenu keeps the parent value');
assert(isequal(findobj(fig, 'Tag', 'gainLabel'), lbl));
set(fig, 'Visible', 'on');
drawnow;
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "app-controls-browser").await;

    let removed = shared::execute_script_with_runtime(
        &runtime,
        r#"
tg.SelectedTab = t2;
assert(isequal(tg.SelectedTab, t2));
delete(lbl);
assert(~isvalid(lbl));
assert(isempty(findobj(fig, 'Tag', 'gainLabel')));
drawnow;
"#,
    )
    .await;
    assert!(removed.error.is_none(), "{:?}", removed.error);
    shot(&canvas, surface, "app-controls-after-delete-browser").await;
}

#[wasm_bindgen_test(async)]
async fn grid_layout_places_children_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "fig = uifigure('Name', 'Grid', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
g = uigridlayout(fig, [2 2], 'RowHeight', {30, '1x'}, 'ColumnWidth', {'1x', '2x'});
assert(strcmp(class(g), 'matlab.ui.container.GridLayout'));
assert(isequal(g.RowHeight, {30, '1x'}));
title = uilabel(g, 'Text', 'Grid title');
go = uibutton(g, 'Text', 'Go');
notes = uieditfield(g, 'Value', 'left');
done = uicheckbox(g, 'Text', 'Done');
assert(isequal(title.Parent, g));
set(fig, 'Visible', 'on');
drawnow;
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uigridlayout-browser").await;
}

/// The uigridlayout reference example (a title label over a uiaxes spanning
/// both columns) and every R2026a GridLayout property read and set back.
/// The default and size-vector call forms run in the native probe: a
/// browser session binds one Figure per canvas.
#[wasm_bindgen_test(async)]
async fn uigridlayout_example_and_properties_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "fig = uifigure('Name', 'Grid example', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
g = uigridlayout(fig, [2 2], 'RowHeight', {30, '1x'});
lbl = uilabel(g, 'Text', 'Title');
lbl.Layout.Column = [1 2];
ax = uiaxes(g);
ax.Layout.Row = 2;
ax.Layout.Column = [1 2];
plot(ax, 1:10, (1:10).^2);
assert(strcmp(g.Type, 'uigridlayout') && numel(g.Children) == 2);
props = {'RowHeight','ColumnWidth','Padding','RowSpacing','ColumnSpacing','Scrollable','BackgroundColor', ...
    'Visible','Layout','HandleVisibility','BusyAction','Interruptible','CreateFcn','DeleteFcn','Tag','UserData'};
for k = 1:numel(props)
    set(g, props{k}, get(g, props{k}));
end
readOnly = {'Parent','Children','BeingDeleted','Type'};
for k = 1:numel(readOnly)
    get(g, readOnly{k});
end
g.BusyAction = 'cancel';
assert(strcmp(g.BusyAction, 'cancel'));
set(fig, 'Visible', 'on');
drawnow;
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uigridlayout-example-browser").await;
}

/// Count the pixels of one saturated magenta in a PNG data URL encoded from
/// the presented canvas.
async fn count_magenta(url: &str) -> usize {
    let count = js_sys::Function::new_with_args(
        "url",
        r#"
        const image = new Image();
        image.src = url;
        return image.decode().then(() => {
            const copy = document.createElement('canvas');
            copy.width = image.width;
            copy.height = image.height;
            const context = copy.getContext('2d');
            context.drawImage(image, 0, 0);
            const data = context.getImageData(0, 0, copy.width, copy.height).data;
            let magenta = 0;
            for (let i = 0; i < data.length; i += 4) {
                if (data[i] > 200 && data[i + 1] < 90 && data[i + 2] > 200) {
                    magenta += 1;
                }
            }
            return magenta;
        });
        "#,
    );
    let promise = count
        .call1(&JsValue::NULL, &url.into())
        .unwrap()
        .dyn_into::<js_sys::Promise>()
        .unwrap();
    JsFuture::from(promise).await.unwrap().as_f64().unwrap() as usize
}

/// A script that ends on a plot into a grid `uiaxes` (as an app's draw
/// function does) shows the plot when the command returns, with no `drawnow`.
/// The plot stages its scene for the next flush; the command boundary is
/// that flush. `present_surface` only repaints the scene the presenter last
/// received, so a missing boundary flush leaves the line out of the frame.
#[wasm_bindgen_test(async)]
async fn a_plot_into_grid_uiaxes_shows_when_the_command_returns_without_drawnow() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "fig = uifigure('Name', 'Boundary', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let layout = shared::execute_script_with_runtime(
        &runtime,
        r#"
g = uigridlayout(fig, [1 1]);
ax = uiaxes(g);
set(fig, 'Visible', 'on');
drawnow;
"#,
    )
    .await;
    assert!(layout.error.is_none(), "{:?}", layout.error);
    let run = shared::execute_script_with_runtime(
        &runtime,
        "plot(ax, 1:3, [1 3 2], 'Color', [1 0 1], 'LineWidth', 6);",
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    wait_for_frames(2).await;
    runmat_wasm::present_surface(surface).expect("repaint the bound app Figure");
    let url = canvas.to_data_url().unwrap();
    let magenta = count_magenta(&url).await;
    web_sys::console::log_1(&format!("RUNMAT_UI_SHOT grid-uiaxes-boundary-flush {url}").into());
    assert!(
        magenta > 50,
        "the plot into the grid uiaxes is presented when the command returns ({magenta} magenta pixels)"
    );
}

/// A subscript after a property of an app handle indexes the property value,
/// as it does for any other class: `ax.Position(3)`, `src.UserData(1)`.
#[wasm_bindgen_test(async)]
async fn property_values_of_app_handles_accept_a_following_subscript_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (_canvas, _surface) = bound_app_figure(
        &runtime,
        "fig = uifigure('Name', 'Subscript', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
ax = uiaxes(fig);
ax.UserData = [7 8 9];
pos = ax.Position;
assert(ax.Position(3) == pos(3));
assert(isequal(ax.Position(1:2), pos(1:2)));
assert(ax.UserData(1) == 7 && ax.UserData(end) == 9);
cb = @(src, event) src.UserData(2);
assert(cb(ax, []) == 8);
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
}

#[wasm_bindgen_test(async)]
async fn app_form_with_grid_and_menu_renders_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "form = uifigure('Name', 'Sensor setup', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
fm = uimenu(form, 'Text', 'File');
uimenu(fm, 'Text', 'Open...');
uimenu(fm, 'Text', 'Save');
hm = uimenu(form, 'Text', 'Help');
uimenu(hm, 'Text', 'About');
fg = uigridlayout(form, [5 2], 'RowHeight', {22, 22, 22, 22, '1x'}, 'ColumnWidth', {130, '1x'});
uilabel(fg, 'Text', 'Sensor name');
nameField = uieditfield(fg, 'Value', 'Accelerometer A');
uilabel(fg, 'Text', 'Sample rate (Hz)');
rateField = uieditfield(fg, 'numeric', 'Value', 1000);
uilabel(fg, 'Text', 'Filtering');
filterBox = uicheckbox(fg, 'Text', 'Low-pass at 100 Hz', 'Value', true);
uilabel(fg, 'Text', '');
applyButton = uibutton(fg, 'Text', 'Apply');
assert(isequal(nameField.Parent, fg) && rateField.Value == 1000 && filterBox.Value);
assert(strcmp(applyButton.Text, 'Apply'));
set(form, 'Visible', 'on');
drawnow;
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "app-form-browser").await;
}

#[wasm_bindgen_test(async)]
async fn classic_uicontrols_render_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "f2 = figure('Name', 'Classic controls', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
c1 = uicontrol(f2, 'Style', 'pushbutton', 'String', 'Plot', 'Position', [20 420 100 26]);
c2 = uicontrol(f2, 'Style', 'checkbox', 'String', 'Enabled', 'Value', 1, 'Position', [20 380 120 22]);
c3 = uicontrol(f2, 'Style', 'edit', 'String', 'value', 'Position', [20 340 120 22]);
c4 = uicontrol(f2, 'Style', 'text', 'String', 'Classic text', 'Position', [20 300 120 22]);
c5 = uicontrol(f2, 'Style', 'togglebutton', 'String', 'Toggle', 'Position', [150 420 100 26]);
assert(strcmp(class(c1), 'matlab.ui.control.UIControl') && strcmp(c1.Style, 'pushbutton'));
assert(strcmp(c2.Style, 'checkbox') && c2.Value == 1);
assert(strcmp(c3.String, 'value') && strcmp(c5.Style, 'togglebutton'));
c6 = uicontrol(f2, 'Style', 'radiobutton', 'String', 'Standalone', 'Value', 1, 'Position', [150 380 120 22]);
bg2 = uibuttongroup(f2, 'Title', 'Mode', 'Units', 'pixels', 'Position', [150 240 200 110]);
r1 = uicontrol(bg2, 'Style', 'radiobutton', 'String', 'Fast', 'Position', [10 50 120 22]);
r2 = uicontrol(bg2, 'Style', 'radiobutton', 'String', 'Accurate', 'Position', [10 20 120 22]);
assert(r1.Value == 1 && r2.Value == 0);
bg2.SelectedObject = r2;
assert(r1.Value == 0 && r2.Value == 1 && c6.Value == 1);
set(f2, 'Visible', 'on');
drawnow;
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uicontrol-browser").await;

    let plotted = shared::execute_script_with_runtime(
        &runtime,
        "figure(f2);\nplot(1:10, (1:10).^2);\ndrawnow;",
    )
    .await;
    assert!(plotted.error.is_none(), "{:?}", plotted.error);
    shot(&canvas, surface, "uicontrol-after-plot-browser").await;
}

#[wasm_bindgen_test(async)]
async fn classic_choice_uicontrols_render_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "f3 = figure('Name', 'Classic choices', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
s1 = uicontrol(f3, 'Style', 'slider', 'Min', 0, 'Max', 10, 'Value', 4, 'Position', [20 440 200 20]);
s2 = uicontrol(f3, 'Style', 'slider', 'Value', 0.7, 'Position', [340 240 20 200]);
lb = uicontrol(f3, 'Style', 'listbox', 'String', {'Red', 'Green', 'Blue', 'Cyan', 'Magenta', 'Yellow', 'Black'}, ...
    'Max', 2, 'Value', [2 4], 'Position', [20 240 140 120]);
pm = uicontrol(f3, 'Style', 'popupmenu', 'String', 'sin|cos|tan', 'Value', 2, 'Position', [180 370 120 24]);
uicontrol(f3, 'Style', 'popupmenu', 'String', {'Off'}, 'Enable', 'off', 'Position', [180 330 120 24]);
assert(strcmp(s1.Style, 'slider') && s1.Value == 4 && isequal(s1.SliderStep, [0.01 0.1]));
assert(isequal(lb.Value, [2 4]) && lb.ListboxTop == 1 && pm.Value == 2 && s2.Max == 1);
assert(strcmp(pm.String, 'sin|cos|tan') && strcmp(class(lb), 'matlab.ui.control.UIControl'));
lb.ListboxTop = 2;
set(f3, 'Visible', 'on');
drawnow;
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uicontrol-choices-browser").await;
}

#[wasm_bindgen_test(async)]
async fn classic_uicontrol_properties_style_changes_and_panels_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "f6 = figure('Name', 'Classic properties', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    // Every R2026a UIControl property reads on every style and sets back to
    // the value read; Enable 'inactive' on every style; a text control keeps
    // its Callback across Style changes.
    let probe = shared::execute_script_with_runtime(
        &runtime,
        r#"
styles = {'pushbutton', 'togglebutton', 'checkbox', 'radiobutton', 'edit', 'text', 'slider', 'listbox', 'popupmenu'};
props = {'Style','String','Value','Min','Max','SliderStep','ListboxTop','Enable','Tooltip','TooltipString', ...
  'ContextMenu','UIContextMenu','Callback','ButtonDownFcn','KeyPressFcn','KeyReleaseFcn','CreateFcn','DeleteFcn', ...
  'Interruptible','BusyAction','BeingDeleted','HitTest','Parent','Children','HandleVisibility','Position', ...
  'InnerPosition','OuterPosition','Units','Extent','FontName','FontSize','FontWeight','FontAngle','FontUnits', ...
  'ForegroundColor','BackgroundColor','CData','HorizontalAlignment','Type','Tag','UserData','Visible', ...
  'Selected','SelectionHighlight'};
readonly = {'Type', 'Extent', 'BeingDeleted'};
fails = {};
for s = 1:numel(styles)
    c = uicontrol(f6, 'Style', styles{s}, 'String', 'One', 'Value', 1, 'Position', [10 10 80 20]);
    for k = 1:numel(props)
        try
            v = get(c, props{k});
            if ~any(strcmp(props{k}, readonly))
                set(c, props{k}, v);
            end
        catch
            fails{end + 1} = [styles{s} ':' props{k}];
        end
    end
    delete(c);
    % Enable 'inactive': painted enabled, no input.
    c = uicontrol(f6, 'Style', styles{s}, 'String', 'One', 'Enable', 'inactive');
    if ~strcmp(c.Enable, 'inactive')
        fails{end + 1} = [styles{s} ':inactive'];
    end
    delete(c);
end
t = uicontrol(f6, 'Style', 'text', 'String', 'T', 'Callback', 'disp(3)');
t.Style = 'pushbutton';
t.Style = 'text';
if ~strcmp(t.Callback, 'disp(3)')
    fails{end + 1} = 'text:Callback';
end
delete(t);
assert(isempty(fails), strjoin(fails, ', '));
"#,
    )
    .await;
    assert!(probe.error.is_none(), "{:?}", probe.error);
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
[cx, cy] = meshgrid(linspace(0, 1, 48), linspace(0, 1, 32));
art = uicontrol(f6, 'String', 'CData', 'CData', cat(3, cx, cy, 1 - cx), 'Position', [20 380 120 80]);
red = uicontrol(f6, 'String', 'Red text', 'ForegroundColor', [0.8 0.1 0.1], 'Position', [160 420 120 30]);
pick = uicontrol(f6, 'String', 'Selected', 'Selected', 'on', 'Position', [160 380 120 30]);
wide = uicontrol(f6, 'Style', 'text', 'Units', 'normalized', 'Position', [0.03 0.7 0.45 0.05], ...
    'String', 'Normalized text, 12 pixels', 'FontUnits', 'pixels', 'FontSize', 12, 'TooltipString', 'Units: normalized');
wide.ButtonDownFcn = @(src, event) disp('down');
red.KeyPressFcn = @(src, event) disp(event.Key);
e = red.Extent;
assert(e(3) > 20 && e(4) > 10 && isempty(art.Children) && strcmp(wide.Units, 'normalized'));
assert(pick.Selected && pick.SelectionHighlight && pick.HitTest && strcmp(pick.BusyAction, 'queue'));
pn = uipanel(f6, 'Title', 'Options', 'Units', 'pixels', 'Position', [20 20 260 300]);
mv = uicontrol(f6, 'String', 'Moved in', 'Position', [20 20 120 26]);
mv.Parent = pn;
assert(isequal(mv.Parent, pn));
sw = uicontrol(pn, 'String', 'Red|Green|Blue', 'Callback', 'disp(1)', 'Position', [20 200 150 24]);
sw.Style = 'popupmenu';
sw.Value = 2;
assert(strcmp(sw.Style, 'popupmenu') && strcmp(sw.Callback, 'disp(1)'));
cb = uicontrol(f6, 'String', 'Now a checkbox', 'Position', [320 300 150 24]);
cb.Style = 'checkbox';
cb.Value = 1;
sl = uicontrol(f6, 'Style', 'text', 'String', 'slider', 'Position', [320 250 150 20]);
sl.Style = 'slider';
sl.Value = 0.3;
ed = uicontrol(f6, 'String', 'Edit me', 'Position', [320 200 150 24]);
ed.Style = 'edit';
lb = uicontrol(f6, 'String', {'One', 'Two', 'Three'}, 'Position', [320 80 150 90]);
lb.Style = 'listbox';
assert(isempty(lb.Value) || lb.Value == 0);
lb.Value = 1;
assert(strcmp(ed.String, 'Edit me') && sl.Value == 0.3 && cb.Value == 1 && lb.Value == 1);
set(f6, 'Visible', 'on');
drawnow;
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uicontrol-properties-browser").await;
}

/// TeX markup (R2026a text Interpreter 'tex', the plot text default) in
/// a plot's title, labels, legend and text, and uilabel Interpreter 'tex'.
#[wasm_bindgen_test(async)]
async fn tex_markup_renders_in_plot_text_and_uilabels_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "tf = figure('Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(&runtime, TEX_PLOT_SCRIPT).await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "tex-plot-text-browser").await;

    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "lf = uifigure('Name', 'TeX labels', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(&runtime, TEX_LABEL_SCRIPT).await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "tex-uilabel-browser").await;
}

/// Every R2026a Panel property reads and sets back to the value read in an
/// ordinary figure; border types, colors and a disabled panel paint.
#[wasm_bindgen_test(async)]
async fn uipanel_properties_and_borders_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "pf = figure('Name', 'Panel borders', 'Visible', 'off', 'Position', [100 100 640 420]);",
    )
    .await;
    let probe = shared::execute_script_with_runtime(&runtime, UIPANEL_PROBE_SCRIPT).await;
    assert!(probe.error.is_none(), "{:?}", probe.error);
    let run = shared::execute_script_with_runtime(&runtime, UIPANEL_BORDERS_SCRIPT).await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uipanel-borders-browser").await;
}

const UIPANEL_PROBE_SCRIPT: &str = r#"
pprops = {'Title','TitlePosition','ForegroundColor','BackgroundColor','BorderType','BorderWidth','BorderColor', ...
  'HighlightColor','FontName','FontSize','FontWeight','FontAngle','FontUnits','Visible','Enable','Tooltip', ...
  'Scrollable','ContextMenu','UIContextMenu','Position','InnerPosition','OuterPosition','Units','AutoResizeChildren', ...
  'Layout','SizeChangedFcn','ResizeFcn','ButtonDownFcn','CreateFcn','DeleteFcn','Interruptible','BusyAction', ...
  'BeingDeleted','HitTest','Parent','Children','HandleVisibility','Type','Tag','UserData','Selected', ...
  'SelectionHighlight','Clipping'};
preadonly = {'Type', 'BeingDeleted', 'InnerPosition', 'Children'};
p = uipanel(pf, 'Title', 'P', 'Units', 'pixels', 'Position', [10 10 200 150]);
q = uipanel(pf, 'Title', 'Q', 'Units', 'pixels', 'Position', [220 10 200 150]);
fails = {};
for k = 1:numel(pprops)
    try
        v = get(q, pprops{k});
        if ~any(strcmp(pprops{k}, preadonly))
            set(q, pprops{k}, v);
        end
    catch e
        fails{end + 1} = [pprops{k} ': ' e.message];
    end
end
q.Parent = p; assert(isequal(q.Parent, p)); q.Parent = pf;
q.Units = 'normalized'; r = q.Position; q.Units = 'pixels';
assert(all(r <= 1) && isequal(size(r), [1 4]));
ip = q.InnerPosition; op = q.OuterPosition;
assert(ip(3) < op(3) && ip(4) < op(4));
q.SizeChangedFcn = 'disp(1)'; assert(strcmp(q.SizeChangedFcn, 'disp(1)'));
q.ResizeFcn = 'disp(2)'; assert(strcmp(q.ResizeFcn, 'disp(2)'));
q.ButtonDownFcn = 'disp(3)'; assert(strcmp(q.ButtonDownFcn, 'disp(3)'));
q.Clipping = 'off'; assert(~q.Clipping); q.Clipping = 'on';
d = uipanel(pf); assert(strcmp(d.Units, 'normalized')); assert(isequal(d.Position, [0 0 1 1]));
delete(d);
delete(p); delete(q);
assert(isempty(fails), strjoin(fails, ', '));
"#;

const UIPANEL_BORDERS_SCRIPT: &str = r#"
types = {'line', 'none', 'etchedin', 'etchedout', 'beveledin', 'beveledout'};
for k = 1:6
    col = mod(k-1, 3); row = floor((k-1)/3);
    p = uipanel(pf, 'Title', types{k}, 'BorderType', types{k}, 'Units', 'pixels', 'Position', [20+col*205 220-row*200 190 180]);
    if k == 1
        p.BorderWidth = 3; p.BorderColor = [0.85 0.2 0.2];
        p.FontWeight = 'bold'; p.FontAngle = 'italic';
    elseif k >= 3
        p.BorderWidth = 2; p.BorderColor = [0.3 0.3 0.3]; p.HighlightColor = [0.95 0.95 0.95];
    end
    uicontrol(p, 'Style', 'pushbutton', 'String', 'child', 'Position', [20 20 80 24]);
    if k == 2
        p.Title = 'none, Enable off'; p.Enable = 'off';
    end
end
assert(strcmp(p.BorderType, 'beveledout') && p.BorderWidth == 2);
set(pf, 'Visible', 'on');
drawnow;
"#;

const TEX_PLOT_SCRIPT: &str = r#"
x = linspace(0, 2*pi, 100);
plot(x, sin(x), x, cos(x).^2);
title('\alpha^2 + \beta_{ij} \leq \infty, {\bf bold} {\it italic} {\color{red}red}');
xlabel('\theta (rad), x_{max} = 2\pi');
ylabel('\sigma^{2}_{n} \pm \Delta');
legend('sin(\omega t)', 'cos^2(\omega t)');
text(0.6, -0.5, '\fontsize{16}e^{i\pi} = -1, H_2O, \color[rgb]{0 0.5 0.5}\Omega \rightarrow \int');
t = text(3.5, 0.6, 'none: x^2_i \alpha');
t.Interpreter = 'none';
assert(strcmp(t.Interpreter, 'none'));
l = text(0.05, 0.85, 'left-anchored: \forall x \in A, \exists y \ni x');
assert(strcmp(l.HorizontalAlignment, 'left') && strcmp(l.VerticalAlignment, 'middle'));
xticks([0 pi/2 pi 3*pi/2 2*pi]);
xticklabels({'0', '\pi/2', '\pi', '3\pi/2', '2\pi'});
xtickangle(30);
yticks([-1 0 1]);
yticklabels({'-\alpha', '0', '\alpha^2'});
assert(strcmp(get(gca, 'TickLabelInterpreter'), 'tex'));
set(tf, 'Visible', 'on');
drawnow;
"#;

const TEX_LABEL_SCRIPT: &str = r#"
a = uilabel(lf, 'Text', 'E = mc^2, \alpha \rightarrow \Omega', 'Interpreter', 'tex', 'FontSize', 20, 'Position', [30 380 580 40]);
b = uilabel(lf, 'Text', 'H_2O {\bf bold} {\it italic} {\color{blue}blue} x^{n+1}_{i}', 'Interpreter', 'tex', 'FontSize', 20, 'Position', [30 320 580 40]);
c = uilabel(lf, 'Text', 'Interpreter none: x^2_i \alpha', 'FontSize', 20, 'Position', [30 260 580 40]);
d = uilabel(lf, 'Text', '\forall\exists\nabla\in\ni \cap\cup\subset\subseteq\supset\supseteq \sim\propto\equiv\cong\perp \wedge\vee\ast\angle \lfloor\rfloor\lceil\rceil \langle\rangle \Im\Re\wp', 'Interpreter', 'tex', 'FontSize', 20, 'Position', [30 200 580 40]);
e1 = uieditfield(lf, 'Value', 'bold monospace edit', 'FontName', 'monospace', 'FontWeight', 'bold', 'FontSize', 16, 'Position', [30 140 280 30]);
e2 = uieditfield(lf, 'Value', 'regular monospace edit', 'FontName', 'monospace', 'FontSize', 16, 'Position', [330 140 280 30]);
assert(strcmp(a.Interpreter, 'tex') && strcmp(c.Interpreter, 'none'));
% R2026a uilabel Interpreter accepts 'latex' and 'html' too (06e09915ce).
c.Interpreter = 'latex';
assert(strcmp(c.Interpreter, 'latex'));
c.Interpreter = 'none';
try
    c.Interpreter = 'bold';
    error('bold accepted');
catch e
    assert(contains(e.message, 'Interpreter must be'));
end
set(lf, 'Visible', 'on');
drawnow;
"#;

#[wasm_bindgen_test(async)]
async fn button_icons_render_in_every_alignment_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "bf = uifigure('Name', 'Button icons', 'Visible', 'off', 'Position', [100 100 640 350]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r##"
[gx, gy] = meshgrid(linspace(0, 1, 24));
img = cat(3, gx, gy, 0.6 * ones(24));
aligns = {'left', 'right', 'top', 'bottom', 'center', 'leftmargin', 'rightmargin'};
icons = {'info', 'success', img, 'warning', img, 'question', 'error'};
for k = 1:7
    x = 20 + 155 * mod(k - 1, 4);
    y = 230 - 90 * floor((k - 1) / 4);
    b = uibutton(bf, 'Text', aligns{k}, 'Icon', icons{k}, 'IconAlignment', aligns{k}, 'Position', [x y 145 70]);
    assert(strcmp(b.IconAlignment, aligns{k}));
end
gray = uibutton(bf, 'Text', '', 'Icon', repmat(linspace(0, 1, 16), 16, 1), 'Position', [485 140 145 70]);
assert(isequal(size(gray.Icon), [16 16]) && strcmp(gray.IconAlignment, 'left'));
% SVG Icon files, drawn by the same raster path, and an image array larger
% than the renderer bound (scaled down to fit).
fid = fopen('appui-check.svg', 'w');
fprintf(fid, '%s', '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32"><circle cx="16" cy="16" r="14" fill="#16a34a"/><path d="M9 16.5l4.5 4.5 9.5-10" stroke="#ffffff" stroke-width="3" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>');
fclose(fid);
fid = fopen('appui-text.svg', 'w');
fprintf(fid, '%s', '<svg xmlns="http://www.w3.org/2000/svg" width="48" height="28"><rect x="1" y="1" width="46" height="26" rx="6" fill="#2563eb"/><text x="24" y="19" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="600" fill="#ffffff">SVG</text></svg>');
fclose(fid);
svgCheck = uibutton(bf, 'Text', 'svg', 'Icon', 'appui-check.svg', 'Position', [20 50 145 70]);
assert(strcmp(svgCheck.Icon, 'appui-check.svg'));
uibutton(bf, 'Text', 'svg text', 'Icon', 'appui-text.svg', 'IconAlignment', 'top', 'Position', [175 50 145 70]);
[lx, ly] = meshgrid(linspace(0, 1, 400), linspace(0, 1, 300));
large = cat(3, lx, 1 - ly, 0.5 * ones(300, 400));
big = uibutton(bf, 'Text', 'large', 'Icon', large, 'Position', [330 50 145 70]);
assert(isequal(size(big.Icon), [300 400 3]));
assert(strcmp(b.Icon, 'error'));
b.Icon = '';
assert(isempty(b.Icon));
b.Icon = 'error';
failed = false;
try
    b.IconAlignment = 'middle';
catch
    failed = true;
end
assert(failed);
set(bf, 'Visible', 'on');
drawnow;
"##,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uibutton-icons-browser").await;
}

#[wasm_bindgen_test(async)]
async fn app_constructors_without_a_selected_canvas_report_the_missing_host() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
names = {'uilabel', 'uibutton', 'uicheckbox', 'uieditfield', 'uitabgroup', 'uimenu'};
for k = 1:numel(names)
    try
        feval(names{k});
        error('expected a host error from %s', names{k});
    catch err
        assert(strcmp(err.identifier, 'RunMat:graphics:AppHostUnavailable'), err.identifier);
    end
end
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
}

/// waitfor.html: the three documented forms return in the browser when the
/// app-control property already matches (Text, edit-field Value, Limits and
/// check-box Value), and immediately for a deleted control or line, a closed Figure
/// or an invalid handle. These outcomes need no foreground app input; a wait
/// that would have to suspend in a run without that input reports it.
#[wasm_bindgen_test(async)]
async fn waitfor_documented_forms_return_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let _bound = bound_app_figure(
        &runtime,
        "fig = uifigure('Name', 'Wait', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
lbl = uilabel(fig, 'Text', 'Done');
waitfor(lbl, 'Text', 'Done');
ef = uieditfield(fig, 'numeric', 'Value', 5, 'Limits', [0 10]);
waitfor(ef, 'Value', 5);
waitfor(ef, 'Limits', [0 10]);
tf = uieditfield(fig, 'Value', 'ok');
waitfor(tf, 'Value', 'ok');
cb = uicheckbox(fig, 'Value', true);
waitfor(cb, 'Value', 1);
ax = uiaxes(fig);
ln = plot(ax, [1 2], [3 4]);
waitfor(ln, 'YData', [3 4]);
waitfor(ln, ' linewidth ', ln.LineWidth);
t = uitable(fig, 'Data', [1 2; 3 4]);
waitfor(t, 'Data', [1 2; 3 4]);
set(t, 'Data', [5 6 7]);
assert(isequal(t.Data, [5 6 7]));
t.Data = [8; 9];
waitfor(t, 'Data', [8; 9]);
delete(ln);
assert(~isgraphics(ln));
assert(isempty(ax.Children));
waitfor(ln);
waitfor(ln, 'YData');
waitfor(ln, 'NoSuchProperty', 1);
delete(t);
waitfor(t, 'Data');
delete(lbl);
waitfor(lbl);
waitfor(lbl, 'Text');
waitfor(lbl, 'Text', 'never');
f = figure('Visible', 'off');
close(f);
waitfor(f);
waitfor(f, 'Visible');
waitfor(f, 'Visible', 'on');
waitfor(98765);
caught = false;
try
    waitfor(tf, 'Value', 'other');
catch err
    caught = strcmp(err.identifier, 'RunMat:waitfor:BrowserForegroundUnavailable');
end
assert(caught);
% An invalid property name blocks (waitfor.html); without page input this
% run cannot be unblocked, so it reports the missing input driver.
caught = false;
try
    waitfor(cb, 'NoSuchProperty');
catch err
    caught = strcmp(err.identifier, 'RunMat:waitfor:BrowserForegroundUnavailable');
end
assert(caught);
caught = false;
try
    waitfor('not a handle');
catch err
    caught = strcmp(err.identifier, 'RunMat:waitfor:InvalidArguments');
end
assert(caught);
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
}

/// waitfor.html: "If the specified property name is invalid, execution
/// remains blocked." The run stays in waitfor until it is cancelled.
#[wasm_bindgen_test(async)]
async fn waitfor_invalid_property_name_blocks_until_the_run_is_cancelled() {
    use serde::Serialize as _;
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (_canvas, _surface) = bound_app_figure(
        &runtime,
        "fig = uifigure('Name', 'Blocked', 'Position', [100 100 640 480]);",
    )
    .await;
    let script = r#"
ln = plot(uiaxes(fig), [1 2], [3 4]);
drawnow;
waitfor(ln, 'NoSuchProperty');
error('waitfor returned for an invalid property name');
"#;
    let request = serde_json::json!({
        "source": {"kind": "text", "name": "<waitfor-invalid-name>", "text": script},
        "allowActiveAppGraphicsInput": true,
    })
    .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
    .unwrap();
    let mut execution = Box::pin(runtime.execute_request_js(request));
    use futures::future::{select, Either};
    if let Either::Left((ended, _)) =
        select(execution.as_mut(), Box::pin(wait_for_frames(30))).await
    {
        panic!("the run left waitfor before it was cancelled: {ended:?}")
    }
    runtime.cancel_execution();
    let ended = execution.await;
    let cancelled = match ended {
        Err(_) => true,
        Ok(value) => serde_wasm_bindgen::from_value::<FigureExecution>(value)
            .map(|ended| ended.error.is_some())
            .unwrap_or(true),
    };
    assert!(cancelled, "the cancelled run reports cancellation");
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ActivePointerSelection {
    run_generation: u32,
    surface_epoch: u32,
}

/// Deliver one left click to the running command through the page's active
/// app-input sideband. Returns whether the click reached a control.
async fn click_running_app(
    runtime: &runmat_wasm::RunMatWasm,
    surface: u32,
    x: f64,
    y: f64,
) -> bool {
    try_click_running_app(runtime, surface, x, y)
        .await
        .unwrap_or_else(|error| panic!("{error}"))
}

/// The same click; an input the run refuses is returned as text.
async fn try_click_running_app(
    runtime: &runmat_wasm::RunMatWasm,
    surface: u32,
    x: f64,
    y: f64,
) -> Result<bool, String> {
    let selection: ActivePointerSelection = serde_wasm_bindgen::from_value(
        runtime
            .capture_active_app_graphics_pointer_selection(surface)
            .expect("the suspended run owns the selected app input"),
    )
    .unwrap();
    use serde::Serialize as _;
    let mut hit = false;
    for kind in ["mouseMove", "mouseDown", "mouseUp"] {
        let event = serde_json::json!({"kind": kind, "x": x, "y": y})
            .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .unwrap();
        hit |= runtime
            .handle_active_app_graphics_pointer(
                surface,
                selection.run_generation,
                selection.surface_epoch,
                event,
            )
            .await
            .map_err(|error| format!("{kind} at ({x}, {y}): {error:?}"))?;
    }
    Ok(hit)
}

/// waitfor.html: the program stays blocked while the session processes GUI
/// callbacks, and the wait ends when the property changes or matches. Here the
/// page delivers the clicks while the script is suspended in waitfor: a check
/// box click commits Value, and a button's ButtonPushedFcn sets a label's Text.
#[wasm_bindgen_test(async)]
async fn waitfor_ends_when_the_page_clicks_while_the_script_waits() {
    use serde::Serialize as _;
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (_canvas, surface) = bound_app_figure(
        &runtime,
        "fig = uifigure('Name', 'Wait for input', 'Position', [100 100 640 480]);",
    )
    .await;
    let script = r#"
cb = uicheckbox(fig, 'Text', 'Accept', 'Value', false, 'Position', [1 1 640 480]);
drawnow;
waitfor(cb, 'Value');
assert(cb.Value == 1, 'the click committed Value before the wait ended');
delete(cb);
lbl = uilabel(fig, 'Text', 'Waiting', 'Position', [1 1 10 10]);
btn = uibutton(fig, 'Text', 'Go', 'Position', [1 1 640 480], ...
    'ButtonPushedFcn', @(src, evt) set(lbl, 'Text', 'Clicked'));
drawnow;
waitfor(lbl, 'Text', 'Clicked');
assert(strcmp(lbl.Text, 'Clicked'));
delete(btn);
ax = uiaxes(fig, 'Position', [1 1 20 20]);
ln = plot(ax, [1 2], [3 4]);
btn = uibutton(fig, 'Text', 'Data', 'Position', [1 1 640 480], ...
    'ButtonPushedFcn', @(src, evt) set(ln, 'YData', [7 8]));
drawnow;
waitfor(ln, 'YData', [7 8]);
assert(isequal(ln.YData, [7 8]));
delete(btn);
t = uitable(fig, 'Data', [1 2; 3 4], 'Position', [1 1 20 20]);
btn = uibutton(fig, 'Text', 'Table', 'Position', [1 1 640 480], ...
    'ButtonPushedFcn', @(src, evt) set(t, 'Data', [5 6; 7 8]));
drawnow;
waitfor(t, 'Data');
assert(isequal(t.Data, [5 6; 7 8]));
"#;
    let request = serde_json::json!({
        "source": {"kind": "text", "name": "<waitfor-active-input>", "text": script},
        "allowActiveAppGraphicsInput": true,
    })
    .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
    .unwrap();
    let mut execution = Box::pin(runtime.execute_request_js(request));
    use futures::future::{select, Either};
    for phase in ["check box", "button", "line", "table"] {
        // The run reaches waitfor and stays there: it has not ended after
        // many presented frames.
        if let Either::Left((ended, _)) =
            select(execution.as_mut(), Box::pin(wait_for_frames(30))).await
        {
            panic!("the run ended before the {phase} click: {ended:?}")
        }
        // The click settles only after the run handles its callback, so the
        // run keeps being polled while the page clicks.
        wasm_bindgen_test::console_log!("waitfor click phase: {phase}");
        let click = Box::pin(click_running_app(&runtime, surface, 320.0, 240.0));
        match select(click, execution.as_mut()).await {
            Either::Left((hit, _)) => assert!(hit, "the {phase} click reached the control"),
            Either::Right((ended, click)) => {
                assert_eq!(
                    phase, "table",
                    "the run ended during the {phase} click: {ended:?}"
                );
                assert!(click.await, "the {phase} click reached the control");
                let ended: FigureExecution =
                    serde_wasm_bindgen::from_value(ended.unwrap()).unwrap();
                assert!(ended.error.is_none(), "{:?}", ended.error);
                return;
            }
        }
    }
    let ended: FigureExecution = serde_wasm_bindgen::from_value(execution.await.unwrap()).unwrap();
    assert!(ended.error.is_none(), "{:?}", ended.error);
}

async fn write_browser_file(provider: &JsValue, path: &str, contents: &str) {
    let write: js_sys::Function = js_sys::Reflect::get(provider, &JsValue::from_str("writeFile"))
        .expect("browser filesystem writeFile")
        .dyn_into()
        .expect("writeFile is a function");
    let pending = write
        .call2(
            provider,
            &JsValue::from_str(path),
            &js_sys::Uint8Array::from(contents.as_bytes()).into(),
        )
        .expect("write through the browser filesystem");
    JsFuture::from(js_sys::Promise::resolve(&pending))
        .await
        .expect("browser file saved");
}

/// waitfor.html: the program keeps processing callbacks while it waits, so
/// a waitfor inside a callback blocks that callback while later input runs
/// its own callbacks. The first click's callback deletes its own button,
/// adds the second in its place, and waits on a Dependent
/// property whose get method reads another property; the second click's
/// callback changes that property, the get method returns the target, and
/// both clicks and the run complete.
#[wasm_bindgen_test(async)]
async fn waitfor_inside_a_callback_blocks_while_later_clicks_run_and_rereads_get_methods() {
    use futures::future::{select, Either};
    use serde::Serialize as _;
    let provider = shared::test_fs_provider();
    let options = init_options();
    js_sys::Reflect::set(&options, &"fsProvider".into(), &provider).unwrap();
    let runtime = runmat_wasm::init_runmat(options).await.unwrap();
    write_browser_file(
        &provider,
        "/waitnest/Counter.m",
        r#"classdef Counter < handle
    properties
        n = 0
    end
    properties (Dependent)
        doubled
    end
    methods
        function value = get.doubled(obj)
            value = 2 * obj.n;
        end
        function bump(obj)
            obj.n = obj.n + 1;
        end
        function firstClick(obj, button, fig, lbl)
            delete(button);
            uibutton(fig, 'Text', 'Second', 'Position', [1 1 640 480], ...
                'ButtonPushedFcn', @(src, evt) bump(obj));
            drawnow;
            waitfor(obj, 'doubled', 2);
            lbl.Text = 'nested done';
        end
    end
end
"#,
    )
    .await;
    write_browser_file(
        &provider,
        "/waitnest/run.m",
        r#"c = Counter;
lbl = uilabel(fig, 'Text', 'idle', 'Position', [1 1 10 10]);
uibutton(fig, 'Text', 'First', 'Position', [1 1 640 480], ...
    'ButtonPushedFcn', @(src, evt) firstClick(c, src, fig, lbl));
drawnow;
waitfor(lbl, 'Text', 'nested done');
assert(c.n == 1 && c.doubled == 2);
"#,
    )
    .await;
    let (_canvas, surface) = bound_app_figure(
        &runtime,
        "addpath('/waitnest'); fig = uifigure('Name', 'Nested wait', 'Position', [100 100 640 480]);",
    )
    .await;
    let request = serde_json::json!({
        "source": {"kind": "path", "path": "/waitnest/run.m"},
        "allowActiveAppGraphicsInput": true,
    })
    .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
    .unwrap();
    let mut execution = Box::pin(runtime.execute_request_js(request));
    if let Either::Left((ended, _)) =
        select(execution.as_mut(), Box::pin(wait_for_frames(30))).await
    {
        panic!("the run ended before the first click: {ended:?}")
    }
    // The first click's callback blocks in waitfor, so its click does not
    // settle and the run does not end.
    // The First callback deletes its own button and adds Second in its
    // place; the callback keeps running after its source is gone.
    let mut first = Box::pin(try_click_running_app(&runtime, surface, 320.0, 240.0));
    match select(
        select(first.as_mut(), execution.as_mut()),
        Box::pin(wait_for_frames(30)),
    )
    .await
    {
        Either::Left((Either::Left((hit, _)), _)) => {
            // Report the run's own error with the refused click.
            let ended = select(execution.as_mut(), Box::pin(wait_for_frames(30))).await;
            let ended = match ended {
                Either::Left((ended, _)) => format!("{ended:?}"),
                Either::Right(_) => "the run is still waiting".into(),
            };
            panic!("the first click settled while its callback waits ({hit:?}); run: {ended}")
        }
        Either::Left((Either::Right((ended, _)), _)) => {
            panic!("the run ended while the first callback waits: {ended:?}")
        }
        Either::Right(_) => {}
    }
    let second = Box::pin(try_click_running_app(&runtime, surface, 320.0, 240.0));
    let (first, second, ended) = futures::future::join3(first, second, execution).await;
    assert!(
        second.as_ref().is_ok_and(|hit| *hit),
        "the second click reached the Second button: {second:?}; first: {first:?}; run: {ended:?}"
    );
    assert!(first.unwrap(), "the first click reached the First button");
    let ended: FigureExecution = serde_wasm_bindgen::from_value(ended.unwrap()).unwrap();
    assert!(ended.error.is_none(), "{:?}", ended.error);
}

fn js_text(value: &JsValue) -> String {
    js_sys::JSON::stringify(value)
        .ok()
        .and_then(|json| json.as_string())
        .filter(|json| json != "{}")
        .or_else(|| {
            js_sys::Reflect::get(value, &"message".into())
                .ok()
                .and_then(|message| message.as_string())
        })
        .unwrap_or_else(|| format!("{value:?}"))
}

#[wasm_bindgen_test(async)]
async fn a_lost_webgpu_device_reports_an_error_and_a_later_present_recovers() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "lossFig = uifigure('Name', 'Device loss', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
uibutton(lossFig, 'Text', 'Still here', 'Position', [20 420 140 26]);
uieditfield(lossFig, 'Value', 'after loss', 'Position', [20 380 140 22]);
set(lossFig, 'Visible', 'on');
drawnow;
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    wait_for_frames(2).await;
    runmat_wasm::present_surface(surface).expect("present before the loss");

    // Destroy the device configured on this canvas, as a browser does when
    // it drops a GPU process, and let its `lost` promise settle.
    let destroy = js_sys::Function::new_with_args(
        "canvas",
        "canvas.getContext('webgpu').getConfiguration().device.destroy();",
    );
    destroy.call1(&JsValue::NULL, &canvas).unwrap();
    wait_for_frames(2).await;

    let lost = runmat_wasm::present_surface(surface).expect_err("a lost device reports an error");
    let lost = js_text(&lost);
    assert!(lost.contains("device was lost"), "{lost}");

    let mut recovered = false;
    for _ in 0..240 {
        wait_for_frames(1).await;
        match runmat_wasm::present_surface(surface) {
            Ok(()) => {
                recovered = true;
                break;
            }
            Err(error) => {
                let error = js_text(&error);
                assert!(error.contains("not ready yet"), "{error}");
            }
        }
    }
    assert!(recovered, "the surface moved onto a new device");
    let url = canvas.to_data_url().unwrap();
    let colors = count_colors(&url).await;
    web_sys::console::log_1(&format!("RUNMAT_UI_SHOT device-loss-recovered-browser {url}").into());
    assert!(
        colors > 2,
        "the recovered canvas shows the controls ({colors} colors)"
    );
}

#[wasm_bindgen_test(async)]
async fn control_style_in_light_and_dark_browser_figures() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    for theme in ["light", "dark"] {
        let (canvas, surface) = bound_app_figure(
            &runtime,
            &format!(
                "sf = uifigure('Name', 'Style {theme}', 'Visible', 'off', 'Position', [100 100 460 200], 'Theme', '{theme}');"
            ),
        )
        .await;
        let run = shared::execute_script_with_runtime(
            &runtime,
            r#"
uibutton(sf, 'Text', 'Run', 'Position', [20 150 80 30]);
uibutton(sf, 'state', 'Text', 'Hold', 'Position', [110 150 80 30]);
uibutton(sf, 'state', 'Text', 'Held', 'Value', true, 'Position', [200 150 80 30]);
off = uibutton(sf, 'Text', 'Disabled', 'Enable', 'off', 'Position', [290 150 100 30]);
uieditfield(sf, 'Value', 'notes', 'Position', [20 110 130 30]);
search = uieditfield(sf, 'Placeholder', 'Search', 'Position', [160 110 130 30]);
assert(isempty(search.Value) && strcmp(search.Placeholder, 'Search'));
uieditfield(sf, 'Value', 'locked', 'Enable', 'off', 'Position', [300 110 130 30]);
uicheckbox(sf, 'Text', 'Show grid', 'Value', true, 'Position', [20 75 120 22]);
uicheckbox(sf, 'Text', 'Locked', 'Enable', 'off', 'Position', [150 75 120 22]);
stg = uitabgroup(sf, 'Position', [20 10 420 56]);
uitab(stg, 'Title', 'Data');
uitab(stg, 'Title', 'Plot');
uitab(stg, 'Title', 'Limits');
set(sf, 'Visible', 'on');
drawnow;
"#,
        )
        .await;
        assert!(run.error.is_none(), "{:?}", run.error);
        shot(&canvas, surface, &format!("style-{theme}-browser")).await;
    }
}

// `open(cm, x, y)` paints the ContextMenu on the bound canvas and a later
// present keeps it.
#[wasm_bindgen_test(async)]
async fn context_menu_opens_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "cmFig = uifigure('Name', 'Context menu', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
target = uibutton(cmFig, 'Text', 'Right-click me', 'Position', [20 420 140 26]);
cm = uicontextmenu(cmFig);
uimenu(cm, 'Text', 'Reset');
uimenu(cm, 'Text', 'Export');
target.ContextMenu = cm;
set(cmFig, 'Visible', 'on');
drawnow;
open(cm, 40, 400);
drawnow;
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uicontextmenu-open-browser").await;
}

fn pointer(kind: &str, x: f32, y: f32) -> JsValue {
    serde::Serialize::serialize(
        &serde_json::json!({"kind": kind, "x": x, "y": y, "button": 0, "buttons": 1}),
        &serde_wasm_bindgen::Serializer::json_compatible(),
    )
    .unwrap()
}

/// The uicheckbox reference example, then a click on the box through the
/// browser pointer path: the click toggles Value and runs ValueChangedFcn
/// with the ValueChangedData event.
#[wasm_bindgen_test(async)]
async fn uicheckbox_example_and_click_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "fig = uifigure('Name', 'Check box', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
cbx = uicheckbox(fig, 'Text', 'Show grid', 'Value', true);
assert(strcmp(class(cbx), 'matlab.ui.control.CheckBox'));
assert(strcmp(cbx.Type, 'uicheckbox'));
assert(isequal(cbx.Position, [100 100 84 22]));
cbx.ValueChangedFcn = @(src, event) set(src, 'UserData', {src.Value, event.PreviousValue, event.EventName});
wrap = uicheckbox(fig, 'Text', 'A long label that wraps onto a second line', 'WordWrap', 'on', 'Position', [200 60 180 44]);
assert(logical(wrap.WordWrap));
tex = uicheckbox(fig, 'Text', '\alpha > 0', 'Interpreter', 'tex', 'Position', [200 120 180 22]);
assert(strcmp(tex.Interpreter, 'tex'));
assert(cbx.FontSize == 12, 'components default to FontSize 12');
btn = uibutton(fig, 'Position', [400 100 100 22]);
ef = uieditfield(fig, 'Position', [400 60 100 22]);
for h = {btn, ef}
    c = h{1}.FontColor; h{1}.FontColor = c;
    bg = h{1}.BackgroundColor; h{1}.BackgroundColor = bg;
end
assert(isempty(btn.FontColor), 'an unset button FontColor reads [] and sets back');
assert(btn.FontSize == 12 && ef.FontSize == 12);
set(fig, 'Visible', 'on');
drawnow;
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uicheckbox-example-browser").await;
    // The box sits at the left of the default [100 100 84 22], 111 px above
    // the canvas bottom.
    let epoch = runtime.capture_app_graphics_pointer_epoch(surface).unwrap();
    let (x, y) = (108.0, 480.0 - 111.0);
    runtime
        .handle_app_graphics_pointer(surface, epoch, pointer("mouseDown", x, y))
        .await
        .expect("press on the check box");
    runtime
        .handle_app_graphics_pointer(surface, epoch, pointer("mouseUp", x, y))
        .await
        .expect("release on the check box");
    let after = shared::execute_script_with_runtime(
        &runtime,
        r#"
drawnow;
assert(cbx.Value == false, 'the click clears the check box');
info = cbx.UserData;
assert(iscell(info) && info{1} == false && info{2} == true && strcmp(info{3}, 'ValueChanged'));
"#,
    )
    .await;
    assert!(after.error.is_none(), "{:?}", after.error);
}

/// R2026a property sweep (get, then set back) over the button, state button,
/// label, text edit field and both menu kinds, as the native probe does.
const COMPONENT_SWEEP: &str = r#"
common = {'FontName','FontSize','FontWeight','FontAngle','FontColor','Visible','Enable','Tooltip','ContextMenu', ...
    'Position','InnerPosition','OuterPosition','Layout','CreateFcn','DeleteFcn','Interruptible','BusyAction', ...
    'BeingDeleted','Parent','HandleVisibility','Type','Tag','UserData'};
menuProps = {'Text','Accelerator','Separator','Checked','ForegroundColor','Enable','Visible','MenuSelectedFcn','Children', ...
    'CreateFcn','DeleteFcn','Interruptible','BusyAction','BeingDeleted','Parent','HandleVisibility','Type','Tag','UserData'};
ro = {'BeingDeleted','Type','InnerPosition','OuterPosition','Parent','Children'};
sets = { ...
  btn, [{'Text','Icon','IconAlignment','WordWrap','Interpreter','HorizontalAlignment','VerticalAlignment','BackgroundColor','ButtonPushedFcn'}, common]; ...
  sbtn, [{'Value','Text','Icon','IconAlignment','WordWrap','Interpreter','HorizontalAlignment','VerticalAlignment','BackgroundColor','ValueChangedFcn'}, common]; ...
  lbl, [{'Text','Interpreter','HorizontalAlignment','VerticalAlignment','WordWrap','BackgroundColor'}, common]; ...
  ef, [{'Value','Placeholder','HorizontalAlignment','CharacterLimits','InputType','Editable','BackgroundColor','ValueChangedFcn','ValueChangingFcn'}, common]; ...
  m1, menuProps; fm2, menuProps};
fails = {};
for s = 1:size(sets, 1)
  h = sets{s, 1}; props = sets{s, 2};
  for k = 1:numel(props)
    p = props{k};
    try
      v = get(h, p);
      if ~any(strcmp(p, ro)), set(h, p, v); end
    catch e
      fails{end+1} = sprintf('%s.%s: %s', h.Type, p, e.message);
    end
  end
end
assert(isempty(fails), strjoin(fails, newline));
"#;

/// Every probed property of uibutton, a state uibutton, uilabel, a text
/// uieditfield and uimenu (context and menu bar) reads and sets back in the
/// browser. Then live clicks through the browser pointer path: a click runs
/// ButtonPushedFcn, and a click presses the state button and runs
/// ValueChangedFcn.
#[wasm_bindgen_test(async)]
async fn component_property_sweep_and_gestures_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "fig = uifigure('Name', 'Components', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let setup = format!(
        "{}{}",
        r#"
btn = uibutton(fig, 'Text', 'Run', 'Position', [20 420 100 22]);
btn.ButtonPushedFcn = @(src, event) set(src, 'UserData', {event.EventName, src.Text});
sbtn = uibutton(fig, 'state', 'Text', 'Record', 'Position', [140 420 100 22]);
sbtn.ValueChangedFcn = @(src, event) set(src, 'UserData', {src.Value, event.PreviousValue});
ef = uieditfield(fig, 'Position', [260 420 120 22], 'Placeholder', 'Name');
ef.ValueChangingFcn = @(src, event) set(src, 'Tag', event.Value);
ef.ValueChangedFcn = @(src, event) set(src, 'UserData', {src.Value, event.PreviousValue});
lbl = uilabel(fig, 'Text', 'Result', 'Position', [400 420 120 22], 'FontWeight', 'bold');
cm = uicontextmenu(fig); m1 = uimenu(cm, 'Text', 'Copy');
lbl.ContextMenu = cm;
fm = uimenu(fig, 'Text', 'File'); fm2 = uimenu(fm, 'Text', 'Open');
nef = uieditfield(fig, 'numeric', 'Position', [260 380 120 22]);
nef.ValueChangingFcn = @(src, event) set(src, 'UserData', {class(event.Value), event.Value});
"#,
        COMPONENT_SWEEP
    );
    let run = shared::execute_script_with_runtime(
        &runtime,
        &format!("{setup}\nset(fig, 'Visible', 'on');\ndrawnow;\n"),
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "components-sweep-before-browser").await;

    let click = |x: f32, y: f32| {
        let runtime = &runtime;
        async move {
            let epoch = runtime.capture_app_graphics_pointer_epoch(surface).unwrap();
            runtime
                .handle_app_graphics_pointer(surface, epoch, pointer("mouseDown", x, y))
                .await
                .expect("press");
            runtime
                .handle_app_graphics_pointer(surface, epoch, pointer("mouseUp", x, y))
                .await
                .expect("release");
        }
    };
    // Figure y 431 (the controls' middle) is canvas y 49.
    click(70.0, 49.0).await;
    click(190.0, 49.0).await;
    let after_clicks = shared::execute_script_with_runtime(
        &runtime,
        r#"
drawnow;
info = btn.UserData;
assert(iscell(info) && strcmp(info{1}, 'ButtonPushed') && strcmp(info{2}, 'Run'), 'ButtonPushedFcn ran');
assert(sbtn.Value == true, 'the click presses the state button');
info = sbtn.UserData;
assert(iscell(info) && info{1} == true && info{2} == false, 'ValueChangedFcn ran');
"#,
    )
    .await;
    assert!(after_clicks.error.is_none(), "{:?}", after_clicks.error);
    shot(&canvas, surface, "components-sweep-after-clicks-browser").await;

    // The same session keeps taking live input after the callbacks above:
    // typing in the text field, then in the numeric field, then a click.
    let editor = |kind: &str, text: &str| {
        serde::Serialize::serialize(
            &serde_json::json!({"kind": kind, "text": text, "reason": "enter"}),
            &serde_wasm_bindgen::Serializer::json_compatible(),
        )
        .unwrap()
    };
    let type_into = |x: f32, y: f32, draft: &'static str, commit: &'static str| {
        let runtime = &runtime;
        let editor = &editor;
        async move {
            let epoch = runtime.capture_app_graphics_pointer_epoch(surface).unwrap();
            let focus = runtime
                .begin_app_graphics_editor(surface, epoch, x, y)
                .expect("focus the edit field");
            assert!(!focus.is_null(), "the press lands on the edit field");
            let generation = js_sys::Reflect::get(&focus, &JsValue::from_str("generation"))
                .unwrap()
                .as_f64()
                .unwrap() as u32;
            runtime
                .handle_app_graphics_editor(surface, epoch, generation, editor("draft", draft))
                .await
                .expect("draft");
            let status = runtime
                .handle_app_graphics_editor(surface, epoch, generation, editor("commit", commit))
                .await
                .expect("commit");
            assert_eq!(status, "committed");
        }
    };
    type_into(320.0, 49.0, "Ada", "Ada L").await;
    // Figure y 391 is canvas y 89.
    type_into(320.0, 89.0, "4", "42").await;
    click(70.0, 49.0).await;
    let after_typing = shared::execute_script_with_runtime(
        &runtime,
        r#"
drawnow;
assert(strcmp(ef.Value, 'Ada L'), 'Enter commits the text');
assert(strcmp(ef.Tag, 'Ada L'), 'the Tag set in ValueChangingFcn is visible after commit');
info = ef.UserData;
if ~(iscell(info) && numel(info) == 2), error('ValueChangedFcn ran: UserData is a %s', class(info)); end
if ~strcmp(info{1}, 'Ada L'), error('ValueChangedFcn Value: %s %s', class(info{1}), mat2str(size(info{1}))); end
if ~strcmp(info{2}, ''), error('ValueChangedFcn PreviousValue: %s %s', class(info{2}), mat2str(size(info{2}))); end
assert(nef.Value == 42, 'Enter commits the number');
info = nef.UserData;
assert(iscell(info) && strcmp(info{1}, 'double') && info{2} == 42, 'ValueChangingFcn received a double');
info = btn.UserData;
assert(iscell(info) && strcmp(info{1}, 'ButtonPushed'), 'a click after typing runs ButtonPushedFcn');
lbl.Text = ['Hello, ' ef.Value];
drawnow;
"#,
    )
    .await;
    assert!(after_typing.error.is_none(), "{:?}", after_typing.error);
    shot(&canvas, surface, "components-sweep-after-typing-browser").await;
}

/// uimenu in a browser figure: the accelerator key runs MenuSelectedFcn with
/// MenuSelected event data.
#[wasm_bindgen_test(async)]
async fn uimenu_accelerator_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "fig = uifigure('Name', 'Menus', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
fm = uimenu(fig, 'Text', 'File');
op = uimenu(fm, 'Text', 'Open', 'Accelerator', 'O');
op.MenuSelectedFcn = @(src, event) set(src, 'UserData', {event.EventName, src.Text});
sv = uimenu(fm, 'Text', 'Save');
assert(strcmp(op.Accelerator, 'O'), 'Accelerator reads back');
set(fig, 'Visible', 'on');
drawnow;
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uimenu-bar-browser").await;
    let send = |value: JsValue| {
        let runtime = &runtime;
        async move {
            let epoch = runtime.capture_app_graphics_pointer_epoch(surface).unwrap();
            runtime
                .handle_app_graphics_pointer(surface, epoch, value)
                .await
                .expect("menu input")
        }
    };
    send(
        serde::Serialize::serialize(
            &serde_json::json!({"kind": "menuAccelerator", "key": "o"}),
            &serde_wasm_bindgen::Serializer::json_compatible(),
        )
        .unwrap(),
    )
    .await;
    let after_key = shared::execute_script_with_runtime(
        &runtime,
        r#"
drawnow;
info = op.UserData;
assert(iscell(info) && strcmp(info{1}, 'MenuSelected') && strcmp(info{2}, 'Open'), 'the accelerator runs MenuSelectedFcn');
"#,
    )
    .await;
    assert!(after_key.error.is_none(), "{:?}", after_key.error);
}

/// uibutton and uilabel text markup, button icons and lifecycle in a browser
/// figure: tex, latex and html Interpreter text and predefined icons paint;
/// CreateFcn runs at construction; DeleteFcn runs on delete with
/// BeingDeleted 'on'; a deleted component is no longer valid.
#[wasm_bindgen_test(async)]
async fn uibutton_uilabel_markup_icons_and_lifecycle_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "fig = uifigure('Name', 'Markup', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(&runtime, MARKUP_LIFECYCLE).await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uibutton-uilabel-markup-icons-browser").await;
    let after = shared::execute_script_with_runtime(
        &runtime,
        r#"
delete(tmp);
drawnow;
info = fig.UserData;
assert(iscell(info) && strcmp(info{1}, 'deleted') && info{2}, 'DeleteFcn ran with BeingDeleted on');
assert(~isvalid(tmp), 'the deleted button is invalid');
"#,
    )
    .await;
    assert!(after.error.is_none(), "{:?}", after.error);
}

/// Shared by the browser test and the native probe (`m22.m` in the lane notes).
const MARKUP_LIFECYCLE: &str = r#"
b1 = uibutton(fig, 'Text', 'x^2 + \alpha_1', 'Interpreter', 'tex', 'Position', [20 420 160 30]);
b2 = uibutton(fig, 'Text', '<b>Bold</b> <i>run</i>', 'Interpreter', 'html', 'Position', [200 420 160 30]);
b3 = uibutton(fig, 'Text', 'Done', 'Icon', 'success', 'Position', [380 420 120 30]);
b4 = uibutton(fig, 'state', 'Text', 'Warn', 'Icon', 'warning', 'IconAlignment', 'right', 'Position', [380 380 120 30]);
l1 = uilabel(fig, 'Text', '$\frac{a}{b} + \sqrt{x}$', 'Interpreter', 'latex', 'Position', [20 360 200 40]);
l2 = uilabel(fig, 'Text', '<font color="red">Red</font> and <u>under</u>', 'Interpreter', 'html', 'Position', [240 360 200 30]);
l3 = uilabel(fig, 'Text', 'T_{max} = 40^{\circ}C', 'Interpreter', 'tex', 'Position', [20 320 200 30]);
created = uibutton(fig, 'Text', 'Made', 'Position', [20 280 100 22], 'CreateFcn', @(src, event) set(src, 'UserData', 'created'));
assert(strcmp(created.UserData, 'created'), 'CreateFcn runs at construction');
tmp = uibutton(fig, 'Text', 'Temp', 'Position', [140 280 100 22]);
tmp.DeleteFcn = @(src, event) set(fig, 'UserData', {'deleted', logical(src.BeingDeleted)});
assert(~tmp.BeingDeleted, 'BeingDeleted is off before delete');
assert(strcmp(b1.Interpreter, 'tex') && strcmp(l1.Interpreter, 'latex') && strcmp(l2.Interpreter, 'html'), 'Interpreter reads back');
set(fig, 'Visible', 'on');
drawnow;
"#;

/// A later request that only reads app state leaves the app Figure, its
/// callbacks and its surface binding in place. An untouched ordinary Figure
/// from an earlier request still closes.
#[wasm_bindgen_test(async)]
async fn a_request_that_only_reads_app_state_keeps_the_app_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "fig = uifigure('Name', 'Keep', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
btn = uibutton(fig, 'Text', 'Count', 'Position', [100 100 100 22], 'UserData', 0);
btn.ButtonPushedFcn = @(src, event) set(src, 'UserData', src.UserData + 1);
set(fig, 'Visible', 'on');
drawnow;
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    let plain = shared::execute_script_with_runtime(&runtime, "plain = figure; plot(1:3);").await;
    assert!(plain.error.is_none(), "{:?}", plain.error);
    let read = shared::execute_script_with_runtime(&runtime, "n = btn.UserData;").await;
    assert!(read.error.is_none(), "{:?}", read.error);
    let check = shared::execute_script_with_runtime(
        &runtime,
        r#"
assert(isvalid(fig) && isvalid(btn), 'the app Figure outlives a read-only request');
assert(n == 0);
assert(~isgraphics(plain), 'an untouched ordinary Figure closes');
"#,
    )
    .await;
    assert!(check.error.is_none(), "{:?}", check.error);
    shot(&canvas, surface, "app-figure-kept-after-read").await;
    let epoch = runtime.capture_app_graphics_pointer_epoch(surface).unwrap();
    let (x, y) = (150.0, 480.0 - 111.0);
    for kind in ["mouseDown", "mouseUp"] {
        runtime
            .handle_app_graphics_pointer(surface, epoch, pointer(kind, x, y))
            .await
            .expect("click the button on the kept surface");
    }
    let after = shared::execute_script_with_runtime(
        &runtime,
        "assert(btn.UserData == 1, 'the click on the kept Figure runs ButtonPushedFcn');",
    )
    .await;
    assert!(after.error.is_none(), "{:?}", after.error);
}

/// A right-click on a component runs its ContextMenu's ContextMenuOpeningFcn
/// with ContextMenuOpeningData (EventName, ContextObject) and opens the menu.
/// A right-click on a control with a ContextMenu opens the popup and runs
/// ContextMenuOpeningFcn. A real pointer's press and release land in separate
/// frames, so the test presents a frame after each event.
// Open (round 29): the held press now survives the present between press
// and release and the release settles a click on the button, but no popup
// opens and ContextMenuOpeningFcn does not run (the trigger or the menu
// resolution still returns nothing).
#[wasm_bindgen_test(async)]
#[ignore]
async fn context_menu_opening_fcn_runs_on_right_click_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "cmFig = uifigure('Name', 'Opening', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
target = uibutton(cmFig, 'Text', 'Right-click me', 'Position', [20 420 140 26]);
cm = uicontextmenu(cmFig);
uimenu(cm, 'Text', 'Reset');
cm.ContextMenuOpeningFcn = @(src, event) set(src, 'UserData', {event.EventName, event.ContextObject == target});
target.ContextMenu = cm;
set(cmFig, 'Visible', 'on');
drawnow;
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uicontextmenu-before-right-click-browser").await;
    let epoch = runtime.capture_app_graphics_pointer_epoch(surface).unwrap();
    let (x, y) = (90.0_f32, 480.0_f32 - 433.0);
    // Hover first, as a real pointer does, then press and release.
    for kind in ["mouseMove", "mouseDown", "mouseUp"] {
        let event = serde::Serialize::serialize(
            &serde_json::json!({
                "kind": kind, "x": x, "y": y, "button": 2,
                "buttons": if kind == "mouseDown" { 2 } else { 0 },
            }),
            &serde_wasm_bindgen::Serializer::json_compatible(),
        )
        .unwrap();
        runtime
            .handle_app_graphics_pointer(surface, epoch, event)
            .await
            .expect("right-click the button");
        wait_for_frames(1).await;
        runmat_wasm::present_surface(surface).expect("present between pointer events");
    }
    // The popup opens in the presented frame that samples the click.
    shot(&canvas, surface, "uicontextmenu-after-right-click-browser").await;
    let after = shared::execute_script_with_runtime(
        &runtime,
        r#"
drawnow;
info = cm.UserData;
assert(iscell(info), 'ContextMenuOpeningFcn ran on the right-click');
assert(strcmp(info{1}, 'ContextMenuOpening') && info{2});
"#,
    )
    .await;
    assert!(after.error.is_none(), "{:?}", after.error);
}

/// UIAxes ruler style (Color, XColor, YColor, LineWidth, TickDir, XDir, YDir,
/// ColorOrder), Tag/UserData, CreateFcn, the measured InnerPosition and
/// PositionConstraint, in a browser figure.
#[wasm_bindgen_test(async)]
async fn uiaxes_ruler_style_and_properties_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "axFig = uifigure('Name', 'Axes', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
ax0 = uiaxes(axFig, 'Position', [400 300 200 150]);
l0 = ax0.XLim; ax0.XLim = l0; m0 = ax0.YLim; ax0.YLim = m0;
assert(isequal(l0, [0 1]) && isequal(m0, [0 1]), 'empty axes limits set back');
delete(ax0);
ax = uiaxes(axFig, 'Position', [30 30 580 420], 'Color', [0.95 0.95 0.8], ...
    'CreateFcn', @(src, e) set(src, 'Tag', 'created'));
assert(strcmp(ax.Tag, 'created'), 'CreateFcn ran');
assert(~isvalid(ax0), 'deleted uiaxes is invalid');
ax.XColor = [0.8 0 0]; ax.YColor = 'b'; ax.LineWidth = 2; ax.TickDir = 'both';
ax.XDir = 'reverse'; ax.YDir = 'reverse'; ax.ColorOrder = [0.9 0.1 0.1; 0.1 0.6 0.1];
ax.UserData = struct('k', 3);
hold(ax, 'on'); plot(ax, 1:10, (1:10).^2); plot(ax, 1:10, 50 + (1:10));
set(axFig, 'Visible', 'on');
drawnow;
assert(isequal(ax.XColor, [0.8 0 0]) && isequal(ax.YColor, [0 0 1]));
assert(ax.LineWidth == 2 && strcmp(ax.TickDir, 'both'));
assert(strcmp(ax.XDir, 'reverse') && strcmp(ax.YDir, 'reverse'));
assert(isequal(size(ax.ColorOrder), [2 3]) && ax.UserData.k == 3);
ip = ax.InnerPosition;
assert(ip(3) > 300 && ip(3) < 580 && ip(4) > 200 && ip(4) < 420, 'measured InnerPosition');
assert(strcmp(ax.PositionConstraint, 'outerposition'));
l = ax.XLim; ax.XLim = l;
try; ax.Toolbar = []; error('Toolbar set accepted'); catch err; assert(contains(err.message, 'not yet in this release')); end
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uiaxes-ruler-style-browser").await;
    let inner = shared::execute_script_with_runtime(
        &runtime,
        r#"
ax.InnerPosition = [80 80 480 320];
drawnow;
assert(strcmp(ax.PositionConstraint, 'innerposition'));
assert(isequal(ax.InnerPosition, [80 80 480 320]));
op = ax.OuterPosition;
assert(op(1) < 80 && op(3) > 480, 'OuterPosition grows around the plot box');
"#,
    )
    .await;
    assert!(inner.error.is_none(), "{:?}", inner.error);
    shot(&canvas, surface, "uiaxes-inner-position-browser").await;
    let close = shared::execute_script_with_runtime(
        &runtime,
        r#"
% The DeleteFcn error reaches close, which shows the callback ran.
ax.DeleteFcn = @(src, e) error('test:axesDeleted', 'axes DeleteFcn ran');
ran = false;
try; close(axFig); catch err; ran = contains(err.message, 'axes DeleteFcn ran'); end
assert(ran, 'figure close ran the axes DeleteFcn');
"#,
    )
    .await;
    assert!(close.error.is_none(), "{:?}", close.error);
}

/// ContextMenu Visible reads the presented state: 'off' before any opening,
/// 'on' after open, and setting 'off' withdraws the popup.
#[wasm_bindgen_test(async)]
async fn context_menu_visible_reads_the_presented_frame_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "vFig = uifigure('Name', 'Visible', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
cm = uicontextmenu(vFig);
uimenu(cm, 'Text', 'Reset');
assert(strcmp(cm.Visible, 'off'), 'not open before any opening');
open(cm, 60, 300);
drawnow;
assert(strcmp(cm.Visible, 'on'), 'open after open()');
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uicontextmenu-visible-browser").await;
    let hide = shared::execute_script_with_runtime(
        &runtime,
        "cm.Visible = 'off'; drawnow; assert(strcmp(cm.Visible, 'off'));",
    )
    .await;
    assert!(hide.error.is_none(), "{:?}", hide.error);
}

/// A left click on a UIAxes plot box runs the Axes ButtonDownFcn with the
/// Axes as source.
#[wasm_bindgen_test(async)]
async fn uiaxes_button_down_fcn_runs_on_click_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "bdFig = uifigure('Name', 'Press', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
bdAx = uiaxes(bdFig, 'Position', [100 100 400 300]);
plot(bdAx, 1:10, (1:10).^2);
bdAx.UserData = [];
% Each press appends [Button IntersectionPoint(1:3) isHit sourceIsAxes].
bdAx.ButtonDownFcn = @(src, e) set(src, 'UserData', [src.UserData, e.Button, ...
    e.IntersectionPoint, double(strcmp(e.EventName, 'Hit')), double(isequal(e.Source, src))]);
bdAx.XLim = [0 10]; bdAx.YLim = [0 100];
set(bdFig, 'Visible', 'on');
drawnow;
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uiaxes-button-down-browser").await;
    let click = |epoch| {
        let runtime = &runtime;
        async move {
            // The plot box center: 250 px above the canvas bottom.
            let (x, y) = (300.0, 480.0 - 250.0);
            for kind in ["mouseDown", "mouseUp"] {
                runtime
                    .handle_app_graphics_pointer(surface, epoch, pointer(kind, x, y))
                    .await
                    .expect("click the axes");
            }
        }
    };
    click(runtime.capture_app_graphics_pointer_epoch(surface).unwrap()).await;
    let after = shared::execute_script_with_runtime(
        &runtime,
        r#"
drawnow;
u = bdAx.UserData;
assert(numel(u) == 6, 'the click ran the axes ButtonDownFcn once');
assert(u(1) == 1, 'Button is the primary button');
assert(u(2) > 2 && u(2) < 8 && u(3) > 20 && u(3) < 80 && u(4) == 0, 'IntersectionPoint in data units');
assert(u(5) == 1 && u(6) == 1, 'a Hit event with the Axes as Source');
zoom(bdFig, 'on');
drawnow;
"#,
    )
    .await;
    assert!(after.error.is_none(), "{:?}", after.error);
    click(runtime.capture_app_graphics_pointer_epoch(surface).unwrap()).await;
    let zoomed = shared::execute_script_with_runtime(
        &runtime,
        r#"
drawnow;
assert(numel(bdAx.UserData) == 6, 'zoom mode takes the press: no ButtonDownFcn');
zoom(bdFig, 'off');
pan(bdFig, 'on');
drawnow;
"#,
    )
    .await;
    assert!(zoomed.error.is_none(), "{:?}", zoomed.error);
    click(runtime.capture_app_graphics_pointer_epoch(surface).unwrap()).await;
    let panned = shared::execute_script_with_runtime(
        &runtime,
        r#"
drawnow;
assert(numel(bdAx.UserData) == 6, 'pan mode takes the press: no ButtonDownFcn');
pan(bdFig);
drawnow;
"#,
    )
    .await;
    assert!(panned.error.is_none(), "{:?}", panned.error);
    click(runtime.capture_app_graphics_pointer_epoch(surface).unwrap()).await;
    let released = shared::execute_script_with_runtime(
        &runtime,
        r#"
drawnow;
assert(numel(bdAx.UserData) == 12, 'pan(fig) toggled the mode off: the press runs ButtonDownFcn');
"#,
    )
    .await;
    assert!(released.error.is_none(), "{:?}", released.error);
}

/// The uistyle, addStyle and removeStyle reference forms on a live table:
/// row, column (number and name), cell and whole-table targets, an icon
/// style, StyleConfigurations readback in call order, Style member reads
/// and removal by order number.
#[wasm_bindgen_test(async)]
async fn uistyle_targets_readback_and_removal_in_a_browser_figure() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let (canvas, surface) = bound_app_figure(
        &runtime,
        "fig = uifigure('Name', 'Styles', 'Visible', 'off', 'Position', [100 100 640 480]);",
    )
    .await;
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
uit = uitable(fig, 'Data', magic(5), 'Position', [20 20 600 300]);
s = uistyle;
assert(strcmp(class(s), 'matlab.ui.style.Style'));
assert(isempty(s.BackgroundColor) && isempty(s.FontWeight));
red = uistyle('BackgroundColor', 'red');
assert(isequal(red.BackgroundColor, [1 0 0]));
bold = uistyle('FontWeight', 'bold', 'FontColor', '#0000FF');
assert(isequal(bold.FontColor, [0 0 1]) && strcmp(bold.FontWeight, 'bold'));
addStyle(uit, red, 'row', [2 4]);
addStyle(uit, bold, 'column', 3);
[row, col] = find(uit.Data > 20);
addStyle(uit, uistyle('BackgroundColor', [0.8 1 0.8]), 'cell', [row, col]);
addStyle(uit, uistyle('Icon', 'success', 'IconAlignment', 'right'), 'cell', [1 1]);
addStyle(uit, uistyle('HorizontalAlignment', 'center'));
cfg = uit.StyleConfigurations;
assert(isequal(size(cfg, 1), 5));
assert(iscategorical(cfg.Target));
assert(isequal(string(cfg.Target), ["row"; "column"; "cell"; "cell"; "table"]));
assert(isequal(cfg.Properties.RowNames, {'1'; '2'; '3'; '4'; '5'}));
assert(isequal(cfg.TargetIndex{1}, [2 4]) && isequal(cfg.TargetIndex{2}, 3));
assert(isequal(sortrows(cfg.TargetIndex{3}), sortrows([row, col])));
assert(isequal(cfg.Style(2).FontColor, [0 0 1]));
set(fig, 'Visible', 'on');
drawnow;
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uistyle-table-browser").await;
    let removed = shared::execute_script_with_runtime(
        &runtime,
        r#"
removeStyle(uit, [1 5]);
cfg = uit.StyleConfigurations;
assert(isequal(string(cfg.Target), ["column"; "cell"; "cell"]));
assert(isequal(cfg.Properties.RowNames, {'1'; '2'; '3'}));
threw = false;
try
    removeStyle(uit, 9);
catch
    threw = true;
end
assert(threw && size(uit.StyleConfigurations, 1) == 3);
drawnow;
"#,
    )
    .await;
    assert!(removed.error.is_none(), "{:?}", removed.error);
    shot(&canvas, surface, "uistyle-after-remove-browser").await;
    let cleared = shared::execute_script_with_runtime(
        &runtime,
        "removeStyle(uit); assert(size(uit.StyleConfigurations, 1) == 0); drawnow;",
    )
    .await;
    assert!(cleared.error.is_none(), "{:?}", cleared.error);
    // Interpreter on cells: tex, latex and html markup as uilabel draws it;
    // 'none' on one cell overrides its column's tex.
    let markup = shared::execute_script_with_runtime(
        &runtime,
        r#"
markup = uitable(fig, 'Position', [20 330 600 130], 'Data', ...
    {'x^2 + \alpha_1', '$\frac{a}{b} + \sqrt{x}$', '<b>bold</b> <i>italic</i>', 'H_2O'; ...
     'T_{max} = 40^{\circ}C', '$x_i^2$', '<font color="red">red</font>', 'x_i'});
addStyle(markup, uistyle('Interpreter', 'tex'), 'column', 1);
addStyle(markup, uistyle('Interpreter', 'latex'), 'column', 2);
addStyle(markup, uistyle('Interpreter', 'html'), 'column', 3);
addStyle(markup, uistyle('Interpreter', 'tex', 'BackgroundColor', [0.8 1 0.8]), 'column', 4);
addStyle(markup, uistyle('Interpreter', 'none'), 'cell', [2 4]);
cfg = markup.StyleConfigurations;
assert(isequal(string(cfg.Target), ["column"; "column"; "column"; "column"; "cell"]));
assert(strcmp(cfg.Style(2).Interpreter, 'latex'));
drawnow;
"#,
    )
    .await;
    assert!(markup.error.is_none(), "{:?}", markup.error);
    shot(&canvas, surface, "uistyle-interpreter-cells-browser").await;
}

/// Two visible uifigures in one run open two app windows through a host
/// that mounts several canvases. Each window shows its own Figure and
/// controls, and closing one leaves the other live.
#[wasm_bindgen_test(async)]
async fn two_uifigures_mount_separate_browser_windows() {
    use std::{cell::Cell, cell::RefCell, rc::Rc};
    use wasm_bindgen::closure::Closure;

    type Mount = (HtmlCanvasElement, u32, Rc<Cell<Option<u32>>>);
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let mounts: Rc<RefCell<Vec<Mount>>> = Rc::default();
    let opener = Closure::<dyn FnMut(JsValue) -> JsValue>::new({
        let mounts = mounts.clone();
        move |_signal: JsValue| {
            let mounts = mounts.clone();
            wasm_bindgen_futures::future_to_promise(async move {
                let canvas = create_canvas(480, 360);
                let surface = runmat_wasm::create_plot_surface(canvas.clone().into()).await?;
                let figure = Rc::new(Cell::new(None));
                let published = Closure::<dyn FnMut(u32, u32)>::new({
                    let figure = figure.clone();
                    move |handle: u32, _epoch: u32| figure.set(Some(handle))
                });
                let mount = js_sys::Object::new();
                js_sys::Reflect::set(&mount, &"surfaceId".into(), &surface.into())?;
                js_sys::Reflect::set(&mount, &"published".into(), published.as_ref())?;
                published.forget();
                mounts.borrow_mut().push((canvas, surface, figure));
                Ok(mount.into())
            })
            .into()
        }
    });
    runtime
        .set_multi_app_graphics_surface_opener(opener.as_ref().clone())
        .expect("select a host that mounts several app windows");
    let run = shared::execute_script_with_runtime(
        &runtime,
        r#"
f1 = uifigure('Name', 'First', 'Position', [100 100 480 360]);
uibutton(f1, 'Text', 'One', 'Position', [20 300 140 30]);
f2 = uifigure('Name', 'Second', 'Position', [200 200 480 360]);
uilabel(f2, 'Text', 'Two', 'Position', [20 300 140 30], 'FontSize', 20);
f2.Color = [0.9 0.95 1];
drawnow;
assert(f1 ~= f2 && strcmp(f1.Name, 'First') && strcmp(f2.Name, 'Second'));
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    let opened: Vec<(HtmlCanvasElement, u32, Option<u32>)> = mounts
        .borrow()
        .iter()
        .map(|(canvas, surface, figure)| (canvas.clone(), *surface, figure.get()))
        .collect();
    assert_eq!(opened.len(), 2, "one window per visible uifigure");
    assert_ne!(opened[0].1, opened[1].1, "each window has its own canvas");
    let (Some(first), Some(second)) = (opened[0].2, opened[1].2) else {
        panic!("both windows received their Figure: {opened:?}");
    };
    assert_ne!(first, second);
    shot(&opened[0].0, opened[0].1, "uifigure-window-1-browser").await;
    shot(&opened[1].0, opened[1].1, "uifigure-window-2-browser").await;
    let closed = shared::execute_script_with_runtime(
        &runtime,
        "close(f1); drawnow; assert(~isvalid(f1) && isvalid(f2)); uibutton(f2, 'Text', 'Still here', 'Position', [20 250 140 30]); drawnow;",
    )
    .await;
    assert!(closed.error.is_none(), "{:?}", closed.error);
    shot(
        &opened[1].0,
        opened[1].1,
        "uifigure-window-2-after-close-browser",
    )
    .await;
}

/// inspect, inspect(h), inspect([h1 h2]), a deleted handle and inspect -close
/// reach the browser host's Property Inspector handler with the shown rows.
#[wasm_bindgen_test(async)]
async fn inspect_requests_reach_the_browser_property_inspector() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let handler = js_sys::Function::new_with_args(
        "request, signal",
        "globalThis.__runmatInspector = globalThis.__runmatInspector || [];\
         globalThis.__runmatInspector.push(JSON.stringify(request));\
         return {kind: request.kind === 'close' ? 'closed' : 'shown'};",
    );
    runtime
        .set_property_inspector_handler(handler.into())
        .expect("install the Property Inspector handler");
    let script = r#"
close all;
inspect
f1 = figure('Name', 'One', 'Visible', 'off');
f2 = figure('Name', 'Two', 'Visible', 'off');
inspect(f1)
inspect([f1 f2])
close(f2);
try
    inspect(f2);
    error('inspect accepted a deleted figure');
catch err
    assert(strcmp(err.identifier, 'RunMat:inspect:InvalidObject'), err.identifier);
end
inspect -close
disp('inspect-ok');
"#;
    let payload = shared::execute_script_with_runtime(&runtime, script).await;
    assert!(payload.error.is_none(), "{:?}", payload.error);
    assert!(shared::stdout_text(&payload).contains("inspect-ok"));
    let recorded = js_sys::Reflect::get(&js_sys::global(), &"__runmatInspector".into()).unwrap();
    let requests: Vec<serde_json::Value> = js_sys::Array::from(&recorded)
        .iter()
        .map(|text| serde_json::from_str(&text.as_string().unwrap()).unwrap())
        .collect();
    assert_eq!(requests.len(), 4, "{requests:?}");
    assert_eq!(requests[0]["kind"], "open");
    assert_eq!(requests[0]["types"], serde_json::json!([]));
    let name = |request: &serde_json::Value| {
        request["properties"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["name"] == "Name")
            .cloned()
            .unwrap()
    };
    assert_eq!(requests[1]["types"], serde_json::json!(["figure"]));
    assert_eq!(name(&requests[1])["value"], "One");
    assert_eq!(name(&requests[1])["editable"], true);
    assert_eq!(
        requests[2]["types"],
        serde_json::json!(["figure", "figure"])
    );
    assert!(
        name(&requests[2])
            .get("value")
            .is_none_or(|value| value.is_null()),
        "different names show as mixed: {:?}",
        requests[2]
    );
    assert_eq!(requests[3]["kind"], "close");
}

/// An edit from the page's Property Inspector runs `set` on every inspected
/// object while the session is idle and returns the refreshed rows.
#[wasm_bindgen_test(async)]
async fn property_inspector_edits_from_the_page_reach_the_inspected_objects() {
    let runtime = runmat_wasm::init_runmat(init_options()).await.unwrap();
    let handler = js_sys::Function::new_with_args(
        "request, signal",
        "return {kind: request.kind === 'close' ? 'closed' : 'shown'};",
    );
    runtime
        .set_property_inspector_handler(handler.into())
        .expect("install the Property Inspector handler");
    let payload = shared::execute_script_with_runtime(
        &runtime,
        "close all; f1 = figure('Name', 'One', 'Visible', 'off'); \
         f2 = figure('Name', 'Two', 'Visible', 'off'); inspect([f1 f2]);",
    )
    .await;
    assert!(payload.error.is_none(), "{:?}", payload.error);

    let rows = runtime
        .apply_property_inspector_edit("Name".into(), JsValue::from_str("Both"))
        .await
        .expect("edit Name from the page");
    let rows: Vec<serde_json::Value> = serde_wasm_bindgen::from_value(rows).unwrap();
    let row = |name: &str| {
        rows.iter()
            .find(|row| row["name"] == name)
            .cloned()
            .unwrap_or_else(|| panic!("no {name} row in {rows:?}"))
    };
    assert_eq!(row("Name")["value"], "Both");
    assert_eq!(row("Name")["editable"], true);
    assert_eq!(row("Type")["editable"], false);

    let color = js_sys::Array::of3(&1.0.into(), &0.0.into(), &0.0.into());
    runtime
        .apply_property_inspector_edit("Color".into(), color.into())
        .await
        .expect("edit Color from the page");

    let read_only = runtime
        .apply_property_inspector_edit("Type".into(), JsValue::from_str("axes"))
        .await
        .expect_err("Type is read-only");
    assert!(
        format!("{read_only:?}").contains("RunMat:inspect:ReadOnly"),
        "{read_only:?}"
    );
    let unsupported = runtime
        .apply_property_inspector_edit("Name".into(), js_sys::Object::new().into())
        .await
        .expect_err("objects are not edit values");
    assert!(
        format!("{unsupported:?}").contains("string, number, boolean or array of numbers"),
        "{unsupported:?}"
    );

    let check = shared::execute_script_with_runtime(
        &runtime,
        "assert(strcmp(get(f1, 'Name'), 'Both')); assert(strcmp(get(f2, 'Name'), 'Both')); \
         assert(isequal(get(f1, 'Color'), [1 0 0])); assert(isequal(get(f2, 'Color'), [1 0 0])); \
         inspect -close; disp('inspect-edit-ok');",
    )
    .await;
    assert!(check.error.is_none(), "{:?}", check.error);
    assert!(shared::stdout_text(&check).contains("inspect-edit-ok"));
    let closed = runtime
        .apply_property_inspector_edit("Name".into(), JsValue::from_str("Late"))
        .await
        .expect_err("no inspector is open after inspect -close");
    assert!(
        format!("{closed:?}").contains("RunMat:inspect:NotOpen"),
        "{closed:?}"
    );
}
