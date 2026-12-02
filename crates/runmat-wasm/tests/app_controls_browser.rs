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
set(f2, 'Visible', 'on');
drawnow;
"#,
    )
    .await;
    assert!(run.error.is_none(), "{:?}", run.error);
    shot(&canvas, surface, "uicontrol-browser").await;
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
/// check-box Value), and immediately for a deleted control, a closed Figure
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
            .unwrap_or_else(|error| panic!("{kind} at ({x}, {y}): {error:?}"));
    }
    hit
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
/// its own callbacks. The first click's callback waits on a Dependent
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
    let mut first = Box::pin(click_running_app(&runtime, surface, 320.0, 240.0));
    match select(
        select(first.as_mut(), execution.as_mut()),
        Box::pin(wait_for_frames(30)),
    )
    .await
    {
        Either::Left((Either::Left((hit, _)), _)) => {
            panic!("the first click settled while its callback waits (hit {hit})")
        }
        Either::Left((Either::Right((ended, _)), _)) => {
            panic!("the run ended while the first callback waits: {ended:?}")
        }
        Either::Right(_) => {}
    }
    let second = Box::pin(click_running_app(&runtime, surface, 320.0, 240.0));
    let (first, second, ended) = futures::future::join3(first, second, execution).await;
    assert!(first, "the first click reached the First button");
    assert!(second, "the second click reached the Second button");
    let ended: FigureExecution = serde_wasm_bindgen::from_value(ended.unwrap()).unwrap();
    assert!(ended.error.is_none(), "{:?}", ended.error);
}
