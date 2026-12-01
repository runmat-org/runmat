// Figure ThemeChangedFcn through a whole session: theme(), Theme property
// writes through the object and the numeric handle, event data, readback,
// clearing, and host palette changes for ThemeMode 'auto' Figures. Native
// only; the browser suite covers the wasm session.
#![cfg(all(not(target_arch = "wasm32"), feature = "gui"))]

use runmat_core::RunMatSession;
use runmat_gc::gc_test_context;

fn isolate_plot_test() -> runmat_runtime::builtins::plotting::PlotTestLockGuard {
    let guard = runmat_runtime::builtins::plotting::lock_plot_test_context();
    runmat_runtime::builtins::plotting::reset_plot_state();
    guard
}

fn run(engine: &mut RunMatSession, source: &str) {
    let result = runmat_core::execute_text_request_for_testing(engine, source)
        .unwrap_or_else(|error| panic!("{source}\n{error:?}"));
    assert!(result.error.is_none(), "{source}\n{:?}", result.error);
}

#[test]
fn theme_changed_fcn_runs_on_each_palette_change_with_theme_changed_data() {
    let _plot_guard = isolate_plot_test();
    let mut engine = gc_test_context(RunMatSession::new).unwrap();
    run(
        &mut engine,
        r#"
f = figure('Visible', 'off');
assert(isequal(f.ThemeChangedFcn, ''));
theme(f, 'light');
f.UserData = {};
f.ThemeChangedFcn = @(src, event) set(src.Number, 'UserData', [src.UserData, ...
    {sprintf('%s|%s|%s>%s', class(event), event.EventName, ...
    event.PreviousTheme.BaseColorStyle, event.Theme.BaseColorStyle)}]);
assert(isa(f.ThemeChangedFcn, 'function_handle'));
theme(f, 'dark');
assert(isequal(f.UserData, {'matlab.ui.eventdata.ThemeChangedData|ThemeChanged|light>dark'}));
theme(f, 'dark');
assert(numel(f.UserData) == 1, 'setting the shown theme must not run the callback');
f.Theme = 'light';
assert(numel(f.UserData) == 2 && strcmp(f.UserData{2}(end-9:end), 'dark>light'));
set(f, 'Theme', 'dark');
assert(numel(f.UserData) == 3 && strcmp(f.UserData{3}(end-9:end), 'light>dark'));
gt = theme(f);
theme(f, 'light');
theme(f, gt);
assert(numel(f.UserData) == 5 && strcmp(f.UserData{5}(end-9:end), 'light>dark'));
set(f.Number, 'Theme', 'light');
assert(numel(f.UserData) == 6 && strcmp(f.UserData{6}(end-9:end), 'dark>light'));
f.ThemeChangedFcn = {@(src, event, label) set(src.Number, 'UserData', label), 'cell form'};
theme(f, 'dark');
assert(isequal(f.UserData, 'cell form'));
assert(iscell(f.ThemeChangedFcn));
f.ThemeChangedFcn = '';
f.UserData = [];
theme(f, 'light');
assert(isempty(f.UserData), 'a cleared callback must not run');
s = get(f);
assert(isfield(s, 'ThemeChangedFcn'));
"#,
    );
}

#[test]
fn theme_changed_fcn_text_command_runs_in_the_base_workspace() {
    let _plot_guard = isolate_plot_test();
    let mut engine = gc_test_context(RunMatSession::new).unwrap();
    run(
        &mut engine,
        r#"
themeHits = 0;
f = figure('Visible', 'off', 'Theme', 'light');
f.ThemeChangedFcn = 'themeHits = themeHits + 1;';
theme(f, 'dark');
theme light
assert(themeHits == 2);
gt = theme;
assert(strcmp(gt.BaseColorStyle, 'light'));
assert(strcmp(f.ThemeChangedFcn, 'themeHits = themeHits + 1;'));
"#,
    );
}

#[test]
fn set_on_a_figure_object_works_in_a_headless_session() {
    // A headless native session has no presentation host. set() on the
    // Figure object a callback receives works as it does on the numeric
    // handle, as in MATLAB -batch.
    let _plot_guard = isolate_plot_test();
    let mut engine = gc_test_context(RunMatSession::new).unwrap();
    run(
        &mut engine,
        r#"
f = figure('Visible', 'off', 'Theme', 'light');
f.ThemeChangedFcn = @(src, event) set(src, 'UserData', class(src), 'Name', 'restyled');
theme(f, 'dark');
assert(strcmp(f.UserData, 'matlab.ui.Figure'));
assert(strcmp(f.Name, 'restyled'));
"#,
    );
}

/// Publish the native host palette with the given theme variant name.
fn publish_host_variant(variant: &str) {
    let mut config =
        serde_json::to_value(runmat_runtime::builtins::plotting::web::current_plot_theme_config())
            .unwrap();
    config["variant"] = variant.into();
    runmat_runtime::builtins::plotting::set_plot_theme_config(
        serde_json::from_value(config).unwrap(),
    )
    .unwrap();
}

#[test]
fn theme_changed_fcn_runs_when_the_host_palette_changes_for_an_auto_figure() {
    let _plot_guard = isolate_plot_test();
    let mut engine = gc_test_context(RunMatSession::new).unwrap();
    let capacity = std::num::NonZeroUsize::new(8).unwrap();
    let queue = engine.install_graphics_callback_queue(capacity, capacity);
    let drain = |queue: &runmat_runtime::context::RuntimeGraphicsCallbackQueue| {
        futures::executor::block_on(queue.process()).unwrap();
    };
    publish_host_variant("modern_dark");
    run(
        &mut engine,
        r#"
f = figure('Visible', 'off');
assert(strcmp(f.ThemeMode, 'auto'));
assert(strcmp(theme(f).BaseColorStyle, 'dark'));
f.UserData = {};
f.ThemeChangedFcn = @(src, event) set(src.Number, 'UserData', [src.UserData, ...
    {sprintf('%s|%s>%s', class(event), ...
    event.PreviousTheme.BaseColorStyle, event.Theme.BaseColorStyle)}]);
m = figure('Visible', 'off', 'Theme', 'dark');
m.UserData = 0;
m.ThemeChangedFcn = @(src, event) set(src.Number, 'UserData', src.UserData + 1);
"#,
    );
    // The host switches to a light palette: the auto Figure's callback
    // runs once from the queue; the manual Figure keeps its dark palette.
    publish_host_variant("classic_light");
    drain(&queue);
    run(
        &mut engine,
        r#"
assert(isequal(f.UserData, {'matlab.ui.eventdata.ThemeChangedData|dark>light'}), 'auto Figure runs on a host change');
assert(strcmp(theme(f).BaseColorStyle, 'light'));
assert(m.UserData == 0, 'a manual Figure ignores the host palette');
"#,
    );
    // Publishing the palette already shown runs nothing; a change the host
    // reverts before the session drains runs nothing either.
    publish_host_variant("classic_light");
    drain(&queue);
    publish_host_variant("modern_dark");
    publish_host_variant("classic_light");
    drain(&queue);
    run(&mut engine, "assert(numel(f.UserData) == 1);");
    publish_host_variant("modern_dark");
    drain(&queue);
    run(
        &mut engine,
        r#"
assert(numel(f.UserData) == 2 && strcmp(f.UserData{2}(end-9:end), 'light>dark'));
f.ThemeChangedFcn = '';
"#,
    );
    // A cleared callback no longer runs.
    publish_host_variant("classic_light");
    drain(&queue);
    run(&mut engine, "assert(numel(f.UserData) == 2);");
    publish_host_variant("modern_dark");
}
