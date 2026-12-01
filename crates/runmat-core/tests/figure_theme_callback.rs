// Figure ThemeChangedFcn through a whole session: theme(), Theme property
// writes through the object and the numeric handle, event data, readback and
// clearing. Native only; the browser suite covers the wasm session.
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
f.ThemeChangedFcn = @(src, event) set(src, 'UserData', [src.UserData, ...
    {sprintf('%s|%s|%s>%s', class(event), event.EventName, ...
    event.PreviousTheme.BaseColorStyle, event.Theme.BaseColorStyle)}]);
assert(isa(f.ThemeChangedFcn, 'function_handle'));
theme(f, 'dark');
assert(isequal(f.UserData, {'matlab.ui.eventdata.ThemeChangedData|ThemeChanged|light>dark'}));
theme(f, 'dark');
assert(numel(f.UserData) == 1, 'setting the shown theme must not run the callback');
f.Theme = 'light';
assert(numel(f.UserData) == 2 && strcmp(f.UserData{2}(end-10:end), 'dark>light'));
set(f, 'Theme', 'dark');
assert(numel(f.UserData) == 3 && strcmp(f.UserData{3}(end-10:end), 'light>dark'));
gt = theme(f);
theme(f, 'light');
theme(f, gt);
assert(numel(f.UserData) == 5 && strcmp(f.UserData{5}(end-10:end), 'light>dark'));
set(f.Number, 'Theme', 'light');
assert(numel(f.UserData) == 6 && strcmp(f.UserData{6}(end-10:end), 'dark>light'));
f.ThemeChangedFcn = {@(src, event, label) set(src, 'UserData', label), 'cell form'};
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
