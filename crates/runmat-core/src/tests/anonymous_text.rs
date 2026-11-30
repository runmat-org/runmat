//! Anonymous functions keep their normalized source text: func2str, handle
//! display and the details Callback row show `@(src,evt)disp(evt.EventName)`.

use super::*;

#[test]
fn anonymous_text_reaches_func2str_display_and_listener_details() {
    let _guard = cwd_lock();
    let tmp = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(
        tmp.path().join("TextSource.m"),
        "classdef TextSource < handle\n  events\n    Changed\n  end\nend\n",
    )
    .expect("write class source");
    std::fs::write(
        tmp.path().join("main.m"),
        r#"
f = @(src, evt) disp(evt.EventName);
named = func2str(f);
shown = evalc('disp(f)');
h = TextSource();
l = addlistener(h, 'Changed', f);
report = evalc('details(l)');
inputs = nargin(f);
outputs = nargout(f);
okName = strcmp(named, '@(src,evt)disp(evt.EventName)');
okShown = contains(shown, '@(src,evt)disp(evt.EventName)');
okReport = contains(report, 'Callback') && contains(report, '@(src,evt)disp(evt.EventName)') && contains(report, 'Recursive');
"#,
    )
    .expect("write script source");

    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source_path = tmp.path().join("main.m");
    let outcome = execute_path_request(&mut session, source_path.to_string_lossy().as_ref())
        .expect("execute script");
    let _ = &outcome;
    let variables = session.get_variables().expect("variables");
    for name in ["okName", "okShown", "okReport"] {
        assert_eq!(
            variables.get(name),
            Some(&runmat_value::Value::Bool(true)),
            "{name}: func2str={:?} disp={:?} details={:?}",
            variables.get("named"),
            variables.get("shown"),
            variables.get("report")
        );
    }
    assert_eq!(
        variables.get("inputs"),
        Some(&runmat_value::Value::Num(2.0))
    );
    assert_eq!(
        variables.get("outputs"),
        Some(&runmat_value::Value::Num(-1.0))
    );
}
