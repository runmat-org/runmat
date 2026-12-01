//! `profile`, `profsave` and profile viewer through the public engine.
#![cfg(not(target_arch = "wasm32"))]

use runmat_core::RunMatSession;
use runmat_gc::gc_test_context;

fn run_result(source: &str) -> Option<String> {
    let mut session = gc_test_context(RunMatSession::new).unwrap();
    let result = runmat_core::execute_text_request_for_testing(&mut session, source)
        .expect("engine execution");
    result.error.as_ref().map(|error| error.to_string())
}

#[test]
fn probe_resume() {
    for source in [
        "profile on -timer processor\nprofile off",
        "profile on -timer real\nprofile off",
        "profile on -timer cpu\nprofile off",
        "profile('on', '-timer', 'real');\nprofile off",
        "profile on -timer real\np = profile('info');",
        "profile on\nprofile off\nprofile resume\nprofile off",
        "profile on\nprof_once();\nprofile off\nprofile resume\nprofile off\nfunction prof_once()\na = 1;\nend",
        "profile on\nprof_once();\nprofile off\nprofile resume\nprof_once();\np = profile('info');\nfunction prof_once()\na = 1;\nend",
    ] {
        eprintln!("PROBE {source:?} => {:?}", run_result(source));
    }
}

fn run(source: &str) {
    if let Some(error) = run_result(source) {
        panic!("unexpected error: {error}");
    }
}

#[test]
fn info_returns_the_documented_structure() {
    run(r#"
        profile on
        y = prof_main(3);
        y = prof_main(2);
        p = profile('info');
        assert(isequal(fieldnames(p)', {'FunctionTable','FunctionHistory','ClockPrecision','ClockSpeed','Name','Overhead'}));
        ft = p.FunctionTable;
        assert(isequal(fieldnames(ft)', {'CompleteName','FunctionName','FileName','Type','NumCalls','TotalTime','TotalRecursiveTime','Children','Parents','ExecutedLines','IsRecursive','PartialData'}));
        assert(size(ft, 2) == 1);
        names = {ft.FunctionName};
        m = find(strcmp(names, 'prof_main'));
        assert(isscalar(m));
        assert(ft(m).NumCalls == 2);
        assert(ft(m).TotalTime >= 0);
        assert(ft(m).TotalRecursiveTime == 0);
        assert(ft(m).IsRecursive == 0);
        assert(islogical(ft(m).PartialData) && ~ft(m).PartialData);
        assert(ischar(ft(m).Type) && ischar(ft(m).CompleteName));
        c = ft(m).Children;
        assert(isequal(fieldnames(c)', {'Index','NumCalls','TotalTime'}));
        assert(numel(c) == 1 && c.NumCalls == 2);
        child = ft(c.Index);
        assert(contains(child.FunctionName, 'prof_child'));
        assert(child.NumCalls == 2);
        assert(isequal(fieldnames(child.Parents)', {'Index','NumCalls'}));
        assert(child.Parents.Index == m && child.Parents.NumCalls == 2);
        assert(isempty(ft(m).Parents) && isstruct(ft(m).Parents));
        L = ft(m).ExecutedLines;
        assert(size(L, 2) == 3 && size(L, 1) >= 1);
        assert(all(L(:,2) >= 1));
        assert(issorted(L(:,1)));
        H = p.FunctionHistory;
        assert(size(H, 1) == 4);
        assert(size(H, 2) == 8);
        assert(isequal(H(1, :), [0 0 1 1 0 0 1 1]));
        assert(all(H(2, [1 4 5 8]) == m));
        assert(all(H(3, :) > 1.7e9) && all(H(4, :) >= 0 & H(4, :) < 1e6));
        assert(p.ClockPrecision > 0 && p.ClockPrecision < 1);
        assert(isnumeric(p.ClockSpeed) && p.ClockSpeed >= 0);
        assert(strcmp(p.Name, 'RunMat'));
        assert(p.Overhead == 0);
        s = profile('status');
        assert(strcmp(s.ProfilerStatus, 'off'));
        function y = prof_main(n)
            y = 0;
            for k = 1:n
                y = y + k;
            end
            y = y + prof_child(n);
        end
        function r = prof_child(x)
            r = x * 2;
        end
    "#);
}

#[test]
fn history_options_shape_function_history() {
    run(r#"
        profile on -history
        prof_leaf(1);
        p = profile('info');
        assert(size(p.FunctionHistory, 1) == 2 && size(p.FunctionHistory, 2) == 2);
        s = profile('status');
        assert(strcmp(s.HistoryTracking, 'on'));
        profile on -nohistory
        prof_leaf(1);
        p = profile('info');
        assert(isequal(size(p.FunctionHistory), [2 0]));
        assert(p.FunctionTable(1).NumCalls == 1);
        profile on -timestamp -historysize 2
        prof_leaf(1); prof_leaf(1);
        p = profile('info');
        assert(isequal(size(p.FunctionHistory), [4 2]));
        assert(p.FunctionTable(1).NumCalls == 2);
        s = profile('status');
        assert(s.HistorySize == 2 && strcmp(s.HistoryTracking, 'timestamp'));
        function prof_leaf(x)
            x = x + 1;
        end
    "#);
}

#[test]
fn every_documented_timer_collects() {
    run(r#"
        for t = {'performance', 'processor', 'real', 'cpu'}
            profile('on', '-timer', t{1});
            prof_spin(2000);
            s = profile('status');
            assert(strcmp(s.Timer, t{1}));
            p = profile('info');
            assert(p.FunctionTable(1).NumCalls == 1);
            assert(p.FunctionTable(1).TotalTime >= 0);
            assert(p.ClockPrecision > 0);
        end
        profile off
        try
            profile on
            profile -timer cpu
            error('expected an error');
        catch err
            assert(~strcmp(err.message, 'expected an error'));
        end
        profile off
        function prof_spin(n)
            s = 0;
            for k = 1:n
                s = s + sqrt(k);
            end
        end
    "#);
}

#[test]
fn resume_keeps_statistics_and_clear_removes_them() {
    run(r#"
        profile on
        prof_once();
        profile off
        profile resume
        prof_once();
        p = profile('info');
        assert(p.FunctionTable(1).NumCalls == 2);
        profile clear
        p = profile('info');
        assert(isempty(p.FunctionTable) && isequal(size(p.FunctionTable), [0 1]));
        assert(isequal(fieldnames(p.FunctionTable)', {'CompleteName','FunctionName','FileName','Type','NumCalls','TotalTime','TotalRecursiveTime','Children','Parents','ExecutedLines','IsRecursive','PartialData'}));
        function prof_once()
            a = 1;
        end
    "#);
}

#[test]
fn recursion_is_reported() {
    run(r#"
        profile on
        prof_fact(4);
        p = profile('info');
        ft = p.FunctionTable;
        k = find(contains({ft.FunctionName}, 'prof_fact'));
        assert(isscalar(k));
        assert(ft(k).NumCalls == 4);
        assert(ft(k).IsRecursive == 1);
        function r = prof_fact(n)
            if n <= 1
                r = 1;
            else
                r = n * prof_fact(n - 1);
            end
        end
    "#);
}

#[test]
fn profsave_writes_the_summary_and_function_pages() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("myresults");
    let folder_text = folder.to_str().unwrap().replace('\'', "''");
    run(&format!(
        r#"
        profile on
        prof_saved(3);
        p = profile('info');
        profsave(p, '{folder_text}');
        function y = prof_saved(n)
            y = prof_saved_child(n) + 1;
        end
        function y = prof_saved_child(n)
            y = n;
        end
    "#
    ));
    let summary = std::fs::read_to_string(folder.join("file0.html")).unwrap();
    assert!(summary.contains("<h1>Profile Summary</h1>"), "{summary}");
    assert!(summary.contains("prof_saved"));
    let pages = std::fs::read_dir(&folder).unwrap().count();
    assert_eq!(pages, 3);
    let page = std::fs::read_to_string(folder.join("file1.html")).unwrap();
    assert!(page.contains("href=\"file0.html\""));
    assert!(page.contains("Executed lines") || page.contains("Children"));

    // Bare profsave uses profile('info') and the default folder in the
    // current folder.
    let cwd = dir.path().to_str().unwrap().replace('\'', "''");
    run(&format!(
        r#"
        previous = pwd;
        cd('{cwd}');
        profile on
        prof_bare();
        profile off
        profsave
        cd(previous);
        function prof_bare()
            a = 1;
        end
    "#
    ));
    assert!(dir
        .path()
        .join("profile_results")
        .join("file0.html")
        .exists());
    assert!(dir
        .path()
        .join("profile_results")
        .join("file1.html")
        .exists());
}

#[test]
fn viewer_without_an_application_viewer_fails_explicitly() {
    run(r#"
        profile on
        try
            profile viewer
            error('expected an error');
        catch err
            assert(strcmp(err.identifier, 'RunMat:Profiler:ViewerUnavailable'), err.message);
        end
        % The viewer request stopped collection before failing.
        s = profile('status');
        assert(strcmp(s.ProfilerStatus, 'off'));
    "#);
}
