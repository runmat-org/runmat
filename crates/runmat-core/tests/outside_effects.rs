//! A run that may not reach outside RunMat: math, files, figures and meshes work, a program, outside code, the
//! network, web pages, the clipboard, saved secrets and changes to settings that later runs use
//! are refused, and the next run has its own rule.
#![cfg(not(target_arch = "wasm32"))]

use runmat_core::abi::{ExecutionRequest, HostExecutionPolicy, SourceInput};
use runmat_core::RunMatSession;
use runmat_gc::gc_test_context;
use runmat_runtime::context::outside_effects::{OutsideEffects, REFUSED};
use runmat_runtime::context::IsolatedMemoryPreferenceService;
use std::path::Path;
use std::rc::Rc;

/// Runs `text` and returns the code and message of its error, if it ended with one.
fn run(session: &mut RunMatSession, rule: OutsideEffects, text: &str) -> Result<(), String> {
    let request = ExecutionRequest::for_source(
        SourceInput::Text {
            name: "<outside effects>".into(),
            text: text.into(),
        },
        session.compat_mode(),
        HostExecutionPolicy::default(),
        session.workspace_handle(),
    )
    .with_outside_effects(rule);
    let response = futures::executor::block_on(session.execute_request(request));
    match response.result {
        Err(error) => Err(format!("{error:?}")),
        Ok(outcome) => outcome.with_owned(|outcome| {
            if outcome.has_errors() {
                Err(format!("{:?}", outcome.diagnostics))
            } else {
                Ok(())
            }
        }),
    }
}

fn refused(session: &mut RunMatSession, text: &str) {
    let error = run(session, OutsideEffects::Refused, text).expect_err(text);
    assert!(error.contains(REFUSED), "{text}: {error}");
}

fn path(folder: &Path, name: &str) -> String {
    folder.join(name).to_string_lossy().into_owned()
}

#[test]
fn math_and_files_run() {
    gc_test_context(|| {
        let folder = tempfile::tempdir().unwrap();
        let file = path(folder.path(), "a.csv");
        let mut session = RunMatSession::new().unwrap();
        run(
            &mut session,
            OutsideEffects::Refused,
            &format!("A = magic(4); writematrix(A, '{file}'); assert(isequal(readmatrix('{file}'), A)); y = cellfun(@(v) v + 1, {{1, 2}}); assert(sum(y) == 5);"),
        )
        .unwrap();
    });
}

/// Images, archives and HDF5 files of the project. The catalog names the network or native code
/// for these builtins.
#[test]
fn images_archives_and_hdf5_files_run() {
    gc_test_context(|| {
        let folder = tempfile::tempdir().unwrap();
        let file = |name| path(folder.path(), name);
        let (image, text, data) = (file("a.png"), file("a.txt"), file("a.h5"));
        let (zipped, unzipped, gunzipped) = (file("a.zip"), file("zipped"), file("gzipped"));
        let mut archive = zip::ZipWriter::new(std::fs::File::create(&zipped).unwrap());
        archive
            .start_file("a.txt", zip::write::SimpleFileOptions::default())
            .unwrap();
        std::io::Write::write_all(&mut archive, b"hello").unwrap();
        archive.finish().unwrap();
        let mut session = RunMatSession::new().unwrap();
        for text in [
            format!("A = uint8(magic(4)); imwrite(A, '{image}'); assert(isequal(imread('{image}'), A));"),
            format!("B = magic(4); h5write('{data}', '/b', B); assert(isequal(h5read('{data}', '/b'), B));"),
            format!("h5writeatt('{data}', '/b', 'unit', 'mm'); i = h5info('{data}', '/b'); assert(~isempty(i.Attributes)); h5disp('{data}');"),
            format!("hdf5write('{data}.old', '/b', B); assert(isequal(hdf5read('{data}.old', '/b'), B)); i = hdf5info('{data}.old');"),
            format!("s = B; save('{data}.mat', 's', '-v7.3'); t = load('{data}.mat'); assert(isequal(t.s, B));"),
            format!("names = unzip('{zipped}', '{unzipped}'); assert(strcmp(strtrim(fileread(names{{1}})), 'hello'));"),
            format!("writelines('hello', '{text}'); gzip('{text}'); names = gunzip('{text}.gz', '{gunzipped}'); assert(strcmp(strtrim(fileread(names{{1}})), 'hello'));"),
        ] {
            if let Err(error) = run(&mut session, OutsideEffects::Refused, &text) {
                panic!("{text}: {error}");
            }
        }
    });
}

#[test]
fn figures_open_and_close() {
    gc_test_context(|| {
        let mut session = RunMatSession::new().unwrap();
        for text in [
            "f = figure; plot(1:3); close(f);",
            "figure; plot(1:3); close;",
            "figure; surf(peaks(10)); figure; close all",
            "assert(isempty(findobj('Type', 'figure')));",
        ] {
            run(&mut session, OutsideEffects::Refused, text).expect(text);
        }
    });
}

/// A builtin for the project's files doesn't lead to the network or to outside code.
#[test]
fn a_web_address_and_a_filter_from_outside_are_refused() {
    gc_test_context(|| {
        let folder = tempfile::tempdir().unwrap();
        let out = path(folder.path(), "out");
        let mut session = RunMatSession::new().unwrap();
        // `close('clients')` is a form of RunMat's own.
        session.set_compat_mode(runmat_parser::CompatMode::RunMat);
        for text in [
            "A = imread('http://127.0.0.1:9/a.png');".to_owned(),
            format!("unzip('http://127.0.0.1:9/a.zip', '{out}');"),
            format!("gunzip('http://127.0.0.1:9/a.gz', '{out}');"),
            "close('clients');".to_owned(),
        ] {
            let error = run(&mut session, OutsideEffects::Refused, &text).expect_err(&text);
            let says = "uses the network, which this run isn't allowed to do";
            assert!(error.contains(REFUSED), "{text}: {error}");
            assert!(error.contains(says), "{text}: {error}");
        }

        // Another program's file, with a compression of its own that the library doesn't have.
        let packed = path(folder.path(), "lzf.h5");
        let written =
            include_bytes!("../../runmat-runtime/src/builtins/io/hdf5/native/tests/lzf.h5");
        std::fs::write(&packed, written).unwrap();
        run(
            &mut session,
            OutsideEffects::Refused,
            &format!("i = h5info('{packed}');"),
        )
        .unwrap();
        for text in [
            format!("x = h5read('{packed}', '/x');"),
            format!("h5write('{packed}', '/x', [3 4]);"),
        ] {
            let error = run(&mut session, OutsideEffects::Refused, &text).expect_err(&text);
            let says = "needs a filter from outside RunMat";
            assert!(error.contains(REFUSED), "{text}: {error}");
            assert!(error.contains(says), "{text}: {error}");
        }
    });
}

#[test]
fn a_program_is_refused_however_it_is_called() {
    gc_test_context(|| {
        let mut session = RunMatSession::new().unwrap();
        for text in [
            "system('echo hello');",
            "[status, text] = system('echo hello');",
            "feval('system', 'echo hello');",
            "f = @system; f('echo hello');",
            "eval('system(''echo hello'');');",
            "cellfun(@(command) system(command), {'echo hello'});",
        ] {
            refused(&mut session, text);
        }
    });
}

#[test]
fn outside_code_the_network_the_clipboard_and_secrets_are_refused() {
    gc_test_context(|| {
        let mut session = RunMatSession::new().unwrap();
        for text in [
            "x = py.math.sqrt(4);",
            "pyrun('x = 1');",
            "x = javaObject('java.lang.String', 'a');",
            "webread('http://127.0.0.1:9/a');",
            "t = tcpclient('127.0.0.1', 9);",
            "web('https://example.test/');",
            "clipboard('copy', 'a');",
            "text = clipboard('paste');",
            "s = getSecret('example');",
        ] {
            refused(&mut session, text);
        }
        for text in [
            "x = fileread('http://127.0.0.1:9/a.txt');",
            "x = readmatrix('s3://example/a.csv');",
        ] {
            let error = run(&mut session, OutsideEffects::Refused, text).expect_err(text);
            assert!(error.contains("isn't allowed to do"), "{text}: {error}");
        }
    });
}

/// The line before a refusal ran once, and the line after it didn't run.
#[test]
fn a_refused_run_stops_at_that_line_and_is_not_repeated() {
    gc_test_context(|| {
        let folder = tempfile::tempdir().unwrap();
        let count = path(folder.path(), "count.txt");
        let after = path(folder.path(), "after.txt");
        let mut session = RunMatSession::new().unwrap();
        refused(
            &mut session,
            &format!("f = fopen('{count}', 'a'); fprintf(f, 'x'); fclose(f); system('echo hello'); writelines('y', '{after}');"),
        );
        assert_eq!(std::fs::read_to_string(&count).unwrap(), "x");
        assert!(!Path::new(&after).exists());
    });
}

/// The person's run before and after the refused one can change them, and finds its own values.
#[test]
fn settings_later_runs_use_are_kept_and_temporary_ones_change() {
    gc_test_context(|| {
        let folder = tempfile::tempdir().unwrap();
        let folder = folder.path().to_string_lossy().into_owned();
        let settings = || Rc::new(IsolatedMemoryPreferenceService::new());
        let mut session = RunMatSession::new().unwrap();
        session.install_application_settings(settings()).unwrap();
        session.install_installation_settings(settings()).unwrap();
        run(
            &mut session,
            OutsideEffects::Open,
            "s = settings(); g = addGroup(s, 'tool'); x = addSetting(g, 'Width', 'PersonalValue', 7); x.InstallationValue = 5; before = userpath;",
        )
        .unwrap();
        for text in [
            "x.PersonalValue = 8;",
            "clearPersonalValue(x);",
            "x.InstallationValue = 8;",
            "clearInstallationValue(x);",
            "addGroup(s, 'other');",
            "addSetting(g, 'Height');",
            "removeSetting(g, 'Width');",
            "removeGroup(s, 'tool');",
            "s.matlab.commandwindow.NumericFormat.PersonalValue = 'long';",
            &format!("userpath('{folder}');"),
            "userpath('clear');",
            "userpath('reset');",
        ] {
            let error = run(&mut session, OutsideEffects::Refused, text).expect_err(text);
            assert!(error.contains(REFUSED), "{text}: {error}");
            let says = "changes settings that later runs use";
            assert!(error.contains(says), "{text}: {error}");
        }
        let read_and_temporary = "assert(isequal(userpath, before)); assert(x.PersonalValue == 7); assert(x.InstallationValue == 5); assert(hasSetting(g, 'Width')); x.TemporaryValue = 9; assert(x.ActiveValue == 9); clearTemporaryValue(x); assert(x.ActiveValue == 7);";
        run(&mut session, OutsideEffects::Refused, read_and_temporary).unwrap();
        run(&mut session, OutsideEffects::Open, read_and_temporary).unwrap();
        run(
            &mut session,
            OutsideEffects::Open,
            &format!("x.PersonalValue = 8; assert(x.PersonalValue == 8); clearInstallationValue(x); assert(~hasInstallationValue(x)); removeGroup(s, 'tool'); assert(~hasGroup(s, 'tool')); userpath('{folder}'); assert(isequal(userpath, '{folder}'));"),
        )
        .unwrap();
    });
}

#[test]
fn the_rule_belongs_to_one_run() {
    gc_test_context(|| {
        let mut session = RunMatSession::new().unwrap();
        let program = "status = system('echo hello'); assert(status == 0);";
        run(&mut session, OutsideEffects::Open, program).unwrap();
        refused(&mut session, program);
        run(&mut session, OutsideEffects::Open, program).unwrap();
    });
}

#[test]
fn a_worker_keeps_the_rule_of_its_run() {
    gc_test_context(|| {
        let mut session = RunMatSession::new().unwrap();
        run(
            &mut session,
            OutsideEffects::Refused,
            "f = parfeval(@(v) v + 1, 1, 2); assert(fetchOutputs(f) == 3);",
        )
        .unwrap();
        let error = run(
            &mut session,
            OutsideEffects::Refused,
            "f = parfeval(@system, 1, 'echo hello'); fetchOutputs(f);",
        )
        .expect_err("a worker's program");
        assert!(error.contains("isn't allowed to do"), "{error}");
    });
}

/// Cleanup code a run leaves in the workspace keeps that run's rule when a later run clears it.
#[test]
fn cleanup_left_behind_keeps_the_rule_of_its_run() {
    gc_test_context(|| {
        let folder = tempfile::tempdir().unwrap();
        let marker = path(folder.path(), "marker.txt");
        let mut session = RunMatSession::new().unwrap();
        run(
            &mut session,
            OutsideEffects::Refused,
            &format!("c = onCleanup(@() system('echo hello > \"{marker}\"'));"),
        )
        .unwrap();
        let _ = run(&mut session, OutsideEffects::Open, "clear c");
        assert!(!Path::new(&marker).exists());
    });
}
