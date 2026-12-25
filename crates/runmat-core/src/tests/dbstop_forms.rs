//! dbstop forms from the R2026a reference
//! (https://www.mathworks.com/help/releases/R2026a/matlab/ref/dbstop.html)
//! that pause a real file run: in file, in file if expression, in file at a
//! local function, the filemarker form, function-call syntax, dbstatus and
//! dbclear.

use super::*;
use std::sync::{Arc, Mutex};

const MAIN: &str = "function y = formsMain(x)\ny = x + 1;\ny = formsHelper(y);\nend\nfunction z = formsHelper(w)\nz = w * 2;\nend\n";

fn request(
    session: &mut RunMatSession,
    text: &str,
) -> runmat_runtime::execution::RootedResult<crate::abi::ExecutionOutcome> {
    block_on(session.execute_request(crate::abi::ExecutionRequest {
        source: crate::abi::SourceInput::Text {
            name: "<dbstop forms>".into(),
            text: text.into(),
        },
        compatibility: crate::CompatMode::RunMat,
        host_policy: crate::abi::HostExecutionPolicy::default(),
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: crate::abi::WorkspaceHandle(uuid::Uuid::from_u128(97)),
        outside_effects: Default::default(),
    }))
    .result
    .unwrap_or_else(|error| panic!("request failed: {text}\n{error:?}"))
}

#[test]
fn file_function_and_conditional_forms_pause_where_documented() {
    // The script below runs `cd` into the fixture directory. Hold the provider
    // lock and restore the working directory before the directory is removed,
    // even when an assertion fails, so later tests keep a valid cwd.
    let _filesystem = cwd_lock();
    let temp = tempfile::tempdir().unwrap();
    let _cwd = push_cwd(temp.path());
    std::fs::write(temp.path().join("formsMain.m"), MAIN).unwrap();
    let file = temp.path().join("formsMain.m");
    let file = file.to_str().unwrap().replace('\'', "''");
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let prompts = Arc::new(Mutex::new(Vec::new()));
    let seen = prompts.clone();
    session.install_async_input_handler(move |input| {
        seen.lock().unwrap().push(input.prompt.clone());
        async { Ok(crate::InputResponse::Line("dbcont".into())) }
    });
    let cd = format!(
        "cd('{}');",
        temp.path().to_str().unwrap().replace('\'', "''")
    );
    let setup = request(&mut session, &cd);
    assert!(!setup.has_errors(), "{setup:?}");
    drop(setup);

    // (form, expected pauses for formsMain(1), dbstatus check)
    let cases: [(String, &[&str], &str); 6] = [
        // dbstop in file: the first executable line.
        (
            format!("dbstop in '{file}'"),
            &["Paused at line 2\nK>> "],
            "b = dbstatus; assert(isscalar(b) && b.line == 2);",
        ),
        // dbstop in file if expression: first executable line, only when true.
        (
            format!("dbstop in '{file}' if x > 5"),
            &[],
            "b = dbstatus; assert(b.line == 2 && strcmp(b.expression{1}, 'x > 5'));",
        ),
        (
            format!("dbstop in '{file}' if x == 1"),
            &["Paused at line 2\nK>> "],
            "b = dbstatus; assert(b.line == 2);",
        ),
        // dbstop in file at location: a local function name.
        (
            format!("dbstop in '{file}' at formsHelper"),
            &["Paused at line 6\nK>> "],
            "b = dbstatus; assert(b.line == 6);",
        ),
        // A filemarker names the local function.
        (
            format!("dbstop in '{file}>formsHelper'"),
            &["Paused at line 6\nK>> "],
            "b = dbstatus; assert(b.line == 6);",
        ),
        // Function syntax with a line and a condition.
        (
            format!("dbstop('in', '{file}', 'at', '3', 'if', 'y == 2')"),
            &["Paused at line 3\nK>> "],
            "b = dbstatus; assert(b.line == 3);",
        ),
    ];
    for (form, expected, status) in cases {
        let registered = request(&mut session, &format!("dbclear all; {form};"));
        assert!(!registered.has_errors(), "{form}: {registered:?}");
        drop(registered);
        let checked = request(&mut session, status);
        assert!(!checked.has_errors(), "{form}: {checked:?}");
        drop(checked);
        prompts.lock().unwrap().clear();
        let run = request(&mut session, "y = formsMain(1); assert(y == 4);");
        assert!(!run.has_errors(), "{form}: {run:?}");
        drop(run);
        assert_eq!(prompts.lock().unwrap().as_slice(), expected, "{form}");
    }

    // dbclear in file removes the breakpoints; the next run does not pause.
    let cleared = request(
        &mut session,
        &format!("dbclear('in', '{file}'); b = dbstatus; assert(isempty(b));"),
    );
    assert!(!cleared.has_errors(), "{cleared:?}");
    drop(cleared);
    prompts.lock().unwrap().clear();
    let run = request(&mut session, "y = formsMain(1);");
    assert!(!run.has_errors(), "{run:?}");
    drop(run);
    assert!(prompts.lock().unwrap().is_empty());

    // A location cannot be combined with a filemarker: a syntax error.
    let invalid = block_on(session.execute_request(crate::abi::ExecutionRequest {
        source: crate::abi::SourceInput::Text {
            name: "<dbstop forms>".into(),
            text: format!("dbstop in '{file}>formsHelper' at 6"),
        },
        compatibility: crate::CompatMode::RunMat,
        host_policy: crate::abi::HostExecutionPolicy::default(),
        requested_outputs: runmat_hir::RequestedOutputCount::Zero,
        workspace: crate::abi::WorkspaceHandle(uuid::Uuid::from_u128(97)),
        outside_effects: Default::default(),
    }));
    let message = match invalid.result {
        Err(error) => format!("{error:?}"),
        Ok(outcome) => format!("{:?}", outcome.has_errors()),
    };
    assert!(message.contains("function marker"), "{message}");
}
