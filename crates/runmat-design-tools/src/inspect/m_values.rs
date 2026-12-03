//! Design values computed by `.m` functions, run natively in a RunMat session.
//!
//! [`call_with_m_values`] calls a design tool with a value host set
//! ([`runmat_cad_wasm::runtime::values_host`]): a part whose dimension calls an `.m` function in the
//! workspace (`base = camBaseRadius(lift = input.lift, …) as m`) regenerates with the value the
//! function returns. Each call runs in a fresh session, so no state carries between calls.

use crate::{call, Files, ToolError};
use runmat_cad::value::m_functions::MRunner;
use runmat_cad_wasm::runtime::values_host::{with_value_host, ValueHost};
use runmat_core::abi::{DiagnosticSeverity, ExecutionRequest, HostExecutionPolicy, SourceInput};
use runmat_core::RunMatSession;
use runmat_language::m_calls::strip_comment_and_strings;
use runmat_value::Value;
use serde_json::Value as Json;

/// Runs `.m` functions in a RunMat session: the call, then the function's file and its folder's
/// other functions as local functions of one script.
pub struct SessionRunner;

impl MRunner for SessionRunner {
    fn call(
        &self,
        sources: &[(String, String)],
        function: &str,
        arguments: &[f64],
    ) -> Result<Vec<f64>, String> {
        let script = value_script(sources, function, arguments);
        // The session runs on a thread of its own. Called from inside a host's async runtime
        // (the CLI's `runmat check`), `block_on` on that runtime's thread never let the
        // session's own tasks finish, and the check spun at full CPU.
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .name("runmat-design-value".into())
                .stack_size(VALUE_THREAD_STACK_BYTES)
                .spawn_scoped(scope, || run_script(script))
                .map_err(|e| format!("cannot start the value thread: {e}"))?
                .join()
                .map_err(|_| "the value function's session panicked".to_owned())?
        })
    }

    fn runtime_version(&self) -> String {
        env!("CARGO_PKG_VERSION").into()
    }

    /// Workspace paths are native paths here ([`crate::workspace::source_path`]).
    fn file_digest(&self, path: &str) -> Option<String> {
        use sha2::Digest;
        let bytes = std::fs::read(path).ok()?;
        Some(format!(
            "sha256:{}",
            hex::encode(sha2::Sha256::digest(&bytes))
        ))
    }
}

/// The stack of the thread a value function's session runs on (as the CLI's command thread).
const VALUE_THREAD_STACK_BYTES: usize = 64 << 20;

/// Runs `script` in a fresh session and returns the numbers its call produced.
fn run_script(script: String) -> Result<Vec<f64>, String> {
    let mut session = RunMatSession::with_options(false, false).map_err(|e| e.to_string())?;
    let request = ExecutionRequest::for_source(
        SourceInput::Text {
            // An anonymous source: a named one takes a path identity, and `<function>.m`
            // would name the function's own file in the current folder.
            name: SCRIPT_NAME.into(),
            text: script,
        },
        session.compat_mode(),
        HostExecutionPolicy::default(),
        session.workspace_handle(),
    );
    let response = futures::executor::block_on(session.execute_request(request));
    let rooted = response.result.map_err(|e| e.to_string())?;
    // Read the result while it is still rooted.
    let outcome = rooted.value();
    if let Some(d) = outcome
        .diagnostics
        .iter()
        .find(|d| d.severity == DiagnosticSeverity::Error)
    {
        return Err(d.message.clone());
    }
    numbers(outcome.flow.durable_workspace_value())
}

/// The name of the script that makes a design value's call: `<…>` keeps it anonymous, with no
/// path identity of its own.
const SCRIPT_NAME: &str = "<design value call>";

/// The script that calls `function` on `arguments`: the call, then each function file of
/// `sources` as local functions. Scripts and class files in the folder are left out, and a file
/// whose functions have no closing `end` gets one after each, so the local functions close
/// where the file's functions do.
pub fn value_script(sources: &[(String, String)], function: &str, arguments: &[f64]) -> String {
    let args: Vec<String> = arguments.iter().map(|a| format!("{a:e}")).collect();
    let mut script = format!("{function}({})\n", args.join(", "));
    for (_, text) in sources.iter().filter(|(_, text)| is_function_file(text)) {
        script.push('\n');
        if functions_are_closed(text) {
            script.push_str(text);
        } else {
            let mut first = true;
            for line in text.lines() {
                if starts_function(line) {
                    if !first {
                        script.push_str("end\n");
                    }
                    first = false;
                }
                script.push_str(line);
                script.push('\n');
            }
            script.push_str("end");
        }
        script.push('\n');
    }
    script
}

/// The code words of `line` outside comments, strings and brackets, with the bracket depth at
/// its end carried in `depth`.
fn code_words(line: &str, depth: &mut i32) -> Vec<String> {
    let code = strip_comment_and_strings(line);
    let mut words = Vec::new();
    let mut word = String::new();
    for c in code.chars().chain(std::iter::once(' ')) {
        if c.is_alphanumeric() || c == '_' {
            word.push(c);
            continue;
        }
        if !word.is_empty() {
            if *depth == 0 && !word.starts_with(|c: char| c.is_ascii_digit()) {
                words.push(std::mem::take(&mut word));
            }
            word.clear();
        }
        match c {
            '(' | '[' | '{' => *depth += 1,
            ')' | ']' | '}' => *depth = (*depth - 1).max(0),
            _ => {}
        }
    }
    words
}

/// Whether the first code line of `text` is a `function` line (a function file, not a script
/// or a class file).
fn is_function_file(text: &str) -> bool {
    text.lines()
        .map(|line| strip_comment_and_strings(line).trim().to_owned())
        .find(|line| !line.is_empty())
        .is_some_and(|line| {
            line == "function" || line.starts_with("function ") || line.starts_with("function[")
        })
}

fn starts_function(line: &str) -> bool {
    let code = strip_comment_and_strings(line);
    let code = code.trim_start();
    code == "function" || code.starts_with("function ") || code.starts_with("function[")
}

/// Whether the functions of a function file close with `end`: MATLAB requires all or none to.
/// The file's statement-level `end`s match its blocks with the functions counted, or without.
fn functions_are_closed(text: &str) -> bool {
    const OPENERS: [&str; 7] = ["if", "for", "parfor", "while", "switch", "try", "spmd"];
    let (mut depth, mut blocks, mut functions, mut ends) = (0, 0, 0, 0);
    for line in text.lines() {
        for word in code_words(line, &mut depth) {
            match word.as_str() {
                "function" => functions += 1,
                "end" => ends += 1,
                w if OPENERS.contains(&w) => blocks += 1,
                _ => {}
            }
        }
    }
    functions == 0 || ends >= blocks + functions
}

fn numbers(value: Option<&Value>) -> Result<Vec<f64>, String> {
    match value {
        Some(Value::Num(v)) => Ok(vec![*v]),
        Some(Value::Bool(b)) => Ok(vec![f64::from(u8::from(*b))]),
        Some(Value::Tensor(t)) => Ok(t.materialize_f64()),
        Some(other) => Err(format!(
            "returned {}, not a number",
            runmat_core::matlab_class_name(other)
        )),
        None => Err("returned no value".into()),
    }
}

/// Runs `f` with `.m` design values served from `files` by a [`SessionRunner`]: parts regenerate
/// with their computed values, and circuits compile with theirs
/// ([`crate::circuit_values::circuit_options`]).
pub fn with_m_values<R>(files: &Files, f: impl FnOnce() -> R) -> R {
    let host = ValueHost {
        files: files.clone(),
        runner: Box::new(SessionRunner),
    };
    with_value_host(host, f)
}

/// [`call`] with `.m` design values served from `files` by a [`SessionRunner`].
pub fn call_with_m_values(tool: &str, input: Json, files: &Files) -> Result<Json, ToolError> {
    with_m_values(files, || call(tool, input, files))
}
