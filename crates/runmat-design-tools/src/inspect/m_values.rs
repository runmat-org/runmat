//! Design values computed by `.m` functions, run natively in a RunMat session.
//!
//! [`call_with_m_values`] calls a design tool with a value host set
//! ([`runmat_cad_wasm::runtime::values_host`]): a part whose dimension calls an `.m` function in the
//! workspace (`base = camBaseRadius(lift = input.lift, …) as m`) regenerates with the value the
//! function returns. Each call runs in a fresh session, so no state carries between calls.

use crate::{call, Files, ToolError};
use runmat_cad::value::m_functions::MRunner;
use runmat_cad_wasm::runtime::values_host::{with_value_host, ValueHost};
use runmat_core::RunningComputation;
use runmat_execution::CancellationReason;
use runmat_filesystem::{FsProvider, NativeFsProvider};
use runmat_language::m_calls::strip_comment_and_strings;
use runmat_runtime::context::ComputationFiles;
use serde_json::Value as Json;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

/// Runs `.m` functions in a RunMat session that only computes: the call, then the function's file
/// and its folder's other functions as local functions of one script. The session reads the files
/// of the project the function is in and has no other effect on the machine
/// ([`runmat_core::RunMatSession::for_computation`]).
pub struct SessionRunner {
    files: ProjectFiles,
    time_limit: Duration,
}

/// Where a value's function reads its project's files.
#[derive(Clone)]
enum ProjectFiles {
    /// The folder on disk that holds the function's project ([`crate::workspace::project_root`]).
    OnDisk,
    /// The project a host has open.
    Host {
        provider: Arc<dyn FsProvider>,
        root: PathBuf,
    },
}

/// How long one value may run when nobody sets a limit.
pub const DEFAULT_TIME_LIMIT: Duration = Duration::from_secs(60);

/// Sets the time limit of one design value, in seconds.
pub const TIME_LIMIT_VARIABLE: &str = "RUNMAT_DESIGN_VALUE_TIME_LIMIT";

/// How long a value that was told to stop may take to stop.
const STOP_GRACE: Duration = Duration::from_secs(2);

/// What to tell the person about each value that was told to stop and is still running. No other
/// starts until they have ended, so values that can't be stopped don't add up.
static STUCK: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The answer when the host stops a value itself.
const STOPPED: &str = "stopped";

const COULD_NOT_STOP: &str = "A design value took too long and couldn't be stopped. Restart the app to compute design values again.";

fn stuck() -> std::sync::MutexGuard<'static, Vec<String>> {
    STUCK.lock().unwrap_or_else(|error| error.into_inner())
}

impl Default for SessionRunner {
    fn default() -> Self {
        let time_limit = std::env::var(TIME_LIMIT_VARIABLE)
            .ok()
            .and_then(|text| time_limit(&text))
            .unwrap_or(DEFAULT_TIME_LIMIT);
        Self {
            files: ProjectFiles::OnDisk,
            time_limit,
        }
    }
}

fn time_limit(text: &str) -> Option<Duration> {
    let seconds: f64 = text.trim().parse().ok()?;
    (seconds > 0.0)
        .then(|| Duration::try_from_secs_f64(seconds).ok())
        .flatten()
}

impl SessionRunner {
    /// Reads the project at `root` through `provider`, the files a host has open.
    pub fn for_project(provider: Arc<dyn FsProvider>, root: PathBuf) -> Self {
        Self {
            files: ProjectFiles::Host { provider, root },
            ..Self::default()
        }
    }

    pub fn with_time_limit(mut self, limit: Duration) -> Self {
        self.time_limit = limit;
        self
    }

    /// [`MRunner::call`], stopped early when `stop` reports true.
    pub fn call_until(
        &self,
        sources: &[(String, String)],
        function: &str,
        arguments: &[f64],
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<f64>, String> {
        if let Some(message) = stuck().first() {
            return Err(message.clone());
        }
        let script = value_script(sources, function, arguments);
        let run = Run {
            script: script.clone(),
            files: self.files.clone(),
            sources: sources.to_vec(),
            file: sources.first().map(|(path, _)| PathBuf::from(path)),
            packages: function.split('.').count() - 1,
        };
        // The session runs on a thread of its own. Called from inside a host's async runtime
        // (the CLI's `runmat check`), `block_on` on that runtime's thread never let the
        // session's own tasks finish, and the check spun at full CPU.
        let (started, session) = mpsc::channel();
        let (finished, result) = mpsc::channel();
        std::thread::Builder::new()
            .name("runmat-design-value".into())
            .stack_size(VALUE_THREAD_STACK_BYTES)
            .spawn(move || {
                let _ = finished.send(run.run(&started));
            })
            .map_err(|e| format!("cannot start the value thread: {e}"))?;
        let deadline = Instant::now() + self.time_limit;
        let mut stopped: Option<(Instant, String)> = None;
        let mut running: Option<RunningComputation> = None;
        // The line the function was at when it was stopped, else its file.
        let name_place = |running: &Option<RunningComputation>, message: &str| {
            let at = running.as_ref().and_then(|running| running.place.at());
            match at.and_then(|at| source_line(&script, sources, at)) {
                Some((file, line)) => format!("{file}:{line}: {message}"),
                None => match sources.first() {
                    Some((file, _)) => format!("{file}: {message}"),
                    None => message.to_owned(),
                },
            }
        };
        loop {
            match result.recv_timeout(Duration::from_millis(20)) {
                Ok(answer) => {
                    return match (answer, stopped) {
                        (Err(_), Some((_, why))) => Err(why),
                        (answer, _) => answer,
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("the value function's session panicked".into())
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
            running = running.or_else(|| session.try_recv().ok());
            if let Some((at, why)) = &stopped {
                // The function is inside one long calculation that doesn't look for a stop.
                // Its thread ends when that does; it can't reach anything meanwhile.
                if at.elapsed() > STOP_GRACE {
                    let message = name_place(&running, COULD_NOT_STOP);
                    stuck().push(message.clone());
                    let ended = message.clone();
                    std::thread::spawn(move || {
                        let _ = result.recv();
                        let mut stuck = stuck();
                        if let Some(at) = stuck.iter().position(|message| *message == ended) {
                            stuck.remove(at);
                        }
                    });
                    return Err(if why == STOPPED { why.clone() } else { message });
                }
            } else if stop() {
                stopped = Some((Instant::now(), STOPPED.into()));
            } else if Instant::now() > deadline {
                let limit = self.time_limit.as_secs_f64();
                stopped = Some((
                    Instant::now(),
                    name_place(&running, &format!(
                        "took longer than {limit} s, the time limit of a design value. Make the function faster, or set {TIME_LIMIT_VARIABLE} to more seconds"
                    )),
                ));
            }
            if let (Some(_), Some(source)) = (&stopped, &running) {
                source.interrupt.cancel(CancellationReason::Deadline);
            }
        }
    }
}

impl MRunner for SessionRunner {
    fn call(
        &self,
        sources: &[(String, String)],
        function: &str,
        arguments: &[f64],
    ) -> Result<Vec<f64>, String> {
        self.call_until(sources, function, arguments, &|| false)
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

/// The stack of the thread a value function's session runs on. It holds every
/// call a value may be inside; the system gives memory only to the part that is used.
const VALUE_THREAD_STACK_BYTES: usize = 256 << 20;

/// One value's script and the project it reads.
struct Run {
    script: String,
    files: ProjectFiles,
    sources: Vec<(String, String)>,
    /// The function's file.
    file: Option<PathBuf>,
    /// How many packages the function is in (`cams.lift` is in one).
    packages: usize,
}

impl Run {
    async fn project(&self) -> ComputationFiles {
        let Some(file) = &self.file else {
            return ComputationFiles::none();
        };
        let (provider, root): (Arc<dyn FsProvider>, _) = match &self.files {
            ProjectFiles::OnDisk => (
                Arc::new(NativeFsProvider),
                crate::workspace::project_root(file),
            ),
            ProjectFiles::Host { provider, root } => (provider.clone(), root.clone()),
        };
        // A package function is found from the folder that holds its packages. Relative names
        // otherwise start where the command runs, when that is in the project, else at its root.
        let folder = if self.packages > 0 {
            file.ancestors()
                .nth(self.packages + 1)
                .map(Path::to_path_buf)
        } else if matches!(self.files, ProjectFiles::OnDisk) {
            std::env::current_dir().ok()
        } else {
            None
        };
        // A design read from memory has no folder: its functions read no files.
        ComputationFiles::project(provider, &root, folder.as_deref())
            .await
            .unwrap_or_else(|_| ComputationFiles::none())
    }

    /// Runs the script in a fresh session and returns the numbers its call produced.
    fn run(self, started: &mpsc::Sender<RunningComputation>) -> Result<Vec<f64>, String> {
        futures::executor::block_on(async {
            let files = self.project().await;
            runmat_core::compute_numbers(files, self.script.clone(), |running| {
                let _ = started.send(running);
            })
            .await
            .map_err(|error| {
                let place = error
                    .at
                    .and_then(|at| source_line(&self.script, &self.sources, at))
                    // Evaluated text has no place in a file: name the line that evaluates it.
                    .or_else(|| {
                        error.callstack.iter().rev().find_map(|frame| {
                            let line = frame.rsplit(':').nth(1)?.parse::<usize>().ok()?;
                            let at = self
                                .script
                                .split_inclusive('\n')
                                .take(line.checked_sub(1)?)
                                .map(str::len)
                                .sum();
                            source_line(&self.script, &self.sources, at)
                        })
                    });
                match place {
                    Some((file, line)) => format!("{file}:{line}: {}", error.message),
                    None => error.to_string(),
                }
            })
        })
    }
}

/// The script that calls `function` on `arguments`: the call, then each function file of
/// `sources` as local functions. Scripts and class files in the folder are left out, and a file
/// whose functions have no closing `end` gets one after each, so the local functions close
/// where the file's functions do.
pub fn value_script(sources: &[(String, String)], function: &str, arguments: &[f64]) -> String {
    let args: Vec<String> = arguments.iter().map(|a| format!("{a:e}")).collect();
    let mut script = format!("{function}({})\n", args.join(", "));
    if function.contains('.') {
        // A package function is called from its file: a local function has no package.
        return script;
    }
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

/// The file and line that byte `at` of a [`value_script`] came from. The script is the call, then
/// each function file after an empty line, with an `end` added where a file leaves its functions
/// open.
pub fn source_line(
    script: &str,
    sources: &[(String, String)],
    at: usize,
) -> Option<(String, usize)> {
    let wanted = script.get(..at)?.matches('\n').count();
    let written: Vec<&str> = script.lines().collect();
    let mut next = 1;
    for (path, text) in sources.iter().filter(|(_, text)| is_function_file(text)) {
        next += 1; // The empty line before the file.
        for (index, line) in text.lines().enumerate() {
            while written.get(next).is_some_and(|written| *written != line) {
                next += 1;
            }
            if next == wanted {
                return Some((path.clone(), index + 1));
            }
            next += 1;
        }
        if !functions_are_closed(text) {
            next += 1; // The last function's `end`.
        }
    }
    None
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

/// Runs `f` with `.m` design values served from `files` by a [`SessionRunner`]: parts regenerate
/// with their computed values, and circuits compile with theirs
/// ([`crate::circuit_values::circuit_options`]).
pub fn with_m_values<R>(files: &Files, f: impl FnOnce() -> R) -> R {
    let host = ValueHost {
        files: files.clone(),
        runner: Box::new(SessionRunner::default()),
    };
    with_value_host(host, f)
}

/// [`call`] with `.m` design values served from `files` by a [`SessionRunner`].
pub fn call_with_m_values(tool: &str, input: Json, files: &Files) -> Result<Json, ToolError> {
    with_m_values(files, || call(tool, input, files))
}
