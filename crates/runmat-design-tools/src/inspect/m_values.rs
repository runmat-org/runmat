//! Design values computed by `.m` functions, run natively in a RunMat session.
//!
//! [`call_with_m_values`] calls a design tool with a value host set
//! ([`runmat_cad_wasm::runtime::values_host`]): a part whose dimension calls an `.m` function in the
//! workspace (`base = camBaseRadius(lift = input.lift, …) as m`) regenerates with the value the
//! function returns. Each call runs in a fresh session, so no state carries between calls.

use crate::{call, Files, ToolError};
use runmat_cad::value::m_functions::MRunner;
use runmat_cad_wasm::runtime::values_host::{with_value_host, ValueHost};
use runmat_core::design_value::{explain, functions_folder};
pub use runmat_core::design_value::{source_line, value_script};
use runmat_core::RunningComputation;
use runmat_execution::CancellationReason;
use runmat_filesystem::{FsProvider, NativeFsProvider};
use runmat_runtime::context::ComputationFiles;
use serde_json::Value as Json;
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

/// Runs `.m` functions in a RunMat session that only computes: the call, then the function's file
/// and its folder's other functions as local functions of one script. The session reads the files
/// of the project the function is in and has no other effect on the machine
/// ([`runmat_core::RunMatSession::for_computation`]).
pub struct SessionRunner {
    files: ProjectFiles,
    time_limit: Duration,
    /// Whether the person can set [`TIME_LIMIT_VARIABLE`] for this program: on a command line,
    /// and not in an app.
    can_set_limit: bool,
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
            can_set_limit: true,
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
            ..Self::in_app()
        }
    }

    /// Reads each function's own project on disk, in an app.
    pub fn in_app() -> Self {
        Self {
            can_set_limit: false,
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
            function: function.to_owned(),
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
                let faster = if self.can_set_limit {
                    format!(
                        "Make the function faster, or set {TIME_LIMIT_VARIABLE} to more seconds"
                    )
                } else {
                    "Make the function faster.".into()
                };
                stopped = Some((
                    Instant::now(),
                    name_place(
                        &running,
                        &format!(
                        "took longer than {limit} s, the time limit of a design value. {faster}"
                    ),
                    ),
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
    function: String,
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
        let folder = functions_folder(file, &self.function);
        // A design read from memory has no folder: its functions read no files.
        ComputationFiles::project(provider, &root, folder)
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
            .map_err(|error| explain(&self.script, &self.sources, &error))
        })
    }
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
