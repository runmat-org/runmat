//! Design values computed by `.m` functions, run natively in a RunMat session.
//!
//! [`call_with_m_values`] calls a design tool with a value host set
//! ([`runmat_cad_wasm::runtime::values_host`]): a part whose dimension calls an `.m` function in the
//! workspace (`base = camBaseRadius(lift = input.lift, …) as m`) regenerates with the value the
//! function returns. Each call runs in a fresh session, so no state carries between calls.

mod outside_code;
mod shown_paths;

use crate::{call, Files, ToolError};
use outside_code::{ask, for_the_person, scope_decision};
pub use outside_code::{
    ask_outside_code, outside_code_for, with_outside_code_host, with_outside_code_host_in,
    OutsideCode, OutsideCodeHost, OutsideCodeKind, OutsideCodeUse, ValueError,
};
pub use runmat_cad::value::m_functions::MRunner;
use runmat_cad_wasm::runtime::values_host::{with_value_host, ValueHost};
use runmat_core::design_value::{explain, functions_folder, DesignCall};
use runmat_core::RunningComputation;
use runmat_execution::CancellationReason;
use runmat_filesystem::{FsProvider, NativeFsProvider, ProjectReads};
use runmat_runtime::context::{ComputationFiles, ProjectAccess};
use serde_json::Value as Json;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

/// Runs `.m` functions in a RunMat session that only computes: the call, then the function's file
/// and its folder's other functions as local functions of one script. The session reads the files
/// of the project the function is in and has no other effect on the machine
/// ([`runmat_core::RunMatSession::for_computation`]). Python, Java, MEX functions, native libraries
/// and other programs run only where the person allowed them ([`OutsideCode`]).
pub struct SessionRunner {
    files: ProjectFiles,
    time_limit: Duration,
    /// Whether the person can set [`TIME_LIMIT_VARIABLE`] for this program: on a command line,
    /// and not in an app.
    can_set_limit: bool,
    outside_code: OutsideCode,
    /// Where the project's files that the values read or look for are noted.
    reads: Option<ProjectReads>,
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
        on_disk: Option<HostFolder>,
    },
}

/// Where a host keeps its open project on this computer.
#[derive(Clone)]
struct HostFolder {
    folder: PathBuf,
    /// Whether every file of the project is there, so a session can read them from it.
    complete: bool,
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
            outside_code: OutsideCode::Never,
            reads: None,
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
            files: ProjectFiles::Host {
                provider,
                root,
                on_disk: None,
            },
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

    /// Where the project of [`Self::for_project`] is on this computer: programs start there, and
    /// Python modules beside a function are found there. `complete` says that the folder holds
    /// every file of the project. MEX functions need that.
    pub fn in_folder(mut self, folder: PathBuf, complete: bool) -> Self {
        if let ProjectFiles::Host { on_disk, .. } = &mut self.files {
            *on_disk = Some(HostFolder { folder, complete });
        }
        self
    }

    /// Whether the values may run outside code. [`MRunner::call`] asks the thread's
    /// [`OutsideCodeHost`] instead, when there is one.
    pub fn with_outside_code(mut self, decision: OutsideCode) -> Self {
        self.outside_code = decision;
        self
    }

    /// Notes in `reads` the project's files that the values read or look for, so a host that keeps
    /// a result knows when to compute it again.
    pub fn noting_reads(mut self, reads: ProjectReads) -> Self {
        self.reads = Some(reads);
        self
    }

    pub fn with_time_limit(mut self, limit: Duration) -> Self {
        self.time_limit = limit;
        self
    }

    /// Calls `function` as [`MRunner::call`] does, stopped early when `stop` reports true.
    pub fn call_until(
        &self,
        sources: &[(String, String)],
        function: &str,
        arguments: &[f64],
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<f64>, ValueError> {
        self.compute(sources, function, arguments, self.outside_code, stop)
    }

    fn compute(
        &self,
        sources: &[(String, String)],
        function: &str,
        arguments: &[f64],
        outside_code: OutsideCode,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<f64>, ValueError> {
        self.answer(sources, function, arguments, outside_code, stop)
            .map_err(shown_paths::in_error)
    }

    /// The numbers, or the error with paths as the session has them.
    fn answer(
        &self,
        sources: &[(String, String)],
        function: &str,
        arguments: &[f64],
        outside_code: OutsideCode,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<f64>, ValueError> {
        if let Some(message) = stuck().first() {
            return Err(message.clone().into());
        }
        let call = DesignCall::new(sources.to_vec(), function.to_owned(), arguments.to_vec());
        let run = Run {
            call: call.clone(),
            files: self.files.clone(),
            file: sources.first().map(|(path, _)| PathBuf::from(path)),
            outside_code: outside_code == OutsideCode::Allowed,
            reads: self.reads.clone(),
        };
        if run.outside_code {
            self.note_outside_files(sources);
        }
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
            .map_err(|e| ValueError::from(format!("cannot start the value thread: {e}")))?;
        let deadline = Instant::now() + self.time_limit;
        let mut stopped: Option<(Instant, String)> = None;
        let mut running: Option<RunningComputation> = None;
        // The line the function was at when it was stopped, else its file.
        let name_place = |running: &Option<RunningComputation>, message: &str| {
            let at = running.as_ref().and_then(|running| running.place.at());
            match at.and_then(|at| call.line(&at)) {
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
                        (Err(_), Some((_, why))) => Err(why.into()),
                        (Err(error), None) => Err(for_the_person(error, outside_code, function)),
                        (Ok(numbers), _) => Ok(numbers),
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
                    let why = if why == STOPPED { why.clone() } else { message };
                    return Err(why.into());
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
        let project = self.project_folder(sources);
        let decision = scope_decision(project.as_deref()).unwrap_or(self.outside_code);
        let run = |decision| self.compute(sources, function, arguments, decision, &|| false);
        let answer = match (run(decision), &project) {
            (
                Err(ValueError {
                    outside: Some(used),
                    ..
                }),
                Some(project),
            ) if decision == OutsideCode::Ask && ask(project, &used) => run(OutsideCode::Allowed),
            (answer, _) => answer,
        };
        answer.map_err(|error| error.message)
    }

    fn outside_code_allowed(&self, file: &str) -> bool {
        let project = self.project_of(Path::new(file));
        scope_decision(project.as_deref()).unwrap_or(self.outside_code) == OutsideCode::Allowed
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

/// One value's call and the project it reads.
struct Run {
    call: DesignCall,
    files: ProjectFiles,
    /// The function's file.
    file: Option<PathBuf>,
    /// Whether the session may run outside code.
    outside_code: bool,
    reads: Option<ProjectReads>,
}

impl SessionRunner {
    /// The project's real folder on this computer, with links resolved.
    fn project_of(&self, file: &Path) -> Option<PathBuf> {
        let folder = match &self.files {
            ProjectFiles::OnDisk => crate::workspace::project_root(file),
            ProjectFiles::Host { on_disk, .. } => on_disk.as_ref()?.folder.clone(),
        };
        folder.canonicalize().ok()
    }

    /// Notes the libraries, MEX functions and Python modules beside the functions. Outside code
    /// opens them itself, so the session doesn't see them being read.
    fn note_outside_files(&self, sources: &[(String, String)]) {
        let Some(reads) = &self.reads else { return };
        for (file, text) in sources {
            let file = Path::new(file);
            let root = match &self.files {
                ProjectFiles::OnDisk => crate::workspace::project_root(file),
                ProjectFiles::Host { root, .. } => root.clone(),
            };
            let Some(folder) = file.parent().and_then(|f| f.strip_prefix(&root).ok()) else {
                continue;
            };
            for beside in runmat_language::m_calls::interop_candidates(text) {
                reads.note_file(&folder.join(beside));
            }
        }
    }

    fn project_folder(&self, sources: &[(String, String)]) -> Option<PathBuf> {
        self.project_of(Path::new(&sources.first()?.0))
    }
}

impl Run {
    async fn project(&self) -> ComputationFiles {
        let Some(file) = &self.file else {
            return ComputationFiles::none();
        };
        let mut file = file.clone();
        let (provider, root, on_disk): (Arc<dyn FsProvider>, _, _) = match &self.files {
            ProjectFiles::OnDisk => {
                let root = crate::workspace::project_root(&file);
                (Arc::new(NativeFsProvider), root.clone(), Some(root))
            }
            ProjectFiles::Host {
                provider,
                root,
                on_disk,
            } => match (on_disk, file.strip_prefix(root)) {
                // A MEX function is loaded by its path on this computer.
                (Some(host), Ok(inside)) if self.outside_code && host.complete => {
                    file = host.folder.join(inside);
                    let folder = host.folder.clone();
                    (Arc::new(NativeFsProvider), folder.clone(), Some(folder))
                }
                _ => {
                    let folder = on_disk.as_ref().map(|host| host.folder.clone());
                    (provider.clone(), root.clone(), folder)
                }
            },
        };
        // A design read from memory has no folder: its functions read no files.
        ComputationFiles::open(
            provider,
            ProjectAccess {
                root: &root,
                functions: functions_folder(&file, &self.call.function),
                outside_code: self.outside_code,
                on_disk: on_disk.as_deref(),
                reads: self.reads.as_ref(),
            },
        )
        .await
        .unwrap_or_else(|_| ComputationFiles::none())
    }

    /// Makes the call in a fresh session and returns the numbers its call produced.
    fn run(self, started: &mpsc::Sender<RunningComputation>) -> Result<Vec<f64>, ValueError> {
        futures::executor::block_on(async {
            let files = self.project().await;
            runmat_core::compute_numbers(files, &self.call, |running| {
                let _ = started.send(running);
            })
            .await
            .map_err(|error| {
                let message = explain(&error);
                let outside = error.outside_code.map(|refused| {
                    let place = refused.at.and_then(|at| self.call.line(&at));
                    OutsideCodeUse {
                        kind: refused.kind,
                        function: refused.name,
                        line: place.as_ref().map(|(_, line)| *line),
                        file: place.map(|(file, _)| file),
                    }
                });
                ValueError { message, outside }
            })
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

/// Lets studies in this process use parts whose dimensions `.m` functions compute.
pub fn install_for_studies() {
    runmat_runtime::geometry::design_source::install_design_value_runner(|| {
        Box::new(SessionRunner::default())
    });
}

/// [`call`] with `.m` design values served from `files` by a [`SessionRunner`].
pub fn call_with_m_values(tool: &str, input: Json, files: &Files) -> Result<Json, ToolError> {
    with_m_values(files, || call(tool, input, files))
}
