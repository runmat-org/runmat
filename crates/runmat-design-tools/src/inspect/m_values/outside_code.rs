//! Whether design values may run outside code: Python, Java, MEX functions, native libraries and
//! other programs.
//!
//! They may not, unless a host says so for the value's project. A host is set for a scope
//! ([`with_outside_code_host`]). It decides by the project's real folder, and it is asked about
//! each project at most once in its scope, when a value failed because of the refusal.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::rc::Rc;

pub use runmat_runtime::context::computation_only::OutsideCodeKind;

/// What a host decided about a project's outside code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutsideCode {
    /// Refused, and nobody can allow it here.
    Never,
    /// Refused until the person allows it.
    Ask,
    Allowed,
}

/// The call that was refused.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct OutsideCodeUse {
    pub kind: OutsideCodeKind,
    /// The function called, as the code names it: `pyrun`, `py.math.pow`.
    pub function: String,
    /// The file the call is in, as people write its path. None outside the sources given.
    pub file: Option<String>,
    /// Counts from 1.
    pub line: Option<usize>,
}

/// Why a value has no number.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ValueError {
    pub message: String,
    /// The first call that was refused because it runs outside code, also when the function
    /// caught that error and failed later.
    pub outside: Option<OutsideCodeUse>,
}

impl std::fmt::Display for ValueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ValueError {}

impl From<String> for ValueError {
    fn from(message: String) -> Self {
        Self {
            message,
            outside: None,
        }
    }
}

impl From<&str> for ValueError {
    fn from(message: &str) -> Self {
        message.to_owned().into()
    }
}

/// Decides for the projects of a scope. `project` is a project's real folder, with links
/// resolved. Both methods run on the thread that computes the design, and the time they take
/// doesn't count toward a value's time limit.
pub trait OutsideCodeHost {
    /// What holds for `project` now.
    fn decision(&self, project: &Path) -> OutsideCode;
    /// A value of `project` failed because `used` was refused. Asks the person, and returns what
    /// holds after that. Called at most once for a project in one scope.
    fn refused(&self, project: &Path, used: &OutsideCodeUse) -> OutsideCode;
}

struct Scope {
    host: Rc<dyn OutsideCodeHost>,
    asked: RefCell<BTreeSet<PathBuf>>,
}

thread_local! {
    static SCOPE: RefCell<Option<Rc<Scope>>> = const { RefCell::new(None) };
}

/// Runs `f` with `host` deciding for the design values computed on this thread, then restores
/// the previous host.
pub fn with_outside_code_host<R>(host: Rc<dyn OutsideCodeHost>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Rc<Scope>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let previous = self.0.take();
            SCOPE.with(|scope| *scope.borrow_mut() = previous);
        }
    }
    let scope = Rc::new(Scope {
        host,
        asked: RefCell::default(),
    });
    let _restore = Restore(SCOPE.with(|current| current.replace(Some(scope))));
    f()
}

/// [`with_outside_code_host`] for a command that waits: `host` decides whenever `command` runs.
pub async fn with_outside_code_host_in<F: std::future::Future>(
    host: Rc<dyn OutsideCodeHost>,
    command: F,
) -> F::Output {
    struct Shared(Rc<dyn OutsideCodeHost>, RefCell<BTreeSet<PathBuf>>);
    impl OutsideCodeHost for Shared {
        fn decision(&self, project: &Path) -> OutsideCode {
            self.0.decision(project)
        }
        fn refused(&self, project: &Path, used: &OutsideCodeUse) -> OutsideCode {
            if self.1.borrow_mut().insert(project.to_owned()) {
                self.0.refused(project, used)
            } else {
                self.0.decision(project)
            }
        }
    }
    // One question for each project in the whole command, however often it waits.
    let host: Rc<dyn OutsideCodeHost> = Rc::new(Shared(host, RefCell::default()));
    let mut command = Box::pin(command);
    std::future::poll_fn(move |context| {
        with_outside_code_host(host.clone(), || command.as_mut().poll(context))
    })
    .await
}

/// The project on disk that holds the study `file`, and what the thread's host says about it.
/// None without a host or a folder, which means that its load signals may not run outside code.
pub fn outside_code_for(file: &Path) -> Option<(PathBuf, OutsideCode)> {
    let scope = scope()?;
    let project = crate::workspace::project_root(file).canonicalize().ok()?;
    let decision = scope.host.decision(&project);
    Some((project, decision))
}

/// Tells the thread's host that a study was refused for `used` before it did any work. True when
/// the project's studies may run outside code now.
pub fn ask_outside_code(project: &Path, used: &OutsideCodeUse) -> bool {
    ask(project, used)
}

fn scope() -> Option<Rc<Scope>> {
    SCOPE.with(|scope| scope.borrow().clone())
}

/// What the thread's host says about `project`: never, for a function without a folder. None
/// without a host.
pub(super) fn scope_decision(project: Option<&Path>) -> Option<OutsideCode> {
    let scope = scope()?;
    Some(project.map_or(OutsideCode::Never, |project| scope.host.decision(project)))
}

/// Asks the thread's host about a refused call, once for each project. True when the project's
/// values may run outside code now.
pub(super) fn ask(project: &Path, used: &OutsideCodeUse) -> bool {
    let Some(scope) = scope() else {
        return false;
    };
    scope.asked.borrow_mut().insert(project.to_owned())
        && scope.host.refused(project, used) == OutsideCode::Allowed
}

/// `error` as the person reads it. Where they can allow outside code it says what the value
/// needs and how to go on.
pub(super) fn for_the_person(
    error: ValueError,
    decision: OutsideCode,
    function: &str,
) -> ValueError {
    let (OutsideCode::Ask, Some(used)) = (decision, &error.outside) else {
        return error;
    };
    let needs = match used.kind {
        OutsideCodeKind::Python => "Python",
        OutsideCodeKind::Java => "Java",
        OutsideCodeKind::Mex => "a compiled MEX file",
        OutsideCodeKind::NativeLibrary => "a native library",
        OutsideCodeKind::Program => "an external program",
    };
    let place = match (&used.file, used.line) {
        (Some(file), Some(line)) => format!("{file}:{line}: "),
        _ => String::new(),
    };
    ValueError {
        message: format!("{place}This design uses {needs} to compute '{function}'. Allow Python and external programs for this project to continue."),
        outside: error.outside,
    }
}
