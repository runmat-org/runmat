//! A session that only computes: it calculates, prints, and reads its project's files.
//!
//! Two checks hold, and either one alone refuses an outside effect:
//!
//! - The session has no way out: no process, network, foreign-code, window, settings or secret
//!   service ([`RuntimeServicePorts::for_computation_only`]), an empty environment, and a
//!   read-only view of the project's files ([`ComputationFiles`]).
//! - A builtin runs only when the catalog declares its effects and all of them stay inside the
//!   session ([`admit_builtin`]). A builtin with no declaration is refused.
//!
//! The mode is fixed when the context is made ([`RuntimeStartupMode::ComputationOnly`]) and
//! passes to every forked and child session.
//!
//! A host may let one session run code from outside RunMat: Python, Java, MEX functions, native
//! libraries and other programs ([`ComputationFiles::open`]). Everything
//! else stays as above for the `.m` code itself. A session without that keeps the first call it
//! refused ([`RuntimeContext::refused_outside_code`]).

use super::{ComputationFiles, RuntimeContext, RuntimeServicePorts, RuntimeStartupMode};
use crate::RuntimeError;
use runmat_types::{CapabilityRequirement, EffectKind};
use std::{collections::HashSet, sync::OnceLock};

mod calculating;
use calculating::CALCULATING;

/// The identifier of every refusal.
pub const REFUSED: &str = "RunMat:ComputationOnly:NotAvailable";

/// The identifier of the error for calls nested too deep.
pub const TOO_DEEP: &str = "RunMat:ComputationOnly:TooManyCalls";

/// Builtins that report where the session runs. A design value is the same on every machine.
const MACHINE: &[&str] = &["getenv", "matlabroot", "pwd", "tempdir", "tempname"];

/// Builtins that read the simulation results the whole program shares. What they return depends
/// on what ran before.
const SHARED_RESULTS: &[&str] = &[
    "fea.results",
    "fea.field",
    "fea.fieldPage",
    "fea.trends",
    "fea.compare",
];

/// Builtins the catalog can't clear by their declared effects, each read and found to stay
/// inside the session. More are in [`CALCULATING`].
const REVIEWED: &[&str] = &[
    // Calls to code the session already holds: every call inside is admitted in turn.
    "arrayfun",
    "cellfun",
    "structfun",
    "bsxfun",
    "accumarray",
    "splitapply",
    "grouptransform",
    "feval",
    "eval",
    "evalc",
    "evalin",
    "assignin",
    "builtin",
    "call_method",
    "__runmat_call_bound_method__",
    "getmethod",
    "new_object",
    "new_handle_object",
    "metaclass_literal",
    "classref",
    "notify",
    "addlistener",
    "onCleanup",
    "cancel",
    "__runmat_oncleanup_delete",
    "numArgumentsFromSubscript",
    "subsref",
    "subsasgn",
    "saveobj",
    "loadobj",
    "__runmat_switch_case_matches__",
    // Variables, fields and arguments of the session.
    "clear",
    "clearvars",
    "getfield",
    "setfield",
    "inputParser",
    "addParameter",
    "parse",
    "str2num",
    "transpose",
    "ctranspose",
    "gather",
    // Solvers that call a function of the session, and their options.
    "ode15s",
    "ode23",
    "ode45",
    "odeset",
    "fminbnd",
    "fminsearch",
    "fminunc",
    "fmincon",
    "fsolve",
    "fzero",
    "lsqcurvefit",
    "lsqnonlin",
    "lsqnonneg",
    "lsqlin",
    "linprog",
    "quadprog",
    "coneprog",
    "intlinprog",
    "optimset",
    "integral",
    "quad",
    "eigs",
    "pcg",
    "gmres",
    "bootstrp",
    "pulstran",
    // Text for the session's own output. `fopen` opens no file for writing here.
    "disp",
    "display",
    "fprintf",
    "formattedDisplayText",
    "warning",
    // The session's stopwatch.
    "tic",
    "toc",
    // The session's own search path, and MAT-files read through its files.
    "addpath",
    "rmpath",
    "path",
    "load",
    // HDF5 files that hold all of their own data (`io::hdf5::native::own_data`).
    "h5read",
    "h5info",
    "h5disp",
    "hdf5read",
    "hdf5info",
];

/// The code from outside RunMat that a call runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub enum OutsideCodeKind {
    Python,
    Java,
    Mex,
    NativeLibrary,
    Program,
}

/// A call a computation-only session refused because it runs outside code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefusedOutsideCode {
    pub kind: OutsideCodeKind,
    /// The function called, as the code names it.
    pub name: String,
    /// The byte of the session's script it is at.
    pub at: Option<usize>,
}

impl RuntimeContext {
    /// The first call this session refused because it runs outside code, also when the code
    /// caught the error.
    pub fn refused_outside_code(&self) -> Option<RefusedOutsideCode> {
        self.state().refused_outside_code.borrow().clone()
    }

    /// Whether this is a computation-only session whose host doesn't allow outside code.
    pub fn refuses_outside_code(&self) -> bool {
        self.is_computation_only() && !self.service_ports().allows_outside_code()
    }

    /// Admits a call that runs outside code where the host allows it. Else refuses and keeps it.
    fn admit_outside_code(&self, kind: OutsideCodeKind, name: &str) -> Result<(), RuntimeError> {
        if self.service_ports().allows_outside_code() {
            return Ok(());
        }
        self.state()
            .refused_outside_code
            .borrow_mut()
            .get_or_insert_with(|| RefusedOutsideCode {
                kind,
                name: name.to_owned(),
                at: self.state().place.at(),
            });
        Err(crate::runtime_error::semantic_error(
            REFUSED,
            outside_code_refusal(kind, name),
        ))
    }

    pub fn is_computation_only(&self) -> bool {
        self.startup_mode() == RuntimeStartupMode::ComputationOnly
    }

    /// Where a frame of `source` reports its place, in a computation-only session's own script.
    pub fn script_place(&self, source: impl FnOnce() -> Option<String>) -> Option<Place> {
        (self.is_computation_only() && source().as_deref() == Some(SCRIPT_NAME))
            .then(|| self.state().place.clone())
    }

    /// The place this session reports.
    pub fn computation_place(&self) -> Place {
        self.state().place.clone()
    }

    /// The check of [`admit_builtin`] for a builtin the interpreter runs itself, with an
    /// instruction of its own.
    pub fn admit_interpreted_builtin(&self, name: &'static str) -> Result<(), RuntimeError> {
        admit_builtin(Some(self), || name)
    }

    /// The context of a computation-only session that reads `files`. It keeps them: ports
    /// installed later can't replace them.
    pub fn for_computation(
        execution: std::rc::Rc<dyn crate::execution::RuntimeExecutionServices>,
        cancellation: runmat_execution::CancellationToken,
        files: ComputationFiles,
    ) -> Self {
        Self::with_environment_and_services(
            execution,
            cancellation,
            super::environment::EnvironmentState::empty(),
            RuntimeServicePorts::default().with_computation_files(files),
            RuntimeStartupMode::ComputationOnly,
        )
    }
}

/// Whether `effect` stays inside a computation-only session.
fn stays_inside(effect: EffectKind) -> bool {
    match effect {
        EffectKind::WorkspaceRead
        | EffectKind::WorkspaceWrite
        | EffectKind::EnvironmentRead
        | EffectKind::FilesystemRead
        | EffectKind::Randomness
        | EffectKind::Clock
        | EffectKind::MaySuspend
        | EffectKind::MayThrow => true,
        EffectKind::EnvironmentWrite
        | EffectKind::SecretRead
        | EffectKind::FilesystemWrite
        | EffectKind::Network
        | EffectKind::UserInterface
        | EffectKind::HostCallback
        | EffectKind::Unknown => false,
    }
}

/// Whether a computation-only session has what `need` names. Native code opens files by itself,
/// past the session's read-only view.
fn provided(need: CapabilityRequirement) -> bool {
    match need {
        CapabilityRequirement::HostRuntime
        | CapabilityRequirement::Filesystem
        | CapabilityRequirement::Accelerator
        | CapabilityRequirement::ParallelRuntime => true,
        CapabilityRequirement::Network
        | CapabilityRequirement::UserInterface
        | CapabilityRequirement::NativeCode
        | CapabilityRequirement::ForeignRuntime
        | CapabilityRequirement::DistributedRuntime => false,
    }
}

/// Whether a computation-only session runs the builtin `name`.
pub fn admits_builtin(name: &str) -> bool {
    static REVIEWED_NAMES: OnceLock<HashSet<&str>> = OnceLock::new();
    if MACHINE.contains(&name) || SHARED_RESULTS.contains(&name) {
        return false;
    }
    REVIEWED_NAMES
        .get_or_init(|| {
            REVIEWED
                .iter()
                .chain(CALCULATING.iter().copied().flatten())
                .copied()
                .collect()
        })
        .contains(name)
        || runmat_builtins::builtin_catalog_entry_by_name(name).is_some_and(|entry| {
            let contract = &entry.contract;
            contract.effects.iter().all(|effect| stays_inside(*effect))
                && contract.capabilities.iter().all(|need| provided(*need))
        })
}

/// Whether the running code belongs to a computation-only session.
pub fn active() -> bool {
    super::scope::with_active_runtime_context(|active| {
        active.is_some_and(RuntimeContext::is_computation_only)
    })
}

/// Refuses a builtin call in a computation-only session, whether the session is the call's own
/// context or the one the call is made under.
pub(crate) fn admit_builtin(
    context: Option<&RuntimeContext>,
    name: impl FnOnce() -> &'static str,
) -> Result<(), RuntimeError> {
    let check = |session: &RuntimeContext| {
        let name = name();
        if admits_builtin(name) {
            return Ok(());
        }
        match outside_code_kind(name) {
            Some(kind) => session.admit_outside_code(kind, name),
            None => Err(refused(name)),
        }
    };
    match context.filter(|context| context.is_computation_only()) {
        Some(session) => check(session),
        None => super::scope::with_active_runtime_context(|active| {
            active
                .filter(|active| active.is_computation_only())
                .map_or(Ok(()), check)
        }),
    }
}

/// Refuses to change a file, where the file would be opened for it.
pub(crate) fn refuse_writing(name: &str) -> Result<(), RuntimeError> {
    if !active() {
        return Ok(());
    }
    Err(crate::runtime_error::semantic_error(
        REFUSED,
        writing_refusal(name),
    ))
}

/// Refuses to draw, where the drawing would start. A builtin that returns numbers may draw when
/// no output is asked for, so it is admitted by name and stopped here.
pub(crate) fn refuse_drawing(name: &str) -> Result<(), RuntimeError> {
    if !active() {
        return Ok(());
    }
    let text = if CALCULATING
        .iter()
        .copied()
        .flatten()
        .any(|known| *known == name)
    {
        format!("'{name}' draws a picture when no output is asked for, which design values can't do. Ask for its result, as in `result = {name}(...)`.")
    } else {
        format!("'{name}' draws a picture, which design values can't do. Return the number from the function, and draw from a script you run.")
    };
    Err(crate::runtime_error::semantic_error(REFUSED, text))
}

/// Refuses a service the session has none of, in the words a person can use.
pub(super) fn refuse_service(needed: super::RuntimeCapability) -> Result<(), RuntimeError> {
    if !active() {
        return Ok(());
    }
    let text = match needed {
        super::RuntimeCapability::Http | super::RuntimeCapability::Tcp => {
            "This uses the network, which design values can't do. Save the data as a file in this project and read that file, or enter the number here.".to_owned()
        }
        other => format!(
            "This needs RunMat's '{}' service, which design values can't use. Write the calculation in a .m function, or enter the number here.",
            other.as_str()
        ),
    };
    Err(crate::runtime_error::semantic_error(REFUSED, text))
}

/// Refuses to wait for a person, where the question would be asked.
pub(crate) fn refuse_waiting() -> Result<(), RuntimeError> {
    if !active() {
        return Ok(());
    }
    Err(crate::runtime_error::semantic_error(
        REFUSED,
        "This waits for a person to press a key or type, which design values can't do. Give `pause` a number of seconds, or pass the number to the function as an argument.",
    ))
}

/// What some builtins keep per thread and not per session: the precision `digits` sets and the
/// functions `memoize` knows. A computation starts without them. The thread has them only during
/// a step of the computation ([`Self::enter`]), and its own ones between the steps.
#[must_use]
#[derive(Default)]
pub struct OwnThreadValues {
    /// None is the default precision.
    digits: Option<usize>,
    memoized: crate::builtins::introspection::memoize::KnownFunctions,
}

/// One step of a computation, which ends when this is dropped.
#[must_use]
pub struct OwnThreadValuesStep<'a>(&'a mut OwnThreadValues);

impl OwnThreadValues {
    pub fn enter(&mut self) -> OwnThreadValuesStep<'_> {
        self.swap();
        OwnThreadValuesStep(self)
    }

    fn swap(&mut self) {
        self.digits = Some(crate::builtins::math::symbolic::digits::replace_digits(
            self.digits,
        ));
        self.memoized = crate::builtins::introspection::memoize::replace_known(std::mem::take(
            &mut self.memoized,
        ));
    }
}

impl Drop for OwnThreadValuesStep<'_> {
    fn drop(&mut self) {
        self.0.swap();
    }
}

/// What to use in place of a refused builtin, for the ones people reach for.
const INSTEAD: &[(&str, &str)] = &[
    ("histogram", "Use `histcounts` for the numbers."),
    ("colormap", "Call the map itself, as in `jet(64)`."),
    (
        "run",
        "Call the script by its name, or write it as a function.",
    ),
    ("fplot", "Evaluate the function at the points you need."),
    ("parfeval", "Call the function directly, or use `parfor`."),
    ("parpool", "`parfor` works here without it."),
];

/// Builtins that start another program on this computer.
const PROGRAMS: &[&str] = &["system", "unix", "dos", "perl"];

/// Builtins about outside code that do something else as well: they write the compiled files, or
/// open a window. Allowing outside code doesn't admit them.
const NOT_CALLS: &[&str] = &[
    "mex",
    "mexcuda",
    "clibgen.buildInterface",
    "libfunctionsview",
];

/// The outside code the builtin `name` runs, or None when it runs none.
pub fn outside_code_kind(name: &str) -> Option<OutsideCodeKind> {
    if PROGRAMS.contains(&name) {
        return Some(OutsideCodeKind::Program);
    }
    if NOT_CALLS.contains(&name) {
        return None;
    }
    match runmat_builtins::builtin_catalog_entry_by_name(name)?.category {
        "interop/python" => Some(OutsideCodeKind::Python),
        "interop/java" => Some(OutsideCodeKind::Java),
        "interop/mex" => Some(OutsideCodeKind::Mex),
        "interop/native" => Some(OutsideCodeKind::NativeLibrary),
        _ => None,
    }
}

/// What the person reads: what isn't allowed, and what to do instead.
fn refusal(name: &str) -> String {
    let entry = runmat_builtins::builtin_catalog_entry_by_name(name);
    let has = |effect| entry.is_some_and(|entry| entry.contract.effects.contains(&effect));
    let needs = |need| entry.is_some_and(|entry| entry.contract.capabilities.contains(&need));
    if let Some((_, instead)) = INSTEAD.iter().find(|(known, _)| *known == name) {
        format!("'{name}' isn't known to only calculate, so design values can't use it. {instead}")
    } else if SHARED_RESULTS.contains(&name) {
        format!("'{name}' reads saved simulation results, which design values can't do. Save the number in a file in this project and read that file, or enter the number here.")
    } else if let Some(kind) = outside_code_kind(name) {
        outside_code_refusal(kind, name)
    } else if needs(CapabilityRequirement::ForeignRuntime)
        || needs(CapabilityRequirement::NativeCode)
    {
        format!("'{name}' uses compiled code, which design values can't do. Write the calculation in a .m function, or enter the number here.")
    } else if has(EffectKind::SecretRead) {
        format!("'{name}' uses stored secrets, which design values can't do. Remove this call, or enter the number here.")
    } else if has(EffectKind::Network) {
        format!("'{name}' uses the network, which design values can't do. Save the data as a file in this project and read that file, or enter the number here.")
    } else if has(EffectKind::FilesystemWrite) {
        writing_refusal(name)
    } else if has(EffectKind::UserInterface) {
        format!("'{name}' uses a window or asks a person, which design values can't do. Pass the number to the function as an argument, or enter it here.")
    } else if MACHINE.contains(&name) {
        format!("'{name}' depends on the computer it runs on, which design values can't do. Use a path inside this project, or enter the number here.")
    } else {
        format!("'{name}' isn't known to only calculate, so design values can't use it. Write the calculation with other functions, or enter the number here.")
    }
}

fn writing_refusal(name: &str) -> String {
    format!("'{name}' can change files, which design values can't do. Return the number from the function, and write files from a script you run.")
}

fn outside_code_refusal(kind: OutsideCodeKind, name: &str) -> String {
    let runs = match kind {
        OutsideCodeKind::Python => "runs Python",
        OutsideCodeKind::Java => "runs Java",
        OutsideCodeKind::Mex => "runs a compiled MEX file",
        OutsideCodeKind::NativeLibrary => "runs a native library",
        OutsideCodeKind::Program => "runs another program",
    };
    format!("'{name}' {runs}, which design values can't do here. Write the calculation in a .m function, or enter the number.")
}

fn refused(name: &str) -> RuntimeError {
    crate::runtime_error::semantic_error(REFUSED, refusal(name))
}

/// The name of a computation-only session's own script, which holds the functions it was given.
/// `<…>` keeps it anonymous, with no path identity of its own.
pub const SCRIPT_NAME: &str = "<design value call>";

/// The byte of its script a computation-only session is at. Another thread can read it, so a
/// host can name the line of a calculation that doesn't stop.
#[derive(Clone, Debug, Default)]
pub struct Place(std::sync::Arc<std::sync::atomic::AtomicUsize>);

impl Place {
    /// Zero stands for no place: the script starts with the call, never with a stuck line.
    pub fn at(&self) -> Option<usize> {
        match self.0.load(std::sync::atomic::Ordering::Relaxed) {
            0 => None,
            at => Some(at),
        }
    }

    pub fn set(&self, at: usize) {
        self.0.store(at, std::sync::atomic::Ordering::Relaxed);
    }
}

/// One call a computation-only session is inside. The session leaves it when this is dropped.
#[must_use]
pub struct CallDepth(std::rc::Rc<std::cell::Cell<usize>>);

impl Drop for CallDepth {
    fn drop(&mut self) {
        self.0.set(self.0.get().saturating_sub(1));
    }
}

impl RuntimeContext {
    /// Enters a call of a function, a script or evaluated text. A computation-only session is
    /// inside at most [`Self::callstack_limit`] of them, so one that calls itself forever ends
    /// with an error and not with the host's memory. Other sessions have no such limit.
    pub fn enter_call(&self) -> Result<Option<CallDepth>, RuntimeError> {
        if !self.is_computation_only() {
            return Ok(None);
        }
        let limit = match self.callstack_limit() {
            0 => super::DEFAULT_CALLSTACK_LIMIT,
            limit => limit,
        };
        let depth = &self.state().call_depth;
        if depth.get() >= limit {
            return Err(crate::runtime_error::semantic_error(
                TOO_DEEP,
                format!(
                    "Functions call each other too deep, {} calls inside each other. Check that a function that calls itself has a case where it stops.",
                    depth.get()
                ),
            ));
        }
        depth.set(depth.get() + 1);
        Ok(Some(CallDepth(depth.clone())))
    }

    /// A child session continues its parent's count.
    pub fn continue_call_depth(&self, parent: &Self) {
        self.state().call_depth.set(parent.state().call_depth.get());
    }
}

/// The check for a call of outside code that no builtin makes: `py.math.pow`, a MEX function.
pub(crate) fn admit_foreign(
    context: &RuntimeContext,
    kind: OutsideCodeKind,
    name: &str,
) -> Result<(), RuntimeError> {
    if !context.is_computation_only() {
        return Ok(());
    }
    context.admit_outside_code(kind, name)
}

#[cfg(test)]
mod tests;
