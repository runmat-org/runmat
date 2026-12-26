//! Solve-phase progress from the shared sparse solvers.
//!
//! [`report_solver_progress`] is the `progress` hook of every FEA solve control. It runs on the
//! thread that drives the solve, which carries the FEA progress context. Iterative solves report
//! the iteration count and relative residual; direct solves report when ordering starts and when
//! numeric factorization starts and finishes. Events leave at most every [`MINIMUM_EVENT_INTERVAL`], except that a
//! reported factorization start is always followed by its finish.
//!
//! A solve driver opens a [`SolveScope`] naming the method, preconditioner and equation count;
//! while it is open, every solver event carries a [`FeaSolverProgress`] with those names, the
//! residual against its target, the convergence rate, the study step (from [`StepScope`]) and
//! the time since the solve started.
//!
//! A nonlinear solve that reports its own steps opens a [`LineScope`] with its current line. Events
//! of the linear solves inside it repeat that line, so it stays readable until the next step; what
//! the linear solve does is then in [`DETAIL_METADATA`] and in the structured solver state.
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::sync::Arc;

use runmat_sparse_solvers::control::{Progress, ProgressPhase};
use runmat_time::Instant;

use super::rate::{MINIMUM_EVENT_INTERVAL, UNIT_METADATA};
use super::{
    emit_progress, FeaProgressEvent, FeaProgressPhase, FeaProgressStatus, FeaSolverProgress,
    DETAIL_METADATA,
};

const OPERATION: &str = "fea.solve";

#[derive(Clone, Copy, Default)]
struct SolverProgressState {
    emitted_at: Option<Instant>,
    factorization_started: Option<Instant>,
}

/// What the open solve is.
#[derive(Clone, Copy)]
struct SolveIdentity {
    method: &'static str,
    preconditioner: &'static str,
    equations: usize,
    started: Instant,
}

thread_local! {
    static STATE: Cell<SolverProgressState> = const { Cell::new(SolverProgressState {
        emitted_at: None,
        factorization_started: None,
    }) };
    static SOLVE: Cell<Option<SolveIdentity>> = const { Cell::new(None) };
    static STEP: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static LINE: RefCell<Option<Arc<str>>> = const { RefCell::new(None) };
}

/// Names the linear solve that runs while it is open; see the module documentation. Opens on
/// the thread that drives the solve and restores the previous scope when dropped.
pub(crate) struct SolveScope {
    previous: Option<SolveIdentity>,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl SolveScope {
    pub(crate) fn open(
        method: &'static str,
        preconditioner: &'static str,
        equations: usize,
    ) -> Self {
        let previous = SOLVE.with(|slot| {
            slot.replace(Some(SolveIdentity {
                method,
                preconditioner,
                equations,
                started: Instant::now(),
            }))
        });
        Self {
            previous,
            _thread: std::marker::PhantomData,
        }
    }
}

impl Drop for SolveScope {
    fn drop(&mut self) {
        SOLVE.with(|slot| slot.set(self.previous));
    }
}

/// Marks the solves inside it as step `step` of `steps` of the study (load step, frequency or
/// mode). Restores the previous step when dropped.
pub(crate) struct StepScope {
    previous: Option<(usize, usize)>,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl StepScope {
    pub(crate) fn open(step: usize, steps: usize) -> Self {
        Self {
            previous: STEP.with(|slot| slot.replace(Some((step, steps)))),
            _thread: std::marker::PhantomData,
        }
    }

    /// The open step, to carry onto a worker thread with [`StepScope::install`].
    pub(crate) fn current() -> Option<(usize, usize)> {
        STEP.with(Cell::get)
    }

    /// Opens a captured step (or none) on this thread.
    pub(crate) fn install(step: Option<(usize, usize)>) -> Self {
        Self {
            previous: STEP.with(|slot| slot.replace(step)),
            _thread: std::marker::PhantomData,
        }
    }
}

impl Drop for StepScope {
    fn drop(&mut self) {
        STEP.with(|slot| slot.set(self.previous));
    }
}

/// The progress line of a nonlinear solve while its linear solves run; see the module
/// documentation. Restores the previous line when dropped.
pub(crate) struct LineScope {
    previous: Option<Arc<str>>,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl LineScope {
    pub(crate) fn open(line: &str) -> Self {
        Self::install(Some(line.into()))
    }

    /// Replaces the open line, once the solve has a new one.
    pub(crate) fn set(&self, line: &str) {
        LINE.with(|slot| slot.replace(Some(line.into())));
    }

    /// The open line, to carry onto a worker thread with [`LineScope::install`].
    pub(crate) fn current() -> Option<Arc<str>> {
        LINE.with(|slot| slot.borrow().clone())
    }

    /// Opens a captured line (or none) on this thread.
    pub(crate) fn install(line: Option<Arc<str>>) -> Self {
        Self {
            previous: LINE.with(|slot| slot.replace(line)),
            _thread: std::marker::PhantomData,
        }
    }
}

impl Drop for LineScope {
    fn drop(&mut self) {
        LINE.with(|slot| slot.replace(self.previous.take()));
    }
}

/// Emits a solver event, under the open [`LineScope`] line if there is one. The event then has
/// no total: a factorization's count is not a share of the nonlinear solve the line describes.
fn emit_solver_event(mut event: FeaProgressEvent) {
    if let Some(line) = LineScope::current() {
        let detail = std::mem::replace(&mut event.message, line.to_string());
        event.metadata.insert(DETAIL_METADATA.into(), detail);
        event.total = None;
        event.fraction = None;
    }
    emit_progress(event);
}

/// The structured state of the open solve after `iteration` iterations.
fn solver_progress(
    iteration: usize,
    residual: f64,
    target: f64,
    reduction_per_100: f64,
) -> Option<FeaSolverProgress> {
    let solve = SOLVE.with(Cell::get)?;
    let step = STEP.with(Cell::get);
    let finite = |value: f64| value.is_finite().then_some(value);
    Some(FeaSolverProgress {
        method: solve.method.into(),
        preconditioner: solve.preconditioner.into(),
        equations: solve.equations as u64,
        iteration: iteration as u64,
        relative_residual: finite(residual),
        target_relative_residual: finite(target),
        reduction_per_hundred_iterations: finite(reduction_per_100),
        step: step.map(|(step, _)| step as u64),
        steps: step.map(|(_, steps)| steps as u64),
        elapsed_ms: Instant::now()
            .saturating_duration_since(solve.started)
            .as_millis()
            .try_into()
            .unwrap_or(u64::MAX),
    })
}

/// What a direct solve is doing to its matrix, with the equation count when a direct solve is
/// open. A factorization inside an iterative solve is of its preconditioner's smaller matrix.
fn system_message(action: &str) -> String {
    match SOLVE.with(Cell::get) {
        Some(solve) if solve.method == "sparse_cholesky" => {
            format!("{action} {} equations", grouped(solve.equations))
        }
        Some(_) => format!("{action} the preconditioner matrix"),
        None => format!("{action} the system matrix"),
    }
}

/// `61542` as "61,542".
fn grouped(count: usize) -> String {
    let digits = count.to_string();
    let mut text = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            text.push(',');
        }
        text.push(digit);
    }
    text
}

/// Solver iterations between progress callbacks.
pub const SOLVER_PROGRESS_STRIDE: usize = 16;

pub fn report_solver_progress(progress: Progress) {
    let now = Instant::now();
    let mut state = STATE.with(Cell::get);
    let due = state
        .emitted_at
        .is_none_or(|at| now.saturating_duration_since(at) >= MINIMUM_EVENT_INTERVAL);
    let event = match progress.phase {
        // Leaves the interval open, so the factorization that follows a quick ordering is reported.
        ProgressPhase::Ordering if due => {
            let mut event = event(
                "ordering",
                system_message("Ordering"),
                None,
                None,
                BTreeMap::new(),
            );
            event.solver = solver_progress(0, f64::NAN, f64::NAN, f64::NAN);
            emit_solver_event(event);
            None
        }
        ProgressPhase::NumericFactorization if due => {
            state.factorization_started = Some(now);
            let mut event = event(
                "factorization",
                system_message("Factorizing"),
                Some(0),
                Some(1),
                BTreeMap::new(),
            );
            event.solver = solver_progress(0, f64::NAN, f64::NAN, f64::NAN);
            Some(event)
        }
        ProgressPhase::FactorizationComplete => state.factorization_started.take().map(|at| {
            let seconds = now.saturating_duration_since(at).as_secs_f64();
            event(
                "factorization",
                format!("Factorization finished in {seconds:.1} s"),
                Some(1),
                Some(1),
                BTreeMap::from([("factorizationMs".into(), format!("{:.0}", seconds * 1e3))]),
            )
        }),
        ProgressPhase::Krylov if due => {
            let mut metadata =
                BTreeMap::from([("iteration".to_string(), progress.iteration.to_string())]);
            let mut message = if progress.residual.is_finite() {
                metadata.insert("residual".into(), format!("{:e}", progress.residual));
                format!(
                    "Iteration {}, relative residual {:.2e}",
                    progress.iteration, progress.residual
                )
            } else {
                format!("Iteration {}", progress.iteration)
            };
            if progress.residual.is_finite() && progress.target.is_finite() {
                metadata.insert("target".into(), format!("{:e}", progress.target));
                message.push_str(&format!(" (target {:.2e})", progress.target));
            }
            if progress.reduction_per_100.is_finite() {
                metadata.insert(
                    "reductionPer100".into(),
                    format!("{:e}", progress.reduction_per_100),
                );
                message.push_str(&format!(
                    ", {:.3} reduction per 100 iterations",
                    progress.reduction_per_100
                ));
            }
            let mut event = event(
                "iterations",
                message,
                Some(progress.iteration as u64),
                None,
                metadata,
            );
            event.solver = solver_progress(
                progress.iteration,
                progress.residual,
                progress.target,
                progress.reduction_per_100,
            );
            Some(event)
        }
        ProgressPhase::Eigen if due => Some(event(
            "eigenpairs",
            format!(
                "{} eigenpairs converged after {} iterations",
                progress.converged, progress.iteration
            ),
            Some(progress.converged as u64),
            None,
            BTreeMap::from([("iteration".to_string(), progress.iteration.to_string())]),
        )),
        _ => None,
    };
    if let Some(event) = event {
        state.emitted_at = Some(now);
        STATE.with(|slot| slot.set(state));
        emit_solver_event(event);
    } else {
        STATE.with(|slot| slot.set(state));
    }
}

fn event(
    unit: &str,
    message: String,
    current: Option<u64>,
    total: Option<u64>,
    mut metadata: BTreeMap<String, String>,
) -> FeaProgressEvent {
    metadata.insert(UNIT_METADATA.into(), unit.into());
    let fraction = match (current, total) {
        (Some(current), Some(total)) if total > 0 => Some((current as f64 / total as f64).min(1.0)),
        _ => None,
    };
    FeaProgressEvent {
        operation: OPERATION.into(),
        phase: FeaProgressPhase::Solve,
        status: FeaProgressStatus::Advanced,
        message,
        current,
        total,
        fraction,
        metadata,
        solver: None,
    }
}

#[cfg(test)]
#[path = "solver_tests.rs"]
mod tests;
