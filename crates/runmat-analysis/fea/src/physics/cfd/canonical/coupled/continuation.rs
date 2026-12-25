//! Globalization and inexactness of the coupled Picard iteration: pseudo-transient
//! continuation of the momentum rows, the Eisenstat–Walker forcing term of each linear step,
//! and the stagnation guard that ends a solve which no longer makes progress.
use super::super::CanonicalFluidProblem;

/// Initial pseudo-time CFL number of a steady solve, from the Stokes start.
const CFL_START: f64 = 10.0;
/// CFL number past which the pseudo-time shift is dropped and the steps are plain Picard
/// steps.
const CFL_MAX: f64 = 1e6;

/// Pseudo-time shift of each cell's momentum rows: `s_c = ρ Q_c / CFL`, with `Q_c` the
/// volume flux leaving the cell, i.e. `ρ V_c / Δτ_c` at the local convective time step
/// `Δτ_c = CFL · V_c / Q_c`. A fluid at rest (the Stokes start) or a diffusion-dominated cell
/// takes no shift. The shift changes only the linear step `(J + diag(s)) δ = −R`, never the
/// residual `R`, so the converged fields are those of the steady equations.
pub(super) fn shift(p: &CanonicalFluidProblem<'_>, q: &[f64], cfl: Option<f64>) -> Vec<f64> {
    let n = p.topology.cells.len();
    let Some(cfl) = cfl else {
        return vec![0.0; n];
    };
    let mut outflow = vec![0.0; n];
    for (f, flux) in p.topology.faces.iter().zip(q) {
        if *flux > 0.0 {
            outflow[f.owner] += flux;
        } else if let Some(other) = f.neighbor {
            outflow[other] -= flux;
        }
    }
    outflow.iter().map(|o| p.density * o / cfl).collect()
}

/// Switched evolution relaxation: the CFL number grows with the residual reduction
/// (`CFL_k = CFL_{k−1} · ‖R_{k−1}‖ / ‖R_k‖`, at most tenfold per step) and shrinks when the
/// residual grows or a linear step stagnates. Past `cfl_max` the shift is dropped and the
/// steps are plain Picard steps.
pub(super) struct PseudoTime {
    cfl: Option<f64>,
    previous: Option<f64>,
}

impl PseudoTime {
    pub(super) fn new(steady: bool) -> Self {
        Self {
            cfl: steady.then_some(CFL_START),
            previous: None,
        }
    }

    /// CFL number of the step whose base residual norm is `norm` (`None`: no shift).
    pub(super) fn advance(&mut self, norm: f64) -> Option<f64> {
        if let (Some(cfl), Some(previous)) = (self.cfl, self.previous) {
            let ratio = (previous / norm).clamp(0.1, 10.0);
            let next = cfl * ratio;
            self.cfl = (next < CFL_MAX).then_some(next);
        }
        self.previous = Some(norm);
        self.cfl
    }

    /// A linear step that stagnated: retreat to a quarter of the CFL number.
    pub(super) fn retreat(&mut self) {
        self.cfl = Some(self.cfl.map_or(CFL_START, |c| c / 4.0));
    }
}

/// Forcing term of the inexact Picard iteration, after Eisenstat and Walker: the relative
/// tolerance of each linear step follows the nonlinear residual's last reduction,
/// `η_k = clamp(½ ‖R_k‖ / ‖R_{k−1}‖, η_min, η_max)`. A Picard step contracts the error only
/// linearly, so a linear solve far below that contraction buys nothing; a step that barely
/// reduced the residual gets a loose solve, a strongly contracting one a tighter solve.
/// The first step has no reduction to follow and is solved to `η_min`: from the fluid at rest
/// it is the Stokes problem, and a loose Stokes step leaves the next steps a worse start (on
/// the square duct, a first step at 0.1 cost two stalled linear steps after it).
pub(super) struct Forcing {
    previous_norm: Option<f64>,
}

const ETA_MAX: f64 = 0.1;
const ETA_MIN: f64 = 1e-3;

impl Forcing {
    pub(super) fn new() -> Self {
        Self {
            previous_norm: None,
        }
    }

    pub(super) fn eta(&mut self, norm: f64) -> f64 {
        let eta = match self.previous_norm {
            None => ETA_MIN,
            Some(previous) => (0.5 * norm / previous).clamp(ETA_MIN, ETA_MAX),
        };
        self.previous_norm = Some(norm);
        eta
    }
}

/// Steps in which no acceptance measure reached a new best (10 % below its previous best)
/// after which the solve stops as stagnated.
pub(super) const STAGNATION_WINDOW: usize = 12;
/// Consecutive steps whose linear solve barely reduced its residual (relative residual above
/// [`LINEAR_STALL`]) after which the solve stops as stagnated.
pub(super) const LINEAR_STALL_STEPS: usize = 4;
pub(super) const LINEAR_STALL: f64 = 0.5;

/// One acceptance measure over its tolerance, and its name.
pub(super) type Measure = (f64, &'static str);

/// Tracks each acceptance measure's best value and the linear steps.
pub(super) struct Stagnation {
    best: Vec<f64>,
    improved_step: usize,
    linear_stalls: usize,
}

pub(super) enum Verdict {
    Continue,
    /// The linear step stalled; the caller retreats the continuation.
    LinearStall,
    Stagnated(String),
}

impl Stagnation {
    pub(super) fn new() -> Self {
        Self {
            best: Vec::new(),
            improved_step: 0,
            linear_stalls: 0,
        }
    }

    /// `measures` are the acceptance measures over their tolerances after step `step`;
    /// `linear` the step's linear relative residual against its target `eta`.
    pub(super) fn record(
        &mut self,
        step: usize,
        measures: &[Measure],
        linear: f64,
        eta: f64,
    ) -> Verdict {
        self.best.resize(measures.len(), f64::INFINITY);
        for (best, (ratio, _)) in self.best.iter_mut().zip(measures) {
            if *ratio < 0.9 * *best {
                *best = *ratio;
                self.improved_step = step;
            }
        }
        let (ratio, name) = measures
            .iter()
            .copied()
            .fold((0.0, "momentum"), |worst, next| {
                if next.0 > worst.0 {
                    next
                } else {
                    worst
                }
            });
        if linear > LINEAR_STALL.max(eta) {
            self.linear_stalls += 1;
        } else {
            self.linear_stalls = 0;
        }
        if self.linear_stalls >= LINEAR_STALL_STEPS {
            return Verdict::Stagnated(format!(
                "the coupled linear step stalled for {} consecutive steps (relative residual \
                 {linear:.3e} against a target of {eta:.1e}); {name} is {ratio:.3e} times its \
                 tolerance",
                self.linear_stalls
            ));
        }
        if step >= self.improved_step + STAGNATION_WINDOW {
            return Verdict::Stagnated(format!(
                "no acceptance measure improved by 10% in {STAGNATION_WINDOW} steps; {name} is \
                 {ratio:.3e} times its tolerance"
            ));
        }
        if self.linear_stalls > 0 {
            Verdict::LinearStall
        } else {
            Verdict::Continue
        }
    }
}
