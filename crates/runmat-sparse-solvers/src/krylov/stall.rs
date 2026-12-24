//! Convergence watch for long Krylov solves.
//!
//! A [`StallMonitor`] sees the relative residual of every iteration and ends a solve that has
//! stopped approaching its tolerance, with a [`StallReport`] that says why:
//!
//! - **Stagnation.** Iterations are grouped into windows of [`StallWindow::window`]. When the
//!   best relative residual of a whole window is no lower than [`StallWindow::stagnation_ratio`]
//!   times the best residual before that window, the solve has stagnated.
//! - **Tolerance out of reach.** From the second window on, the monitor projects the iterations
//!   still needed from the reduction of the last window, `q = (best_window / best_before)^(1/W)`
//!   per iteration. When the projection passes the iteration limit (or the lower
//!   [`StallWindow::projection_limit`]), the tolerance cannot be reached within it and the solve
//!   ends at once instead of running to the limit.
//! - **Divergence.** A relative residual that is not finite, or that exceeds
//!   [`StallWindow::divergence_ratio`] times the best residual reached, ends the solve.
//!
//! A solve that checks its recursive residual against the true residual `b − A x` reports a
//! disagreement with [`StallMonitor::replace`]. The recursive values seen so far may have been
//! lower than any residual the iterate really had, so the monitor takes the true residual as its
//! best and starts a new window from that iteration. Without this, a recursive value below the
//! tolerance that the true residual does not confirm becomes a best the restarted solve can
//! never beat, and the next window reads as stagnation.
//!
//! A replacement restarts the windows only when its true residual improves on the best earlier
//! replacement by the stagnation ratio. At the rounding floor the restarted recurrence can fall
//! below the tolerance again in less than a window, fail the same check and be replaced at the
//! same true residual, so no window would ever complete. After
//! [`StallMonitor::IDLE_REPLACEMENT_LIMIT`] replacements in a row without that improvement the
//! monitor reports stagnation with the best true residual. Divergence-only policies have an
//! infinite stagnation ratio, so every replacement counts as an improvement and they still run
//! to the iteration limit.
//!
//! Stagnation and the projection apply only once the best residual has fallen below the
//! residual of the first observed iteration. Conjugate gradients minimize the energy norm, so
//! the residual norm of a bending-dominated system can stay at or above its starting value for
//! several windows before it falls; such a solve has not stalled. Divergence and the solve's own
//! iteration limit apply throughout.
//!
//! The monitor also measures the convergence rate, as the average factor by which the best
//! residual falls per 100 iterations over the last completed window.
//!
//! The thresholds scale with the problem size: see [`StallWindow::for_dimension`]. Solvers keep
//! MATLAB semantics unless a caller sets [`super::KrylovOptions::stall`].

/// When a Krylov solve counts as stalled. See the module documentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StallWindow {
    /// Iterations per window, at least 1.
    pub window: usize,
    /// A window whose best relative residual is above this fraction of the best residual
    /// before it made no progress. `0.99` asks for at least a 1% reduction per window.
    pub stagnation_ratio: f64,
    /// A relative residual above this multiple of the best one reached is divergence.
    pub divergence_ratio: f64,
    /// End the solve when the projected iteration count passes the iteration limit.
    pub project_limit: bool,
    /// A lower limit for that projection than the solve's iteration limit, such as the
    /// iterations that cost as much as a direct factorization of the same system.
    pub projection_limit: Option<usize>,
}

impl StallWindow {
    /// Smallest window, in iterations.
    pub const MINIMUM_WINDOW: usize = 100;
    /// Largest window, in iterations.
    pub const MAXIMUM_WINDOW: usize = 2000;
    /// Window iterations per `n^{1/3}`.
    pub const WINDOW_PER_CUBE_ROOT: f64 = 10.0;
    /// Default [`Self::stagnation_ratio`]: less than a 1% reduction over a window.
    pub const STAGNATION_RATIO: f64 = 0.99;
    /// Default [`Self::divergence_ratio`].
    pub const DIVERGENCE_RATIO: f64 = 1.0e6;

    /// The window for a system of `n` unknowns from a 3D discretization:
    /// `W = clamp(10 · ⌈n^{1/3}⌉, 100, 2000)` iterations.
    ///
    /// For a 3D elliptic operator the condition number of a pointwise-preconditioned system grows
    /// like `h⁻² ~ n^{2/3}`, so conjugate gradients need about `√κ ~ n^{1/3}` iterations for each
    /// constant-factor reduction of the residual. A window of ten such periods with less than a
    /// 1% reduction therefore means the solve has stopped making progress, not that it is slow.
    pub fn for_dimension(n: usize) -> Self {
        let cube_root = (n.max(1) as f64).cbrt().ceil();
        let window = (Self::WINDOW_PER_CUBE_ROOT * cube_root) as usize;
        Self {
            window: window.clamp(Self::MINIMUM_WINDOW, Self::MAXIMUM_WINDOW),
            stagnation_ratio: Self::STAGNATION_RATIO,
            divergence_ratio: Self::DIVERGENCE_RATIO,
            project_limit: true,
            projection_limit: None,
        }
    }

    /// This policy with stagnation and the projection turned off, leaving divergence and the
    /// solve's iteration limit. For a caller with nothing to fall back on, ending a slow solve
    /// early only turns a possible convergence into a certain failure.
    pub fn divergence_only(self) -> Self {
        Self {
            stagnation_ratio: f64::INFINITY,
            project_limit: false,
            projection_limit: None,
            ..self
        }
    }
}

/// Why a monitored solve ended early.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StallKind {
    /// No reduction beyond [`StallWindow::stagnation_ratio`] over a whole window.
    Stagnation,
    /// The projected iterations to the tolerance pass the iteration limit.
    ToleranceOutOfReach,
    /// The residual grew past [`StallWindow::divergence_ratio`] times its best, or is not finite.
    Divergence,
}

/// What a [`StallMonitor`] saw when it ended a solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StallReport {
    pub kind: StallKind,
    /// Iteration at which the monitor ended the solve.
    pub iteration: usize,
    /// The window it judged, in iterations.
    pub window: usize,
    /// Best relative residual reached.
    pub best_relative_residual: f64,
    /// Relative residual of the last iteration.
    pub relative_residual: f64,
    /// Best residual of the last window over the best before it (`> stagnation_ratio` for
    /// stagnation); `NaN` before the first full window.
    pub window_reduction: f64,
    /// Average factor by which the best residual fell per 100 iterations over the last window.
    pub reduction_per_100: f64,
    /// Projected total iterations to the tolerance (`ToleranceOutOfReach` only, else 0).
    pub projected_iterations: usize,
    /// The iteration count the projection was held against.
    pub limit: usize,
    /// The relative residual the solve aimed for.
    pub tolerance: f64,
    /// Stagnation from true-residual replacements: the replacements in a row that did not
    /// improve on the best earlier one (see [`StallMonitor::replace`]); 0 when a window ended
    /// the solve.
    pub idle_replacements: usize,
}

/// Per-iteration convergence watch; see the module documentation.
#[derive(Debug, Clone)]
pub struct StallMonitor {
    policy: StallWindow,
    tolerance: f64,
    maximum_iterations: usize,
    /// Relative residual of the first observed iteration.
    initial: f64,
    best: f64,
    /// Best residual at the end of the previous window.
    best_before_window: f64,
    /// Iteration at which the current run of windows began: 0, or the last replacement that
    /// improved on the earlier ones.
    window_origin: usize,
    /// Best true relative residual of any replacement so far.
    best_replacement: f64,
    /// Replacements in a row that did not improve on `best_replacement` by the stagnation ratio.
    idle_replacements: usize,
    windows_completed: usize,
    window_reduction: f64,
    reduction_per_100: f64,
}

impl StallMonitor {
    /// Replacements in a row without improvement after which a solve is stagnant.
    pub const IDLE_REPLACEMENT_LIMIT: usize = 3;

    /// Watches a solve aiming at relative residual `tolerance` within `maximum_iterations`.
    pub fn new(policy: StallWindow, tolerance: f64, maximum_iterations: usize) -> Self {
        Self {
            policy: StallWindow {
                window: policy.window.max(1),
                ..policy
            },
            tolerance,
            maximum_iterations,
            initial: f64::NAN,
            best: f64::INFINITY,
            best_before_window: f64::INFINITY,
            window_origin: 0,
            best_replacement: f64::INFINITY,
            idle_replacements: 0,
            windows_completed: 0,
            window_reduction: f64::NAN,
            reduction_per_100: f64::NAN,
        }
    }

    /// The iteration count a projection must stay within.
    fn limit(&self) -> usize {
        self.policy
            .projection_limit
            .map_or(self.maximum_iterations, |limit| {
                limit.min(self.maximum_iterations)
            })
    }

    /// Average reduction of the best residual per 100 iterations over the last completed
    /// window; `NaN` before the first one.
    pub fn reduction_per_100(&self) -> f64 {
        self.reduction_per_100
    }

    /// The solve replaced its recursive residual at iteration `iteration` with the true relative
    /// residual `true_relative_residual`, because the recursive value had drifted below it.
    ///
    /// The best true residual of all replacements becomes the best and the reference of the next
    /// window. A replacement that improves on the earlier ones by the stagnation ratio starts the
    /// windows again from here; the windows already judged count toward the projection again
    /// only after two new ones. The [`Self::IDLE_REPLACEMENT_LIMIT`]th replacement in a row
    /// without that improvement returns stagnation (`Some` ends the solve).
    pub fn replace(
        &mut self,
        iteration: usize,
        true_relative_residual: f64,
    ) -> Option<StallReport> {
        if !true_relative_residual.is_finite() {
            return None;
        }
        let improved =
            true_relative_residual < self.policy.stagnation_ratio * self.best_replacement;
        self.best_replacement = self.best_replacement.min(true_relative_residual);
        self.best = self.best_replacement;
        self.best_before_window = self.best_replacement;
        if improved {
            self.idle_replacements = 0;
            self.window_origin = iteration;
            self.windows_completed = 0;
            return None;
        }
        self.idle_replacements += 1;
        (self.idle_replacements >= Self::IDLE_REPLACEMENT_LIMIT).then(|| StallReport {
            kind: StallKind::Stagnation,
            iteration,
            window: self.policy.window,
            best_relative_residual: self.best_replacement,
            relative_residual: true_relative_residual,
            window_reduction: self.window_reduction,
            reduction_per_100: self.reduction_per_100,
            projected_iterations: 0,
            limit: self.limit(),
            tolerance: self.tolerance,
            idle_replacements: self.idle_replacements,
        })
    }

    /// Records iteration `iteration` (1-based) with `relative_residual`; `Some` ends the solve.
    pub fn observe(&mut self, iteration: usize, relative_residual: f64) -> Option<StallReport> {
        let report = |monitor: &Self, kind: StallKind, projected_iterations: usize| StallReport {
            kind,
            iteration,
            window: monitor.policy.window,
            best_relative_residual: monitor.best,
            relative_residual,
            window_reduction: monitor.window_reduction,
            reduction_per_100: monitor.reduction_per_100,
            projected_iterations,
            limit: monitor.limit(),
            tolerance: monitor.tolerance,
            idle_replacements: 0,
        };
        if !relative_residual.is_finite()
            || (self.best.is_finite()
                && relative_residual > self.policy.divergence_ratio * self.best)
        {
            return Some(report(self, StallKind::Divergence, 0));
        }
        if self.initial.is_nan() {
            self.initial = relative_residual;
        }
        if iteration == 0 {
            self.best = self.best.min(relative_residual);
            self.best_before_window = self.best;
            return None;
        }
        self.best = self.best.min(relative_residual);
        let since_origin = iteration.saturating_sub(self.window_origin);
        if since_origin == 0 || !since_origin.is_multiple_of(self.policy.window) {
            return None;
        }
        let before = self.best_before_window;
        self.best_before_window = self.best;
        self.windows_completed += 1;
        if !(before.is_finite() && before > 0.0) {
            return None;
        }
        let reduction = self.best / before;
        self.window_reduction = reduction;
        self.reduction_per_100 = reduction.powf(100.0 / self.policy.window as f64);
        // Until the residual first falls below its starting value, a flat window is the
        // residual-norm plateau of conjugate gradients, not a stall.
        if self.best >= self.initial {
            return None;
        }
        if reduction > self.policy.stagnation_ratio {
            return Some(report(self, StallKind::Stagnation, 0));
        }
        if self.policy.project_limit && self.windows_completed >= 2 && self.best > self.tolerance {
            let per_iteration = reduction.ln() / self.policy.window as f64;
            let remaining = (self.tolerance / self.best).ln() / per_iteration;
            let projected = iteration as f64 + remaining.ceil();
            if projected > self.limit() as f64 {
                let projected = if projected.is_finite() && projected < usize::MAX as f64 {
                    projected as usize
                } else {
                    usize::MAX
                };
                return Some(report(self, StallKind::ToleranceOutOfReach, projected));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(window: usize) -> StallWindow {
        StallWindow {
            window,
            ..StallWindow::for_dimension(1)
        }
    }

    #[test]
    fn window_scales_with_the_cube_root_of_the_size() {
        assert_eq!(StallWindow::for_dimension(10).window, 100);
        // 60 000 unknowns: ⌈39.15⌉ = 40, so 400 iterations.
        assert_eq!(StallWindow::for_dimension(60_000).window, 400);
        assert_eq!(StallWindow::for_dimension(usize::MAX / 4).window, 2000);
    }

    #[test]
    fn a_flat_residual_stagnates_after_one_window() {
        let mut monitor = StallMonitor::new(policy(10), 1e-8, 1000);
        assert!(monitor.observe(0, 1.0).is_none());
        let mut ended = None;
        for k in 1..=100 {
            if let Some(report) = monitor.observe(k, 0.5 + 1e-6 * k as f64) {
                ended = Some(report);
                break;
            }
        }
        let report = ended.expect("stagnation");
        assert_eq!(report.kind, StallKind::Stagnation);
        assert_eq!(report.iteration, 20);
        assert!((report.best_relative_residual - (0.5 + 1e-6)).abs() < 1e-12);
    }

    #[test]
    fn steady_convergence_within_the_limit_runs_on() {
        let mut monitor = StallMonitor::new(policy(10), 1e-8, 1000);
        monitor.observe(0, 1.0);
        for k in 1..=180 {
            // 0.9 per iteration reaches 1e-8 after about 175 iterations.
            assert!(monitor.observe(k, 0.9f64.powi(k as i32)).is_none(), "{k}");
        }
        assert!((monitor.reduction_per_100() - 0.9f64.powi(100)).abs() < 1e-12);
    }

    #[test]
    fn slow_convergence_past_the_limit_is_out_of_reach() {
        let mut monitor = StallMonitor::new(policy(10), 1e-8, 1000);
        monitor.observe(0, 1.0);
        let mut ended = None;
        for k in 1..=1000 {
            // 0.995 per iteration needs about 3700 iterations.
            if let Some(report) = monitor.observe(k, 0.995f64.powi(k as i32)) {
                ended = Some(report);
                break;
            }
        }
        let report = ended.expect("out of reach");
        assert_eq!(report.kind, StallKind::ToleranceOutOfReach);
        assert_eq!(report.iteration, 20);
        assert!(report.projected_iterations > 3000, "{report:?}");
    }

    #[test]
    fn a_projection_limit_below_the_iteration_limit_ends_earlier() {
        let policy = StallWindow {
            projection_limit: Some(100),
            ..policy(10)
        };
        let mut monitor = StallMonitor::new(policy, 1e-8, 1000);
        monitor.observe(0, 1.0);
        let mut ended = None;
        for k in 1..=1000 {
            // 0.9 per iteration needs about 175 iterations: within 1000, not within 100.
            if let Some(report) = monitor.observe(k, 0.9f64.powi(k as i32)) {
                ended = Some(report);
                break;
            }
        }
        let report = ended.expect("out of reach of the projection limit");
        assert_eq!(report.kind, StallKind::ToleranceOutOfReach);
        assert_eq!((report.iteration, report.limit), (20, 100));
    }

    #[test]
    fn a_plateau_at_the_starting_residual_is_not_stagnation() {
        // Conjugate gradients on a bending-dominated system: the residual norm stays at its
        // starting value for several windows, then falls.
        let mut monitor = StallMonitor::new(policy(10), 1e-8, 1000);
        assert!(monitor.observe(0, 1.0).is_none());
        for k in 1..=45 {
            assert!(monitor.observe(k, 1.0).is_none(), "{k}");
        }
        for k in 46..=260 {
            let residual = 0.9f64.powi(k as i32 - 45);
            assert!(monitor.observe(k, residual).is_none(), "{k}");
        }
    }

    #[test]
    fn once_below_the_start_a_flat_window_stagnates() {
        let mut monitor = StallMonitor::new(policy(10), 1e-8, 1000);
        monitor.observe(0, 1.0);
        let mut ended = None;
        for k in 1..=100 {
            let residual = if k <= 25 { 1.0 } else { 0.5 };
            if let Some(report) = monitor.observe(k, residual) {
                ended = Some(report);
                break;
            }
        }
        let report = ended.expect("stagnation after the first fall");
        assert_eq!(report.kind, StallKind::Stagnation);
        assert_eq!(report.iteration, 40);
    }

    #[test]
    fn divergence_only_runs_a_flat_solve_to_the_limit_and_still_diverges() {
        let policy = policy(10).divergence_only();
        let mut monitor = StallMonitor::new(policy, 1e-8, 1000);
        monitor.observe(0, 1.0);
        for k in 1..=1000 {
            assert!(monitor.observe(k, 0.5).is_none(), "{k}");
        }
        let mut monitor = StallMonitor::new(policy, 1e-8, 1000);
        monitor.observe(0, 1.0);
        for k in 1..=1000 {
            // 0.995 per iteration: out of reach of the limit, but never stopped early.
            assert!(monitor.observe(k, 0.995f64.powi(k as i32)).is_none(), "{k}");
        }
        assert_eq!(
            monitor.observe(1001, 1e9).map(|report| report.kind),
            Some(StallKind::Divergence)
        );
    }

    #[test]
    fn growth_past_the_divergence_ratio_or_a_nan_diverges() {
        let mut monitor = StallMonitor::new(policy(10), 1e-8, 1000);
        monitor.observe(0, 1.0);
        assert!(monitor.observe(1, 1e-3).is_none());
        let report = monitor.observe(2, 2e3).expect("divergence");
        assert_eq!(report.kind, StallKind::Divergence);
        let mut monitor = StallMonitor::new(policy(10), 1e-8, 1000);
        assert_eq!(
            monitor.observe(1, f64::NAN).map(|report| report.kind),
            Some(StallKind::Divergence)
        );
    }

    /// The rod case: the recursive residual reaches 5e-9, below a 1e-8 target, but the true
    /// residual is 2.2e-8. The restarted solve falls from 2.2e-8 by 2% per window, which is
    /// progress, and is not stopped as stagnation against the unconfirmed 5e-9.
    #[test]
    fn a_replaced_residual_restarts_the_windows_from_the_true_value() {
        let run = |replace: bool| {
            let mut monitor = StallMonitor::new(policy(10), 1e-8, 10_000);
            monitor.observe(0, 1.0);
            for k in 1..=99 {
                assert!(monitor
                    .observe(k, 0.8f64.powi(k as i32).max(1.1e-8))
                    .is_none());
            }
            assert!(monitor.observe(100, 4.99e-9).is_none());
            if replace {
                assert!(monitor.replace(100, 2.2e-8).is_none());
            }
            (101..=400).find_map(|k| {
                let window = (k - 101) / 10;
                monitor.observe(k, 2.2e-8 * 0.98f64.powi(window as i32 + 1))
            })
        };
        let unconfirmed = run(false).expect("the unconfirmed best reads as stagnation");
        assert_eq!(unconfirmed.kind, StallKind::Stagnation);
        assert_eq!(unconfirmed.best_relative_residual, 4.99e-9);
        assert_eq!(run(true), None);
    }

    /// After a replacement, a restarted solve that really stops improving still stagnates,
    /// one full window after the replacement.
    #[test]
    fn a_flat_solve_after_a_replacement_still_stagnates() {
        let mut monitor = StallMonitor::new(policy(10), 1e-8, 10_000);
        monitor.observe(0, 1.0);
        for k in 1..=95 {
            assert!(monitor
                .observe(k, 0.8f64.powi(k as i32).max(1e-8))
                .is_none());
        }
        assert!(monitor.replace(95, 2.2e-8).is_none());
        let report = (96..=200)
            .find_map(|k| monitor.observe(k, 2.2e-8))
            .expect("stagnation");
        assert_eq!(report.kind, StallKind::Stagnation);
        assert_eq!(report.iteration, 105);
        assert_eq!(report.best_relative_residual, 2.2e-8);
    }

    /// The rounding floor: the true residual stays at 2.2e-8 while each restarted recurrence
    /// falls below 1e-8 within a few iterations, so replacements come less than a window apart.
    /// The third idle replacement ends the solve as stagnation with the best true residual.
    #[test]
    fn replacements_at_the_same_true_residual_end_as_stagnation() {
        let mut monitor = StallMonitor::new(policy(100), 1e-8, 100_000);
        monitor.observe(0, 1.0);
        let mut k = 0;
        let mut replacements = 0;
        let report = loop {
            // Fall from the true residual to below the target in 8 iterations, then replace.
            for step in 1..=8 {
                k += 1;
                let recursive = if replacements == 0 {
                    0.1f64.powi(step)
                } else {
                    2.2e-8 * 0.85f64.powi(step)
                };
                assert!(monitor.observe(k, recursive.max(5e-9)).is_none(), "{k}");
            }
            replacements += 1;
            if let Some(report) = monitor.replace(k, 2.2e-8 * (1.0 + 1e-6 * replacements as f64)) {
                break report;
            }
            assert!(replacements < 10, "replacements never stopped");
        };
        assert_eq!(report.kind, StallKind::Stagnation);
        assert_eq!(replacements, 1 + StallMonitor::IDLE_REPLACEMENT_LIMIT);
        assert_eq!(report.iteration, 8 * replacements);
        assert_eq!(report.best_relative_residual, 2.2e-8 * (1.0 + 1e-6));
        assert_eq!(
            report.idle_replacements,
            StallMonitor::IDLE_REPLACEMENT_LIMIT
        );
    }

    /// Replacements that each improve on the last by more than the stagnation ratio keep the
    /// solve going, however close together they come.
    #[test]
    fn improving_replacements_keep_going() {
        let mut monitor = StallMonitor::new(policy(100), 1e-8, 100_000);
        monitor.observe(0, 1.0);
        let mut true_residual = 1e-4;
        for cycle in 0..20 {
            for step in 1..=8 {
                let k = cycle * 8 + step;
                assert!(
                    monitor
                        .observe(k, (true_residual * 0.5f64.powi(step as i32)).max(5e-9))
                        .is_none(),
                    "{k}"
                );
            }
            assert!(
                monitor.replace(cycle * 8 + 8, true_residual).is_none(),
                "cycle {cycle}"
            );
            true_residual *= 0.9;
        }
    }

    /// A divergence-only policy (no direct fallback) never stops on idle replacements.
    #[test]
    fn divergence_only_ignores_idle_replacements() {
        let mut monitor = StallMonitor::new(policy(100).divergence_only(), 1e-8, 100_000);
        monitor.observe(0, 1.0);
        for cycle in 1..=50 {
            assert!(monitor.replace(cycle * 8, 2.2e-8).is_none(), "{cycle}");
        }
    }
}
