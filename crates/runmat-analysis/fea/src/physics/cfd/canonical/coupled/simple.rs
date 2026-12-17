//! The SIMPLE block preconditioner of the coupled step: a momentum predictor on the momentum
//! block, a pressure step on an approximation of the Schur complement, and the velocity
//! correction.
use super::super::{geometry_ops::*, linear, CanonicalFluidError as Error, CanonicalFluidProblem};
use super::{continuity_rows, face_flux_with, Frozen};
use crate::algebra::RealSparseMatrix;
use runmat_sparse_solvers::{
    csr::CsrRef, krylov::GmresWorkspace, krylov::PreconditionerSide, Preconditioner, SolverError,
    SolverResult,
};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Weight of the viscous term `diag(V_c / μ_eff,c)` in the sweep's Schur approximation.
///
/// For Stokes-like blocks, `S = D F⁻¹ G` is spectrally equivalent to `M_p / μ` with constants in
/// `[β², 1]`, where `β` is the discrete inf–sup constant (Cahouet–Chabard): the cellwise term
/// `V / μ_eff` is the upper end, exact only for cell-scale modes. Measured on the coarse channel
/// (12 302 cells), the Rayleigh quotients of the exact `S` against the unweighted sweep are 0.32
/// (lowest mode) and 0.84 (cell-scale mode). Weighting by `w` maps them to `{0.32, 0.84} / w`;
/// `w = √(0.32 · 0.84) ≈ 0.52` centers that interval on 1 in log scale, minimizing its condition
/// spread. We use 0.5: steady channel 699 → 239 FGMRES iterations, startup interval 454 → 288
/// (restart 128), with −dp/dx unchanged; the slab benchmarks are neutral (50 vs 51, 62 vs 56).
/// The weight changes only the preconditioner, never the discrete flux or the converged solution.
const VISCOUS_SCHUR_WEIGHT: f64 = 0.5;

/// The pressure operator of the SIMPLE sweep: an approximation of the Schur complement
/// `S = D F⁻¹ G + C` of the coupled step. It is the Rhie–Chow Laplacian `L(rf)` (SIMPLE's
/// `D diag(F)⁻¹ G` plus the Rhie–Chow dissipation `C`) plus the viscous term
/// `diag(V_c / μ_eff,c)`, `μ_eff,c = a_P,c / Σ_f α_f`, i.e. `rau_c Σ_f α_f`. On smooth pressure
/// modes `S` behaves like `M_p / μ`, which `L(rf)` alone misses (its eigenvalues there scale with
/// `h²`), so SIMPLE's outer iterations grow with the mesh; with the viscous term they stay nearly
/// constant (graded slab: 44, 51, 56 outer iterations at 384, 3 072, 10 368 cells, against 99, 165,
/// 275 without).
///
/// Also returns the outlet couplings `(owner, rf α)`: the viscous term breaks SIMPLE's cellwise
/// continuity exactness, and the sweep restores the global mass balance through them.
///
/// Where convection dominates the momentum block (`convective`) and the domain has an outlet,
/// the viscous term is left out: `S` then behaves like SIMPLE's `D diag(F)⁻¹ G`, and the term
/// overweights the pressure diagonal. On the uniform-inlet square duct at 0.2122 m/s (11 520
/// cells, skew 0.48) the coupled FGMRES needs 120 to 127 iterations per Picard step without it
/// and 300 to 670 with weights 0.5 and 1, for the same 10 Picard steps (47 s against 125 s).
/// A closed domain keeps the term, which is what makes its operator definite.
///
/// The pseudo-time shift `s` adds to the momentum diagonal, so the step's `D (F + diag(s))⁻¹ G`
/// is `D F⁻¹ G` scaled by `θ_c = a_P,c / (a_P,c + s_c)` cell by cell. `retention` holds `θ`
/// (`None` is no shift); each face takes the mean of its cells' `θ` and each cell's viscous
/// term its own. At CFL 1e-3 a cell's `θ` is about 1e-3: without it, the operator is about a
/// thousand times the Schur complement on smooth pressure modes, the sweep's pressure
/// correction is that much too small, and the continuity residual of a step stalls.
pub(super) fn pressure_schur(
    p: &CanonicalFluidProblem<'_>,
    rf: &[f64],
    rau: &[f64],
    convective: bool,
    retention: Option<&[f64]>,
) -> Result<(RealSparseMatrix, Vec<(usize, f64)>), Error> {
    let theta = |c: usize| retention.map_or(1.0, |r| r[c]);
    let mut a = linear::assembler(p, "coupled-pressure-preconditioner")?;
    // Σ_f α_f per cell (the geometric Laplacian diagonal).
    let mut geometric = vec![0.0; p.topology.cells.len()];
    let mut outlets = Vec::new();
    for (i, f) in p.topology.faces.iter().enumerate() {
        let (alpha, _, _) = face_geometry(p, f)?;
        let retained = f
            .neighbor
            .map_or(theta(f.owner), |n| 0.5 * (theta(f.owner) + theta(n)));
        let d = rf[i] * alpha * retained;
        geometric[f.owner] += alpha;
        if let Some(n) = f.neighbor {
            geometric[n] += alpha;
            a.add(f.owner, f.owner, d);
            a.add(f.owner, n, -d);
            a.add(n, n, d);
            a.add(n, f.owner, -d);
        } else if matches!(
            p.boundaries[i],
            super::super::boundary::FaceBoundary::PressureOutlet { .. }
        ) {
            a.add(f.owner, f.owner, d);
            outlets.push((f.owner, d));
        }
    }
    // The viscous Schur term (also makes closed domains definite), weighted by
    // VISCOUS_SCHUR_WEIGHT unless convection dominates an open domain.
    if !convective || outlets.is_empty() {
        for (c, g) in geometric.iter().enumerate() {
            a.add(c, c, VISCOUS_SCHUR_WEIGHT * rau[c] * g * theta(c));
        }
    }
    let matrix = a.finish().map_err(|e| Error::Operator(e.to_string()))?;
    Ok((matrix, outlets))
}

/// The shared crate's operator trait object over a borrowed CSR view.
pub(super) trait LinearOperatorView: runmat_sparse_solvers::LinearOperator<f64> {}
impl<T: runmat_sparse_solvers::LinearOperator<f64>> LinearOperatorView for T {}

/// The momentum predictor's preconditioner. A diffusion-dominated block takes, per velocity
/// component, the implicit operator's smoothed-aggregation AMG with its Chebyshev smoother.
/// A convection-dominated block has a strongly complex spectrum, where the Chebyshev
/// polynomial for a real interval amplifies error; it takes the shared crate's aggregation
/// multigrid of the whole momentum block with ILUT smoothing instead (see
/// [`linear::convective_momentum_preconditioner`] and [`convection_dominated`]).
pub(super) enum MomentumPreconditioner<'a> {
    Components(Box<ComponentPreconditioner<runmat_sparse_solvers::precond::Amg>>),
    Block(Box<runmat_sparse_solvers::precond::AggregationMultigrid<'a>>),
}

impl Preconditioner<f64> for MomentumPreconditioner<'_> {
    fn apply(&self, r: &[f64], z: &mut [f64]) -> SolverResult<()> {
        match self {
            Self::Components(components) => components.apply(r, z),
            Self::Block(block) => block.apply(r, z),
        }
    }
    fn label(&self) -> &'static str {
        match self {
            Self::Components(_) => "component-amg",
            Self::Block(_) => "aggregation-multigrid",
        }
    }
    fn is_symmetric_positive_definite(&self) -> bool {
        false
    }
}

/// Fraction of a momentum block's diagonal weight that is skew: Σ_{i≠j} |a_ij − a_ji| over
/// Σ_i 2 a_ii. Upwind convection of face Péclet number Pe = |ṁ|/D gives Pe / (2 + Pe) on a
/// uniform mesh; time and porous terms only add to the diagonal and lower it.
pub(super) fn skew_fraction(a: &CsrRef<'_, f64>) -> f64 {
    let (row_ptr, col_idx, values) = (a.row_ptr(), a.col_idx(), a.values());
    let mut skew = 0.0;
    let mut diagonal = 0.0;
    for r in 0..a.nrows() {
        for at in row_ptr[r]..row_ptr[r + 1] {
            let c = col_idx[at];
            if c == r {
                diagonal += 2.0 * values[at].abs();
                continue;
            }
            let transpose = col_idx[row_ptr[c]..row_ptr[c + 1]]
                .binary_search(&r)
                .map_or(0.0, |k| values[row_ptr[c] + k]);
            skew += (values[at] - transpose).abs();
        }
    }
    if diagonal > 0.0 {
        skew / diagonal
    } else {
        0.0
    }
}

/// Skew fraction above which a momentum block counts as convection-dominated and takes the
/// partitioned ILUT instead of AMG. The limit was set comparing AMG with the ILU(0) the
/// partitioned ILUT replaced, on the uniform-inlet square duct (11 520 cells, ISO VG 46) from
/// the second Picard step on: at 0.02 m/s (skew 0.08) and 0.06 m/s (skew 0.21) the AMG
/// step converges, and ILU(0) needs the same FGMRES iterations at 0.06 m/s; at 0.1 m/s and
/// above every inner AMG solve exhausts its iterations and the coupled FGMRES stagnates (at
/// 0.2122 m/s, relative residual 0.98 after 1 000 iterations), while ILU(0) converges in 10
/// Picard steps. The limit sits below the first failing case with margin.
const CONVECTION_SKEW_LIMIT: f64 = 0.15;

pub(super) fn convection_dominated(skew: f64) -> bool {
    skew > CONVECTION_SKEW_LIMIT
}

/// Block-diagonal preconditioner: each velocity component by its own factors.
pub(super) struct ComponentPreconditioner<F> {
    pub n: usize,
    pub factors: [F; 3],
}

impl<F: Preconditioner<f64>> Preconditioner<f64> for ComponentPreconditioner<F> {
    fn apply(&self, r: &[f64], z: &mut [f64]) -> SolverResult<()> {
        for k in 0..3 {
            let range = k * self.n..(k + 1) * self.n;
            self.factors[k].apply(&r[range.clone()], &mut z[range])?;
        }
        Ok(())
    }
    fn label(&self) -> &'static str {
        "component-momentum"
    }
    fn is_symmetric_positive_definite(&self) -> bool {
        false
    }
}

/// How one block of the sweep is solved: `iterations` of right-preconditioned GMRES toward
/// `reduction`, or, with zero iterations, one application of the block's preconditioner.
#[derive(Clone, Copy, Debug)]
pub(super) struct InnerSolve {
    pub iterations: usize,
    pub reduction: f64,
}

fn inner_solve(
    workspace: &std::sync::Mutex<GmresWorkspace<f64>>,
    operator: &dyn LinearOperatorView,
    preconditioner: &dyn Preconditioner<f64>,
    rhs: &[f64],
    counter: &AtomicU64,
    solve: InnerSolve,
) -> SolverResult<Vec<f64>> {
    let mut x = vec![0.0; rhs.len()];
    if rhs.iter().all(|v| *v == 0.0) {
        return Ok(x);
    }
    if solve.iterations == 0 {
        // One preconditioner application stands for the inner solve.
        preconditioner.apply(rhs, &mut x)?;
        counter.fetch_add(1, Relaxed);
        return Ok(x);
    }
    let mut fresh = GmresWorkspace::default();
    let mut held = workspace.try_lock();
    let workspace = match held.as_deref_mut() {
        Ok(workspace) => workspace,
        Err(_) => &mut fresh,
    };
    let report = linear::restarted_gmres(
        workspace,
        operator,
        Some(preconditioner),
        rhs,
        &mut x,
        solve.reduction,
        solve.iterations,
        solve.iterations,
        PreconditionerSide::Right,
    )?;
    counter.fetch_add(report.iterations as u64, Relaxed);
    Ok(x)
}

pub(super) struct SimplePreconditioner<'a, 'p> {
    pub p: &'a CanonicalFluidProblem<'p>,
    pub frozen: &'a Frozen<'a>,
    /// The momentum block `J + diag(s)` and its preconditioner.
    pub momentum: &'a dyn LinearOperatorView,
    pub momentum_preconditioner: &'a dyn Preconditioner<f64>,
    pub momentum_solve: InnerSolve,
    pub pressure: &'a dyn LinearOperatorView,
    pub pressure_preconditioner: &'a dyn Preconditioner<f64>,
    pub pressure_solve: InnerSolve,
    /// Pseudo-time shift of each cell's momentum rows (zero once continuation ends).
    pub shift: &'a [f64],
    pub base_u: &'a [V],
    pub base_p: &'a [f64],
    pub base_residual: &'a [f64],
    /// Pressure gradient and pressure force of `base_p`, fixed per step: the sweep's continuity
    /// of the predictor reads the flux at (base_u + z_u*, base_p).
    pub base_gradient: Vec<V>,
    pub base_force: Vec<V>,
    /// Inner Krylov iterations of the momentum and pressure solves, over every application.
    pub momentum_iterations: AtomicU64,
    pub pressure_iterations: AtomicU64,
    pub applications: AtomicU64,
    /// Outlet couplings `(owner, rf α)` of the pressure operator.
    pub outlets: &'a [(usize, f64)],
    /// Pressure force of a zero increment (the outlet reference constant), fixed per step.
    pub zero_force: Vec<[f64; 3]>,
    /// Inner-solve storage reused by every application.
    pub momentum_workspace: std::sync::Mutex<GmresWorkspace<f64>>,
    pub pressure_workspace: std::sync::Mutex<GmresWorkspace<f64>>,
}

impl Preconditioner<f64> for SimplePreconditioner<'_, '_> {
    fn apply(&self, r: &[f64], z: &mut [f64]) -> SolverResult<()> {
        let n = self.base_u.len();
        let fail = |e: Error| SolverError::Breakdown(e.to_string());
        // Momentum predictor on the momentum block (J + diag(s)) z_u* = r_u.
        let solution = inner_solve(
            &self.momentum_workspace,
            self.momentum,
            self.momentum_preconditioner,
            &r[..3 * n],
            &self.momentum_iterations,
            self.momentum_solve,
        )?;
        self.applications.fetch_add(1, Relaxed);
        let predicted = (0..n)
            .map(|c| [solution[c], solution[n + c], solution[2 * n + c]])
            .collect::<Vec<_>>();
        // Continuity of the predictor: the exact linear flux of z_u* (affine difference).
        let trial = (0..n)
            .map(|c| add(self.base_u[c], predicted[c]))
            .collect::<Vec<_>>();
        let shifted_flux = face_flux_with(
            self.p,
            self.frozen,
            &trial,
            self.base_p,
            &self.base_gradient,
            &self.base_force,
        )
        .map_err(fail)?;
        let shifted = continuity_rows(self.p, self.frozen, &shifted_flux);
        if shifted.iter().any(|v| !v.is_finite()) {
            return Err(fail(Error::Invalid("nonfinite coupled residual")));
        }
        let w = self.frozen.continuity_weight;
        // The Rhie–Chow Laplacian L approximates −∂(div q)/∂p: L z_p = D z_u* − r_c.
        let rhs = (0..n)
            .map(|c| (shifted[c] - self.base_residual[3 * n + c] - r[3 * n + c]) / w)
            .collect::<Vec<_>>();
        let mut correction = inner_solve(
            &self.pressure_workspace,
            self.pressure,
            self.pressure_preconditioner,
            &rhs,
            &self.pressure_iterations,
            self.pressure_solve,
        )?;
        // Global mass balance. With z_u = z_u* − G z_p / a_P the corrected continuity is
        // rhs − L z_p cell by cell, whose sum is Σ rhs − Σ_outlet rf α z_p (interior faces cancel).
        // The viscous Schur term leaves that sum nonzero; a uniform shift of z_p, which moves only
        // the outlet fluxes, makes it vanish so every application conserves mass globally.
        let outlet_weight: f64 = self.outlets.iter().map(|&(_, d)| d).sum();
        if outlet_weight > 0.0 {
            let outflow: f64 = self.outlets.iter().map(|&(c, d)| d * correction[c]).sum();
            let shift = (rhs.iter().sum::<f64>() - outflow) / outlet_weight;
            correction.iter_mut().for_each(|z| *z += shift);
        }
        // Velocity correction z_u = z_u* − G z_p / (a_P + s).
        let force = pressure_force(
            self.p,
            &correction,
            &pressure_gradient(self.p, &correction).map_err(fail)?,
        )
        .map_err(fail)?;
        // The pressure force of an increment has no boundary constants except the outlet
        // reference, which pressure_force evaluates at the absolute value: remove it.
        let zero = &self.zero_force;
        for c in 0..n {
            let diagonal = self.frozen.diagonal[c] + self.shift[c];
            for k in 0..3 {
                z[k * n + c] = predicted[c][k] - (force[c][k] - zero[c][k]) / diagonal;
            }
            z[3 * n + c] = correction[c];
        }
        Ok(())
    }
    fn label(&self) -> &'static str {
        "simple-block"
    }
    fn is_symmetric_positive_definite(&self) -> bool {
        false
    }
}
