use super::{CanonicalFluidError as Error, CanonicalFluidProblem};
use crate::{
    algebra::{
        spmv, ContributionDomain, ContributionId, ContributionProvenance, MatrixProperties,
        OperatorRole, RealSparseAssembler, RealSparseMatrix, SparsePattern,
    },
    solve::shared_sparse::{ambient_plan, control, with_plan, CsrArrays},
};
use runmat_sparse_solvers::{
    csr::CsrRef,
    krylov::{gmres, GmresOptions, KrylovOptions, PreconditionerSide, StopFlag},
    precond::{
        AggregationMultigrid, AggregationOptions, Amg, AmgOptions, IlutOptions, MultigridCycle,
        SchwarzLocal,
    },
    Preconditioner, SolverError,
};

pub(super) fn cell_operator_pattern(
    topology: &crate::topology::FiniteVolumeTopology,
) -> Result<SparsePattern, Error> {
    crate::assembly::finite_volume_scalar::cell_pattern(topology)
        .map_err(|e| Error::Operator(e.to_string()))
}

pub(super) fn assembler(
    p: &CanonicalFluidProblem<'_>,
    label: &str,
) -> Result<RealSparseAssembler, Error> {
    let pattern = p.operator_pattern.clone();
    let mut assembler = RealSparseAssembler::with_pattern(
        pattern,
        OperatorRole::EffectiveTangent,
        MatrixProperties::GENERAL,
    )
    .map_err(|e| Error::Operator(e.to_string()))?;
    assembler.add_contribution(ContributionProvenance {
        domain: ContributionDomain::Fluid,
        contribution_id: ContributionId(label.into()),
    });
    Ok(assembler)
}

/// The two cell-centred linear systems of the canonical flow solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LinearSystem {
    /// Momentum predictor of the segregated solve: convection-diffusion, one solve per
    /// velocity component on their shared operator.
    Momentum,
    /// Pressure correction: a Laplacian-like system.
    PressureCorrection,
}

/// Conservative preconditioner reservation for one cell system (`n` rows, `nnz` entries):
/// ILU(0) on the pattern, or an AMG hierarchy sized as operator complexity 3 plus
/// prolongation/restriction of `nnz` entries each, smoother vectors and a sparse coarse factor
/// of at most `AmgOptions::coarse_size` rows. A built hierarchy is admitted by the bytes it
/// actually holds ([`Amg::resident_bytes`]), not by how those bytes split between levels.
pub(super) struct PreconditionerEnvelope {
    pub resident_bytes_upper_bound: u64,
    pub factor_scalar_operations: u64,
    pub application_scalar_operations: u64,
}

/// AMG for a velocity component's implicit operator. A weak strength threshold keeps the
/// couplings across thin (graded) cells in the aggregates, which ILU(0) and the default
/// threshold leave unresolved.
pub(super) fn momentum_amg_options() -> AmgOptions {
    AmgOptions {
        strength_threshold: 0.1,
        ..AmgOptions::default()
    }
}

/// AMG for the coupled step's Schur pressure. At the default strength threshold of 0 the
/// aggregates of a graded tetrahedral pipe (174 960 cells, Re 5 000) merge across the weak
/// couplings along thin cells and the coarse rows densify to 27, 165 and 475 entries
/// (operator complexity 5.8), outside the admitted envelope; a threshold of 0.1 keeps the
/// hierarchy inside it.
pub(super) fn pressure_amg_options() -> AmgOptions {
    AmgOptions {
        strength_threshold: 0.1,
        ..AmgOptions::default()
    }
}

/// Rows per smoother subdomain of the convective momentum preconditioner, on every level. The
/// subdomain count follows each level's size alone, so the preconditioner (and the solve) is
/// the same for every thread count. The tetrahedral Re 40 pipe (15 067 cells, 45 201 rows)
/// takes 3 fine subdomains; one RCM-ordered ILUT of its whole block factors in 1.7 s on one
/// thread.
const MOMENTUM_SUBDOMAIN_ROWS: usize = 16_384;

/// Rows per smoother subdomain on the coarse multigrid levels, in a V-cycle. Coarse levels
/// are smaller than [`MOMENTUM_SUBDOMAIN_ROWS`], and as one subdomain each their ILUT
/// solves ran serially while the other threads waited. On the tetrahedral Re 40 pipe
/// (15 067 cells, 16 threads, other jobs on the machine) a W-cycle with one coarse subdomain
/// took 1 100 FGMRES iterations and 141 s; a V-cycle with 4 096-row coarse subdomains takes
/// 981 iterations and 86 s (2 048 rows: 990 and 86 s; a W-cycle with 4 096: 1 013 and 120 s).
/// Smaller subdomains on the finest level instead raise the iterations (8 192 rows: 1 779).
const MOMENTUM_COARSE_SUBDOMAIN_ROWS: usize = 4_096;

/// ILUT controls of each momentum subdomain. On the Re 40 pipe's exact momentum block (with
/// the flux Newton term), a global ILUT in reverse Cuthill–McKee order at these controls
/// takes GMRES 7 iterations to 1e-2 and 15 to 1e-6, against 89 and 217 for the component
/// ILU(0) of the first-order operator it replaces; drop 1e-3 with fill 10 saves one or two
/// iterations for 1.7 times the setup. In the mesh's own order the same ILUT takes 14 times
/// longer to factor.
pub(super) const MOMENTUM_ILUT: IlutOptions = IlutOptions {
    drop_tolerance: 1e-2,
    fill: 5,
};

/// Bound on the rows of the finest level's smoother subdomains, overlap included, as a
/// multiple of the block's rows. The reservation admits their factors at this bound.
pub(super) const MOMENTUM_OVERLAP_ROWS_FACTOR: usize = 2;

/// Bound on the rows of the coarse levels' smoother subdomains, overlap included, per row of
/// the block. The Re 40 tetrahedral pipe's coarse levels hold 0.42 rows per block row.
pub(super) const MOMENTUM_COARSE_SMOOTHER_ROWS_PER_ROW: usize = 2;

/// Bound on the stored entries of the coarse multigrid levels, per row of the momentum block
/// (the finest level is the block itself, borrowed). The Re 40 tetrahedral pipe's momentum
/// block (43 entries per row) keeps 16 to 18 per row on its coarse levels.
pub(super) const MOMENTUM_COARSE_ENTRIES_PER_ROW: u64 = 32;

/// The coupled step's preconditioner of a convection-dominated momentum block: the shared
/// crate's aggregation multigrid over the three velocity components (component-major, one
/// aggregate per cell for all three), smoothed on every level by restricted additive Schwarz
/// with RCM-ordered ILUT subdomains. The coarse levels carry the modes that a one-level
/// partitioned ILUT leaves to the Krylov solver, whose iteration count then grows with the
/// mesh.
pub(super) fn convective_momentum_preconditioner(
    block: CsrRef<'_, f64>,
) -> Result<AggregationMultigrid<'_>, SolverError> {
    aggregation_preconditioner(block, 3)
}

/// The shared crate's aggregation multigrid of a cell system with `components` unknowns per
/// cell, inside the bounds the reservation admits for it
/// ([`super::resources::aggregation_multigrid_bytes`]): smoother subdomain rows per level and
/// coarse-level entries, each per row of the system.
pub(super) fn aggregation_preconditioner(
    matrix: CsrRef<'_, f64>,
    components: usize,
) -> Result<AggregationMultigrid<'_>, SolverError> {
    let rows = matrix.nrows();
    let preconditioner = AggregationMultigrid::new(
        matrix,
        &AggregationOptions {
            components,
            smoother: SchwarzLocal::Ilut(MOMENTUM_ILUT),
            subdomain_rows: MOMENTUM_SUBDOMAIN_ROWS,
            coarse_subdomain_rows: Some(MOMENTUM_COARSE_SUBDOMAIN_ROWS),
            overlap: 1,
            cycle: MultigridCycle::V,
            ..AggregationOptions::default()
        },
        control(),
    )?;
    let statistics = preconditioner.statistics();
    tracing::debug!(
        rows,
        components,
        levels = ?statistics.level_rows,
        entries = ?statistics.level_nnz,
        smoother_rows = ?statistics.smoother_rows,
        operator_complexity = statistics.operator_complexity,
        "fluid aggregation multigrid"
    );
    let fine = statistics.smoother_rows[0];
    let coarse = statistics.smoother_rows[1..].iter().sum::<usize>();
    let entries = statistics.level_nnz.iter().skip(1).sum::<usize>();
    for (bound, required, admitted) in [
        (
            "fine smoother rows",
            fine,
            rows.saturating_mul(MOMENTUM_OVERLAP_ROWS_FACTOR),
        ),
        (
            "coarse smoother rows",
            coarse,
            rows.saturating_mul(MOMENTUM_COARSE_SMOOTHER_ROWS_PER_ROW),
        ),
        (
            "coarse entries",
            entries,
            rows.saturating_mul(MOMENTUM_COARSE_ENTRIES_PER_ROW as usize),
        ),
    ] {
        if required > admitted {
            tracing::warn!(
                bound,
                required,
                admitted,
                levels = ?statistics.level_rows,
                entries = ?statistics.level_nnz,
                smoother_rows = ?statistics.smoother_rows,
                "fluid aggregation multigrid exceeds its admitted bound"
            );
            return Err(SolverError::OverBudget {
                required: required as u64,
                budget: admitted as u64,
            });
        }
    }
    Ok(preconditioner)
}

/// An AMG hierarchy must stay inside the admitted per-system preconditioner envelope.
pub(super) fn within_admission(
    amg: &Amg,
    planned: &PreconditionerEnvelope,
) -> Result<(), SolverError> {
    let required = amg.resident_bytes();
    tracing::debug!(
        required,
        envelope = planned.resident_bytes_upper_bound,
        "fluid AMG hierarchy resident bytes"
    );
    if required > planned.resident_bytes_upper_bound {
        tracing::warn!(
            required,
            envelope = planned.resident_bytes_upper_bound,
            levels = ?amg.statistics().level_rows,
            entries = ?amg.statistics().level_nnz,
            operator_complexity = amg.statistics().operator_complexity,
            "fluid AMG hierarchy exceeds its admitted envelope"
        );
        return Err(SolverError::OverBudget {
            required,
            budget: planned.resident_bytes_upper_bound,
        });
    }
    Ok(())
}

impl PreconditionerEnvelope {
    pub(super) fn for_counts(n: u64, nnz: u64) -> Option<Self> {
        let coarse = AmgOptions::default().coarse_size as u64;
        let coarse_bytes = runmat_sparse_solvers::estimate::direct_reservation_bytes(
            usize::try_from(coarse).ok()?,
            usize::try_from(coarse.checked_mul(27)?).ok()?,
            true,
        );
        let hierarchy = nnz
            .checked_mul(3)?
            .checked_add(nnz.checked_mul(2)?)?
            .checked_mul(24)?
            .checked_add(n.checked_mul(3 * 8 * 8)?)?;
        let ilu = nnz.checked_mul(24)?.checked_add(n.checked_mul(24)?)?;
        Some(Self {
            resident_bytes_upper_bound: hierarchy.max(ilu).checked_add(coarse_bytes)?,
            factor_scalar_operations: nnz.checked_mul(400)?,
            application_scalar_operations: nnz.checked_mul(40)?,
        })
    }
}

pub(super) fn solve(
    p: &CanonicalFluidProblem<'_>,
    a: &RealSparseMatrix,
    b: &[f64],
    current: &[f64],
    system: LinearSystem,
) -> Result<(Vec<f64>, u64), Error> {
    let (mut solved, iterations) = solve_many(p, a, &[b], &[current], system)?;
    Ok((
        solved.pop().ok_or(Error::Invalid("linear solve count"))?,
        iterations,
    ))
}

/// Solves `A x_k = b_k` for every right-hand side `b_k`, starting each from `current_k`, with
/// one preconditioner of `A` for all of them (the three velocity components of the segregated
/// momentum predictor share their operator).
///
/// Both systems are preconditioned by the shared crate's aggregation multigrid with RCM-ILUT
/// Schwarz smoothing ([`aggregation_preconditioner`]). On graded wall layers the cell
/// couplings across a thin cell exceed those along it by the cell's aspect ratio; the
/// multigrid pairs cells only along their strong couplings and the ILUT smoother factors
/// those couplings in each subdomain, where ILU(0) in mesh order and smoothed aggregation
/// without a strength threshold leave them to the Krylov solver.
pub(super) fn solve_many(
    p: &CanonicalFluidProblem<'_>,
    a: &RealSparseMatrix,
    rhs: &[&[f64]],
    currents: &[&[f64]],
    system: LinearSystem,
) -> Result<(Vec<Vec<f64>>, u64), Error> {
    if rhs.len() != currents.len()
        || a.rows() != a.columns()
        || rhs
            .iter()
            .zip(currents)
            .any(|(b, current)| current.len() != b.len() || a.rows() != b.len())
        || rhs
            .iter()
            .chain(currents)
            .any(|v| v.iter().any(|v| !v.is_finite()))
    {
        return Err(Error::Invalid("linear correction inventory"));
    }
    let arrays = CsrArrays::of(a);
    let view = arrays.view();
    // Solve A δ = b − A x, then retain x + δ. The relative Krylov target applies to the
    // current defect, not the much larger relaxed RHS. Starting each outer solve from zero
    // can discard precisely the low-Re correction needed by the independently evaluated
    // original force-balance gate.
    let mut defects = Vec::with_capacity(rhs.len());
    for (b, current) in rhs.iter().zip(currents) {
        let action = spmv(a, current).map_err(|e| Error::Operator(e.to_string()))?;
        let defect = b
            .iter()
            .zip(&action)
            .map(|(b, a)| b - a)
            .collect::<Vec<_>>();
        // Near outer convergence the defect approaches the rounding level of the assembled
        // system; a purely relative target on it would ask Krylov for digits below that
        // level. The target is the larger of the relative defect reduction and a rounding
        // floor of the original right-hand side and operator action.
        let rounding_floor = 64.0
            * f64::EPSILON
            * b.iter()
                .zip(&action)
                .fold(0.0f64, |sum, (b, a)| sum.hypot(b.abs() + a.abs()));
        let defect_norm = defect.iter().fold(0.0f64, |sum, v| sum.hypot(*v));
        defects.push((defect_norm > rounding_floor).then(|| {
            let tolerance = p
                .policy
                .linear_relative_tolerance
                .max(rounding_floor / defect_norm);
            (defect, tolerance)
        }));
    }
    let maximum_iterations = p.policy.maximum_linear_iterations;
    let restart = p.policy.gmres_restart;
    let solved = with_plan(ambient_plan(), || {
        let mut preconditioner = None;
        let mut out = Vec::with_capacity(defects.len());
        for defect in &defects {
            let Some((defect, tolerance)) = defect else {
                out.push(None);
                continue;
            };
            if preconditioner.is_none() {
                preconditioner = Some(aggregation_preconditioner(view, 1)?);
            }
            let mut correction = vec![0.0; defect.len()];
            let report = gmres(
                &view,
                preconditioner
                    .as_ref()
                    .map(|m| m as &dyn Preconditioner<f64>),
                defect,
                &mut correction,
                &KrylovOptions {
                    rtol: *tolerance,
                    max_iterations: maximum_iterations,
                    record_history: true,
                    ..KrylovOptions::default()
                },
                &GmresOptions {
                    restart,
                    side: PreconditionerSide::Right,
                    ..GmresOptions::default()
                },
                control(),
            )?;
            out.push(Some((correction, report)));
        }
        Ok::<_, SolverError>(out)
    });
    let solved = solved.map_err(|error| match error {
        SolverError::Cancelled => Error::Cancelled,
        SolverError::OverBudget { .. } => {
            Error::Resource("preconditioner exceeds original admission")
        }
        other => Error::Operator(other.to_string()),
    })?;
    let mut iterations = 0u64;
    let mut results = Vec::with_capacity(solved.len());
    for (current, solved) in currents.iter().zip(solved) {
        let Some((correction, report)) = solved else {
            results.push(current.to_vec());
            continue;
        };
        if !report.converged() {
            tracing::warn!(
                ?system,
                iterations = report.iterations,
                relative_residual = report.relative_residual,
                flag = ?report.flag,
                history = ?report
                    .residual_history
                    .iter()
                    .step_by(25)
                    .map(|r| format!("{:.2e}", r / report.rhs_norm.max(f64::MIN_POSITIVE)))
                    .collect::<Vec<_>>(),
                "segregated fluid linear solve did not converge"
            );
            return Err(Error::LinearNotConverged {
                iterations: u32::try_from(report.iterations).unwrap_or(u32::MAX),
                relative_residual: Some(report.relative_residual),
                breakdown: report.flag == StopFlag::Breakdown,
            });
        }
        iterations += report.iterations as u64;
        let x = current
            .iter()
            .zip(correction)
            .map(|(x, d)| x + d)
            .collect::<Vec<_>>();
        if x.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("nonfinite linear correction"));
        }
        results.push(x);
    }
    Ok((results, iterations))
}

/// The CFD entry point to the shared restarted GMRES: every fluid Krylov solve goes through
/// here, so a change of the shared solver interface is made in one place.
#[allow(clippy::too_many_arguments)]
pub(super) fn restarted_gmres(
    workspace: &mut runmat_sparse_solvers::krylov::GmresWorkspace<f64>,
    operator: &dyn runmat_sparse_solvers::LinearOperator<f64>,
    preconditioner: Option<&dyn Preconditioner<f64>>,
    rhs: &[f64],
    x: &mut [f64],
    relative_tolerance: f64,
    maximum_iterations: usize,
    restart: usize,
    side: PreconditionerSide,
) -> Result<runmat_sparse_solvers::krylov::KrylovReport, SolverError> {
    runmat_sparse_solvers::krylov::gmres_with_workspace(
        workspace,
        operator,
        preconditioner,
        rhs,
        x,
        &KrylovOptions {
            rtol: relative_tolerance,
            max_iterations: maximum_iterations,
            return_best_iterate: true,
            ..KrylovOptions::default()
        },
        &GmresOptions {
            restart,
            side,
            ..GmresOptions::default()
        },
        control(),
    )
}
