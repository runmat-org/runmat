//! Diagnosis of an iterative SPD solve that ended without reaching its tolerance.
//!
//! Conjugate gradients end early on their own when the preconditioner or the operator breaks
//! down, and the stall monitor (`runmat_sparse_solvers::krylov::stall`) ends a solve whose
//! residual stagnates, diverges or cannot reach the tolerance within the iteration limit. This
//! module turns that ending into a [`StallDiagnosis`] with a stable code:
//!
//! - **Free DOFs** (`FEA_SOLVER_FREE_DOFS`): unknowns with no stiffness at all, or a body that
//!   can move as a rigid body because its supports do not hold it. The check runs on the solved
//!   matrix: rows without a diagonal entry, and, when the rigid-body modes of the mesh are known,
//!   the stiffness of the six rigid motions of every connected body. A body whose rigid motions
//!   include one with energy below [`FREE_MOTION_ENERGY_RATIO`] of its diagonal is free in that
//!   motion, and the diagnosis names the body and the motion.
//! - **Preconditioner breakdown** (`FEA_SOLVER_PRECONDITIONER_BREAKDOWN`): the preconditioner
//!   failed or produced a direction of non-positive curvature, so it is not positive definite on
//!   this system.
//! - **Divergence** (`FEA_SOLVER_DIVERGED`) and **stagnation** (`FEA_SOLVER_STAGNATED`), with
//!   the residual reached.
//! - **Tolerance out of reach** (`FEA_SOLVER_TOLERANCE_OUT_OF_REACH`): the residual falls, but
//!   too slowly to reach the tolerance within the iteration limit.
// The 6×6 dense kernels below index several arrays with one loop counter.
#![allow(clippy::needless_range_loop)]
use runmat_sparse_solvers::{
    krylov::{
        stall::{StallKind, StallReport},
        KrylovReport, StopFlag,
    },
    precond::NearNullspace,
    CsrRef,
};

#[cfg(test)]
thread_local! {
    /// Makes [`diagnose`] report stagnation on this thread, whatever the solve reached.
    static FORCE_STAGNATION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Sets whether [`diagnose`] reports stagnation on this thread until the guard drops, which
/// restores the previous setting. An automatic selection then starts conjugate gradients at any
/// size, so a small fixture reaches the stall. The shared solves carry the setting onto pool
/// workers.
#[cfg(test)]
pub(crate) struct ForcedStagnation {
    previous: bool,
}

#[cfg(test)]
impl ForcedStagnation {
    pub(crate) fn set(forced: bool) -> Self {
        Self {
            previous: FORCE_STAGNATION.with(|flag| flag.replace(forced)),
        }
    }

    pub(crate) fn current() -> bool {
        FORCE_STAGNATION.with(std::cell::Cell::get)
    }
}

#[cfg(test)]
impl Drop for ForcedStagnation {
    fn drop(&mut self) {
        FORCE_STAGNATION.with(|flag| flag.set(self.previous));
    }
}

/// A rigid motion whose stiffness, relative to the diagonal, is below this ratio is free:
/// `μ = vᵀKv / vᵀDv`, the smallest eigenvalue of the 6×6 pencil of the body's rigid motions.
/// An unsupported body gives `μ` at roundoff level (about `1e-15`); a body held by even one
/// small support gives `μ` many orders above this.
pub(crate) const FREE_MOTION_ENERGY_RATIO: f64 = 1.0e-9;

/// Bodies and motions a diagnosis lists before it summarizes the rest.
const LISTED: usize = 4;

/// Why an iterative SPD solve ended without reaching its tolerance.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StallDiagnosis {
    pub kind: StallDiagnosisKind,
    pub message: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StallDiagnosisKind {
    FreeDofs,
    PreconditionerBreakdown,
    Diverged,
    Stagnated,
    ToleranceOutOfReach,
    IterationLimit,
}

impl StallDiagnosisKind {
    pub(crate) fn code(self) -> &'static str {
        match self {
            Self::FreeDofs => "FEA_SOLVER_FREE_DOFS",
            Self::PreconditionerBreakdown => "FEA_SOLVER_PRECONDITIONER_BREAKDOWN",
            Self::Diverged => "FEA_SOLVER_DIVERGED",
            Self::Stagnated => "FEA_SOLVER_STAGNATED",
            Self::ToleranceOutOfReach => "FEA_SOLVER_TOLERANCE_OUT_OF_REACH",
            Self::IterationLimit => "FEA_SOLVER_ITERATION_LIMIT",
        }
    }

    /// Whether a direct factorization of the same matrix can still solve it. A singular
    /// matrix (free DOFs) cannot be factored as positive definite.
    pub(crate) fn admits_direct_fallback(self) -> bool {
        !matches!(self, Self::FreeDofs)
    }
}

/// The code of the warning a direct fallback adds to its solve.
pub(crate) const DIRECT_FALLBACK_CODE: &str = "FEA_SOLVER_FALLBACK_DIRECT";

/// The longest message that warning can have, in bytes. Resource plans reserve room for it, and
/// a longer message is cut to it.
pub(crate) const DIRECT_FALLBACK_MESSAGE_BYTES: usize = 1024;

/// The diagnostic an SPD outcome's diagnosis adds to a solve result: an error naming why
/// conjugate gradients stopped, or, when the factorization then solved the system, a warning
/// that says so.
pub(crate) fn outcome_diagnostic(
    outcome: &super::SpdSolveOutcome,
) -> Option<crate::diagnostics::FeaDiagnostic> {
    use crate::diagnostics::{FeaDiagnostic, FeaDiagnosticSeverity};
    let diagnosis = outcome.diagnosis.as_ref()?;
    Some(if outcome.fallback_direct {
        direct_fallback_warning(diagnosis)
    } else {
        FeaDiagnostic {
            code: diagnosis.kind.code().to_string(),
            severity: FeaDiagnosticSeverity::Error,
            message: diagnosis.message.clone(),
        }
    })
}

/// The warning of a solve the factorization completed. Its message is at most
/// [`DIRECT_FALLBACK_MESSAGE_BYTES`] long and is cut between characters.
pub(crate) fn direct_fallback_warning(
    diagnosis: &StallDiagnosis,
) -> crate::diagnostics::FeaDiagnostic {
    let mut message = format!(
        "{}: {}; the sparse Cholesky factorization solved the system instead",
        diagnosis.kind.code(),
        diagnosis.message
    );
    if message.len() > DIRECT_FALLBACK_MESSAGE_BYTES {
        let end = (0..=DIRECT_FALLBACK_MESSAGE_BYTES)
            .rev()
            .find(|&end| message.is_char_boundary(end))
            .unwrap_or(0);
        message.truncate(end);
    }
    crate::diagnostics::FeaDiagnostic {
        code: DIRECT_FALLBACK_CODE.to_string(),
        severity: crate::diagnostics::FeaDiagnosticSeverity::Warning,
        message,
    }
}

/// The diagnosis of a PCG solve that did not converge; `None` when it converged or was
/// cancelled. `near_nullspace` holds the mesh's rigid-body modes in row order when known.
pub(crate) fn diagnose(
    a: CsrRef<'_, f64>,
    near_nullspace: Option<&NearNullspace>,
    block_size: usize,
    report: &KrylovReport,
    maximum_iterations: usize,
) -> Option<StallDiagnosis> {
    #[cfg(test)]
    if ForcedStagnation::current() {
        return Some(StallDiagnosis {
            kind: StallDiagnosisKind::Stagnated,
            message: format!(
                "stagnation forced by a test after {} iterations",
                report.iterations
            ),
        });
    }
    if report.converged() {
        return None;
    }
    let reached = report.stall.map_or(report.relative_residual, |stall| {
        stall.best_relative_residual
    });
    // A singular system explains every other ending, so it is checked first.
    if let Some(free) = free_dofs(a, near_nullspace, block_size) {
        return Some(StallDiagnosis {
            kind: StallDiagnosisKind::FreeDofs,
            message: format!(
                "{free}; the system is singular, so no solver can reach the tolerance \
                 (relative residual reached {reached:.3e} after {} iterations)",
                report.iterations
            ),
        });
    }
    if matches!(
        report.flag,
        StopFlag::PreconditionerFailure | StopFlag::Breakdown
    ) {
        return Some(StallDiagnosis {
            kind: StallDiagnosisKind::PreconditionerBreakdown,
            message: format!(
                "the preconditioner broke down after {} iterations (pcg flag {}): it is not \
                 positive definite on this system; relative residual reached {reached:.3e}",
                report.iterations,
                report.flag.code()
            ),
        });
    }
    let ended = report.stall;
    Some(match ended {
        Some(stall) => stall_message(stall, maximum_iterations, report.relative_residual),
        None => StallDiagnosis {
            kind: StallDiagnosisKind::IterationLimit,
            message: format!(
                "pcg reached its limit of {} iterations at relative residual {reached:.3e}",
                report.iterations
            ),
        },
    })
}

fn stall_message(stall: StallReport, maximum_iterations: usize, certified: f64) -> StallDiagnosis {
    let rate = if stall.reduction_per_100.is_finite() {
        format!(
            ", {:.3} reduction per 100 iterations",
            stall.reduction_per_100
        )
    } else {
        String::new()
    };
    match stall.kind {
        StallKind::Divergence => StallDiagnosis {
            kind: StallDiagnosisKind::Diverged,
            message: format!(
                "pcg diverged at iteration {}: relative residual {:.3e} after a best of {:.3e}",
                stall.iteration, stall.relative_residual, stall.best_relative_residual
            ),
        },
        StallKind::Stagnation if stall.idle_replacements > 0 => StallDiagnosis {
            kind: StallDiagnosisKind::Stagnated,
            message: format!(
                "pcg stagnated: the updated residual fell below the target {} times in a row \
                 without the true relative residual ‖b − A x‖/‖b‖ improving by {:.0}% \
                 (iteration {}, best true relative residual {:.3e}); the best iterate's true \
                 relative residual is {certified:.3e} against a target of {:.3e}, which is below \
                 the accuracy conjugate gradients attain on this system",
                stall.idle_replacements,
                100.0 * (1.0 - runmat_sparse_solvers::krylov::stall::StallWindow::STAGNATION_RATIO),
                stall.iteration,
                stall.best_relative_residual,
                stall.tolerance,
            ),
        },
        StallKind::Stagnation => StallDiagnosis {
            kind: StallDiagnosisKind::Stagnated,
            message: format!(
                "pcg stagnated: less than {:.0}% reduction of the relative residual over the \
                 last {} iterations (iteration {}, best updated relative residual {:.3e}{rate}); \
                 the best iterate's true relative residual ‖b − A x‖/‖b‖ is {certified:.3e} \
                 against a target of {:.3e}{}",
                100.0 * (1.0 - runmat_sparse_solvers::krylov::stall::StallWindow::STAGNATION_RATIO),
                stall.window,
                stall.iteration,
                stall.best_relative_residual,
                stall.tolerance,
                if stall.best_relative_residual <= stall.tolerance && certified > stall.tolerance {
                    ": the updated residual met the target but the true residual did not, so the \
                     target is below the accuracy conjugate gradients attain on this system"
                } else {
                    ""
                }
            ),
        },
        StallKind::ToleranceOutOfReach => StallDiagnosis {
            kind: StallDiagnosisKind::ToleranceOutOfReach,
            message: format!(
                "pcg converges too slowly to reach the tolerance: at iteration {} the relative \
                 residual is {:.3e}{rate}, which projects to {} iterations against a limit of {}{}",
                stall.iteration,
                stall.best_relative_residual,
                stall.projected_iterations,
                stall.limit,
                if stall.limit < maximum_iterations {
                    " (the iterations that cost as much as a direct factorization)"
                } else {
                    ""
                }
            ),
        },
    }
}

/// Unknowns or bodies the matrix leaves free, described for a diagnostic; `None` when every
/// unknown has stiffness and every body's rigid motions are held.
pub(crate) fn free_dofs(
    a: CsrRef<'_, f64>,
    near_nullspace: Option<&NearNullspace>,
    block_size: usize,
) -> Option<String> {
    let n = a.nrows();
    let block = block_size.max(1);
    let describe_row = |row: usize| {
        if block == 3 {
            format!("node {} {}", row / 3, ["x", "y", "z"][row % 3])
        } else {
            format!("unknown {row}")
        }
    };
    let diagonal = a.diagonal();
    let unstiff: Vec<usize> = (0..n)
        .filter(|&row| !(diagonal[row].is_finite() && diagonal[row] > 0.0))
        .collect();
    if !unstiff.is_empty() {
        let listed: Vec<String> = unstiff
            .iter()
            .take(LISTED)
            .map(|&row| describe_row(row))
            .collect();
        return Some(format!(
            "{} unknowns have no stiffness ({}{})",
            unstiff.len(),
            listed.join(", "),
            if unstiff.len() > LISTED { ", …" } else { "" }
        ));
    }
    let modes = near_nullspace.filter(|modes| modes.count == 6 && modes.vectors.len() == 6 * n)?;
    let bodies = connected_bodies(a);
    let mut position = vec![usize::MAX; n];
    let mut free = Vec::new();
    for (index, rows) in bodies.iter().enumerate() {
        let motions = free_rigid_motions(a, &diagonal, modes, rows, block, &mut position);
        if !motions.is_empty() {
            free.push(format!(
                "body {} ({} nodes, including node {}) can move freely: {}",
                index + 1,
                rows.len() / block,
                rows[0] / block,
                motions.join(" and ")
            ));
        }
    }
    if free.is_empty() {
        return None;
    }
    let count = free.len();
    free.truncate(LISTED);
    Some(format!(
        "{} of {} bodies {} not held by the supports: {}{}",
        count,
        bodies.len(),
        if count == 1 { "is" } else { "are" },
        free.join("; "),
        if count > LISTED { "; …" } else { "" }
    ))
}

/// Rows grouped by connectivity through off-diagonal entries. A row with only its diagonal
/// (a constrained, eliminated unknown) belongs to no body.
fn connected_bodies(a: CsrRef<'_, f64>) -> Vec<Vec<usize>> {
    let n = a.nrows();
    let coupled = |row: usize| {
        let (columns, values) = a.row(row);
        columns
            .iter()
            .zip(values)
            .any(|(&column, &value)| column != row && value != 0.0)
    };
    let mut body = vec![usize::MAX; n];
    let mut bodies = Vec::new();
    let mut stack = Vec::new();
    for start in 0..n {
        if body[start] != usize::MAX || !coupled(start) {
            continue;
        }
        let id = bodies.len();
        let mut rows = Vec::new();
        body[start] = id;
        stack.push(start);
        while let Some(row) = stack.pop() {
            rows.push(row);
            let (columns, values) = a.row(row);
            for (&column, &value) in columns.iter().zip(values) {
                if value != 0.0 && body[column] == usize::MAX {
                    body[column] = id;
                    stack.push(column);
                }
            }
        }
        rows.sort_unstable();
        bodies.push(rows);
    }
    bodies
}

/// The rigid motions of one body that its stiffness does not resist: eigenvectors of the 6×6
/// pencil `(VᵀKV, VᵀDV)` with eigenvalue below [`FREE_MOTION_ENERGY_RATIO`], where `V` holds
/// the rigid-body modes restricted to the body's rows, with the rotations taken about the
/// body's own centroid, and `D` is the diagonal. `position` maps a row to its index in `rows`
/// (or `usize::MAX`) and is restored before returning.
fn free_rigid_motions(
    a: CsrRef<'_, f64>,
    diagonal: &[f64],
    modes: &NearNullspace,
    rows: &[usize],
    block: usize,
    position: &mut [usize],
) -> Vec<String> {
    let n = a.nrows();
    for (index, &row) in rows.iter().enumerate() {
        position[row] = index;
    }
    let mut local: Vec<[f64; 6]> = rows
        .iter()
        .map(|&row| std::array::from_fn(|m| modes.vectors[m * n + row]))
        .collect();
    if block == 3 {
        // A rotation about another point is this rotation plus a translation: subtract each
        // rotation's mean per displacement component so it turns about the body's centroid.
        for m in 3..6 {
            let mut sum = [0.0f64; 3];
            let mut count = [0usize; 3];
            for (index, &row) in rows.iter().enumerate() {
                sum[row % 3] += local[index][m];
                count[row % 3] += 1;
            }
            for (index, &row) in rows.iter().enumerate() {
                let component = row % 3;
                local[index][m] -= sum[component] / count[component].max(1) as f64;
            }
        }
    }
    let mut stiffness = [[0.0f64; 6]; 6];
    let mut mass = [[0.0f64; 6]; 6];
    for (index, &row) in rows.iter().enumerate() {
        let (columns, values) = a.row(row);
        let mut product = [0.0f64; 6];
        for (&column, &value) in columns.iter().zip(values) {
            let Some(other) = local.get(position[column]) else {
                continue;
            };
            for (m, slot) in product.iter_mut().enumerate() {
                *slot += value * other[m];
            }
        }
        let own = local[index];
        for i in 0..6 {
            for j in 0..6 {
                stiffness[i][j] += own[i] * product[j];
                mass[i][j] += own[i] * diagonal[row] * own[j];
            }
        }
    }
    for &row in rows {
        position[row] = usize::MAX;
    }
    let Some(pencil) = reduced_pencil(&stiffness, &mass) else {
        return Vec::new();
    };
    let (values, vectors) = symmetric_eigen(pencil.matrix);
    let axes = ["x", "y", "z"];
    // Squared cosine, in the diagonal energy norm, between each free motion and each unit rigid
    // basis motion (translations, then rotations about the body's centroid).
    let alignment: Vec<[f64; 6]> = (0..6)
        .filter(|&k| values[k] < FREE_MOTION_ENERGY_RATIO)
        .map(|k| {
            let ly = pencil.lower_times(&vectors, k);
            std::array::from_fn(|i| ly[i] * ly[i])
        })
        .collect();
    match alignment.len() {
        0 => Vec::new(),
        6 => vec!["every rigid motion (no support touches it)".to_string()],
        1 => vec![name_motion(&alignment[0], &axes)],
        _ => {
            // A free subspace has no preferred basis: name the unit motions that lie in it.
            let inside: Vec<String> = (0..6)
                .filter(|&i| alignment.iter().map(|cosines| cosines[i]).sum::<f64>() >= 0.9)
                .map(|i| match i {
                    0..=2 => format!("translation {}", axes[i]),
                    _ => format!("rotation about {}", axes[i - 3]),
                })
                .collect();
            if inside.len() >= alignment.len() {
                inside
            } else {
                alignment
                    .iter()
                    .map(|cosines| name_motion(cosines, &axes))
                    .collect()
            }
        }
    }
}

/// A rigid motion named by its squared cosines with the unit motions: a rotation (about the
/// axis it turns about most) when it turns at all, otherwise a translation.
fn name_motion(cosines: &[f64; 6], axes: &[&str; 3]) -> String {
    let dominant = |range: std::ops::Range<usize>| {
        range
            .max_by(|&p, &q| cosines[p].total_cmp(&cosines[q]))
            .unwrap_or(0)
    };
    if cosines[3..].iter().sum::<f64>() >= 0.1 {
        format!("rotation about {}", axes[dominant(3..6) - 3])
    } else {
        format!("translation {}", axes[dominant(0..3)])
    }
}

/// `L⁻¹ K L⁻ᵀ` for the Cholesky factor `L` of the diagonally scaled mass pencil.
struct ReducedPencil {
    matrix: [[f64; 6]; 6],
    factor: [[f64; 6]; 6],
}

impl ReducedPencil {
    /// `L y_k` for eigenvector `k` of the reduced pencil: the free motion's components along
    /// the unit rigid basis motions in the diagonal energy inner product.
    fn lower_times(&self, vectors: &[[f64; 6]; 6], k: usize) -> [f64; 6] {
        std::array::from_fn(|row| {
            (0..=row)
                .map(|column| self.factor[row][column] * vectors[column][k])
                .sum()
        })
    }
}

fn reduced_pencil(stiffness: &[[f64; 6]; 6], mass: &[[f64; 6]; 6]) -> Option<ReducedPencil> {
    let mut scale = [0.0f64; 6];
    for i in 0..6 {
        if mass[i][i].is_nan() || mass[i][i] <= 0.0 {
            return None;
        }
        scale[i] = 1.0 / mass[i][i].sqrt();
    }
    let mut m = [[0.0f64; 6]; 6];
    let mut k = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            m[i][j] = mass[i][j] * scale[i] * scale[j];
            k[i][j] = stiffness[i][j] * scale[i] * scale[j];
        }
    }
    // Cholesky of the scaled mass Gram matrix; the rigid modes of a body with nodes off one
    // line are independent, so it is positive definite.
    let mut factor = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..=i {
            let mut sum = m[i][j];
            for p in 0..j {
                sum -= factor[i][p] * factor[j][p];
            }
            if i == j {
                if sum.is_nan() || sum <= 1.0e-12 {
                    return None;
                }
                factor[i][i] = sum.sqrt();
            } else {
                factor[i][j] = sum / factor[j][j];
            }
        }
    }
    // matrix = L⁻¹ K L⁻ᵀ.
    let solve_lower = |b: [f64; 6]| {
        let mut x = [0.0f64; 6];
        for row in 0..6 {
            let mut sum = b[row];
            for column in 0..row {
                sum -= factor[row][column] * x[column];
            }
            x[row] = sum / factor[row][row];
        }
        x
    };
    let mut half = [[0.0f64; 6]; 6];
    for j in 0..6 {
        let column = solve_lower([k[0][j], k[1][j], k[2][j], k[3][j], k[4][j], k[5][j]]);
        for i in 0..6 {
            half[i][j] = column[i];
        }
    }
    let mut matrix = half.map(solve_lower);
    for i in 0..6 {
        for j in 0..i {
            let mean = 0.5 * (matrix[i][j] + matrix[j][i]);
            matrix[i][j] = mean;
            matrix[j][i] = mean;
        }
    }
    Some(ReducedPencil { matrix, factor })
}

/// Eigenvalues and column eigenvectors of a symmetric 6×6 matrix by cyclic Jacobi rotations.
fn symmetric_eigen(mut a: [[f64; 6]; 6]) -> ([f64; 6], [[f64; 6]; 6]) {
    let mut v = [[0.0f64; 6]; 6];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _sweep in 0..64 {
        let off: f64 = (0..6)
            .flat_map(|i| (0..6).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j] * a[i][j])
            .sum();
        let total: f64 = (0..6).map(|i| a[i][i] * a[i][i]).sum::<f64>() + off;
        if off <= 1.0e-30 * total.max(f64::MIN_POSITIVE) {
            break;
        }
        for p in 0..6 {
            for q in p + 1..6 {
                if a[p][q] == 0.0 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..6 {
                    let (akp, akq) = (a[k][p], a[k][q]);
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..6 {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for row in v.iter_mut() {
                    let (vp, vq) = (row[p], row[q]);
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
    }
    let mut values = [0.0f64; 6];
    for (i, value) in values.iter_mut().enumerate() {
        *value = a[i][i];
    }
    (values, v)
}

#[cfg(test)]
#[path = "stall_tests.rs"]
pub(crate) mod tests;
