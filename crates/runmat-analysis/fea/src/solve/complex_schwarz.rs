//! Preconditioned iterative solve of large sparse complex-symmetric systems.
//!
//! The preconditioner is a two-level overlapping Schwarz method applied multiplicatively
//! between levels. For a residual r it computes, with A the assembled operator:
//!
//! 1. z = R_cᵀ A_c⁻¹ R_c r on the coarse unknowns;
//! 2. z ← z + Σ_i R̃_iᵀ A_i⁻¹ R_i (r − A z) over the overlapping subdomains, each writing
//!    only the unknowns it owns (Cai and Sarkis, SIAM J. Sci. Comput. 21(2), 1999);
//! 3. z ← z + R_sᵀ A_s⁻¹ R_s (r − A z) on one last block, the shell.
//!
//! The caller chooses the unknowns of each block. For hierarchical edge elements the coarse
//! block is the lowest-order space on the same mesh, which gives the multiplicative Schwarz
//! splitting between polynomial orders of Lee, Lee and Lee (IEEE T-MTT 51(8), 2003), here
//! with subdomain solves for the higher order.
//!
//! A block is factored in single precision where that gives a few correct digits, because
//! the factors are most of the memory, and in double precision otherwise. GMRES runs in double precision and
//! stops on the true residual of A.
use super::complex_symmetric::SystemSolution;
use super::scaled_factor::{FactorCounts, KeptAnalysis, MixedFactor};
use super::shared_sparse::{ambient_plan, control, with_plan};
use super::sparse_direct::{
    certified_residual, complex_rhs, ComplexDirectSolution, SparseDirectError,
};
use runmat_sparse_solvers::error::{SolverError, SolverResult};
use runmat_sparse_solvers::estimate::{krylov_workspace_bytes, KrylovMethod};
use runmat_sparse_solvers::krylov::{gmres, GmresOptions, KrylovOptions};
use runmat_sparse_solvers::par;
use runmat_sparse_solvers::{c64, CsrRef, Preconditioner};

const ZERO: c64 = c64::new(0.0, 0.0);
/// Arnoldi vectors kept before a restart.
const RESTART: usize = 120;
const MAX_ITERATIONS: usize = 600;

/// Unknowns of each block, sorted. Every unknown must be in the coarse block, in the shell
/// or owned by exactly one subdomain.
#[derive(Debug, Clone, Default)]
pub struct SchwarzLayout {
    pub coarse: Vec<usize>,
    pub subdomains: Vec<Subdomain>,
    pub shell: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct Subdomain {
    pub rows: Vec<usize>,
    /// Positions in `rows` whose correction this subdomain writes.
    pub owned: Vec<usize>,
}

/// The analyses of every block, kept for later matrices with the same pattern and layout.
pub struct SchwarzAnalyses {
    coarse: KeptAnalysis,
    subdomains: Vec<KeptAnalysis>,
    shell: KeptAnalysis,
}

impl SchwarzAnalyses {
    pub fn new(layout: &SchwarzLayout) -> Self {
        Self {
            coarse: KeptAnalysis::default(),
            subdomains: layout
                .subdomains
                .iter()
                .map(|_| Default::default())
                .collect(),
            shell: KeptAnalysis::default(),
        }
    }

    /// Analyses run so far, over all blocks.
    #[cfg(test)]
    pub fn runs(&self) -> usize {
        let subdomains: usize = self.subdomains.iter().map(KeptAnalysis::runs).sum();
        self.coarse.runs() + self.shell.runs() + subdomains
    }
}

/// Factor of the diagonal block at `rows`.
fn block_factor(
    matrix: CsrRef<'_, c64>,
    rows: &[usize],
    kept: &KeptAnalysis,
) -> SolverResult<MixedFactor> {
    MixedFactor::for_preconditioner(matrix.submatrix(rows, rows).as_ref(), kept)
}

/// Correction of a block for the residual entries at `rows`.
fn correction(factor: &MixedFactor, rows: &[usize], residual: &[c64]) -> SolverResult<Vec<c64>> {
    let local: Vec<c64> = rows.iter().map(|&row| residual[row]).collect();
    factor.solve(&local)
}

struct Schwarz<'a> {
    matrix: CsrRef<'a, c64>,
    layout: &'a SchwarzLayout,
    coarse: MixedFactor,
    subdomains: Vec<MixedFactor>,
    shell: Option<MixedFactor>,
}

impl<'a> Schwarz<'a> {
    fn new(
        matrix: CsrRef<'a, c64>,
        layout: &'a SchwarzLayout,
        kept: &SchwarzAnalyses,
    ) -> SolverResult<Self> {
        check_layout(matrix.nrows(), layout)?;
        // The two large blocks spread over the cores by themselves; the subdomains are small
        // and run side by side.
        let coarse = block_factor(matrix, &layout.coarse, &kept.coarse)?;
        let shell = (!layout.shell.is_empty())
            .then(|| block_factor(matrix, &layout.shell, &kept.shell))
            .transpose()?;
        let subdomains = par::map_range(layout.subdomains.len(), 1, |i| {
            block_factor(matrix, &layout.subdomains[i].rows, &kept.subdomains[i])
        })
        .into_iter()
        .collect::<SolverResult<Vec<_>>>()?;
        Ok(Self {
            matrix,
            layout,
            coarse,
            subdomains,
            shell,
        })
    }

    /// Bytes of all factors, and the most one of the two large blocks may have held besides
    /// its factor. The subdomains are small enough to neglect there.
    fn bytes(&self) -> u64 {
        let large = [Some(&self.coarse), self.shell.as_ref()];
        let working = large.iter().flatten().map(|b| b.working_bytes()).max();
        let blocks = large.into_iter().flatten().chain(&self.subdomains);
        blocks.map(MixedFactor::bytes).sum::<u64>() + working.unwrap_or(0)
    }
}

impl Schwarz<'_> {
    fn counts(&self) -> FactorCounts {
        let large = std::iter::once(&self.coarse).chain(&self.shell);
        large.chain(&self.subdomains).map(MixedFactor::counts).sum()
    }
}

impl Preconditioner<c64> for Schwarz<'_> {
    fn apply(&self, r: &[c64], z: &mut [c64]) -> SolverResult<()> {
        z.fill(ZERO);
        let layout = self.layout;
        for (&row, value) in layout
            .coarse
            .iter()
            .zip(correction(&self.coarse, &layout.coarse, r)?)
        {
            z[row] = value;
        }
        let mut residual = vec![ZERO; r.len()];
        self.matrix.residual(z, r, &mut residual);
        let corrections = par::map_range(layout.subdomains.len(), 1, |i| {
            correction(&self.subdomains[i], &layout.subdomains[i].rows, &residual)
        });
        for (subdomain, solved) in layout.subdomains.iter().zip(corrections) {
            let correction = solved?;
            for &k in &subdomain.owned {
                z[subdomain.rows[k]] += correction[k];
            }
        }
        if let Some(shell) = &self.shell {
            self.matrix.residual(z, r, &mut residual);
            for (&row, value) in
                layout
                    .shell
                    .iter()
                    .zip(correction(shell, &layout.shell, &residual)?)
            {
                z[row] += value;
            }
        }
        Ok(())
    }

    fn label(&self) -> &'static str {
        "two-level Schwarz"
    }

    fn is_symmetric_positive_definite(&self) -> bool {
        false
    }
}

fn check_layout(dimension: usize, layout: &SchwarzLayout) -> SolverResult<()> {
    let sorted = |rows: &[usize]| {
        rows.windows(2).all(|w| w[0] < w[1]) && rows.last().is_none_or(|&r| r < dimension)
    };
    let mut covered = vec![false; dimension];
    let mut valid = !layout.coarse.is_empty() && sorted(&layout.coarse) && sorted(&layout.shell);
    for subdomain in &layout.subdomains {
        valid &= sorted(&subdomain.rows);
        valid &= subdomain.owned.iter().all(|&k| k < subdomain.rows.len());
    }
    if valid {
        for &row in layout.coarse.iter().chain(&layout.shell) {
            covered[row] = true;
        }
        for subdomain in &layout.subdomains {
            for &k in &subdomain.owned {
                covered[subdomain.rows[k]] = true;
            }
        }
        valid = covered.iter().all(|&c| c);
    }
    if valid {
        Ok(())
    } else {
        Err(SolverError::InvalidStructure(
            "the Schwarz blocks must be sorted and cover every unknown".into(),
        ))
    }
}

/// Solve for every column to `target`, the relative residual ‖Ax − b‖/‖b‖. A column that
/// does not reach it is an error that names the residual reached.
pub fn solve_complex_schwarz_columns(
    matrix: CsrRef<'_, c64>,
    columns: &[Vec<(f64, f64)>],
    layout: &SchwarzLayout,
    kept: &SchwarzAnalyses,
    target: f64,
) -> Result<SystemSolution, SparseDirectError> {
    let dimension = matrix.nrows();
    let rhs = columns
        .iter()
        .map(|column| complex_rhs(dimension, column))
        .collect::<Result<Vec<_>, _>>()?;
    let failed = |error: SolverError| SparseDirectError::Factorization(error.to_string());
    with_plan(ambient_plan(), || {
        let preconditioner = Schwarz::new(matrix, layout, kept).map_err(failed)?;
        let mut iterations = 0;
        let columns = rhs
            .iter()
            .map(|b| {
                let mut x = vec![ZERO; dimension];
                let report = gmres(
                    &matrix,
                    Some(&preconditioner),
                    b,
                    &mut x,
                    &KrylovOptions {
                        rtol: 0.5 * target,
                        max_iterations: MAX_ITERATIONS,
                        ..KrylovOptions::default()
                    },
                    &GmresOptions {
                        restart: RESTART,
                        ..GmresOptions::default()
                    },
                    control(),
                )
                .map_err(failed)?;
                iterations = iterations.max(report.iterations);
                let residual = certified_residual(matrix, b, &x);
                if residual.is_nan() || residual > target {
                    return Err(SparseDirectError::Factorization(format!(
                        "GMRES reached a relative residual of {residual:.2e} after {} iterations; {target:.0e} is required",
                        report.iterations
                    )));
                }
                Ok(ComplexDirectSolution {
                    solution: x.into_iter().map(|z| (z.re, z.im)).collect(),
                    relative_residual: residual,
                    refinement_relative_residual: residual,
                    refinement_steps: 0,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let krylov = krylov_workspace_bytes(
            KrylovMethod::Gmres { restart: RESTART },
            dimension,
            std::mem::size_of::<c64>(),
        );
        Ok(SystemSolution {
            columns,
            iterations,
            factors: preconditioner.counts(),
            working_bytes: preconditioner.bytes() + krylov,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::super::complex_symmetric::{solve_complex_symmetric_columns, FactorPrecision};
    use super::super::sparse_direct::{complex_operator, ComplexEntry};
    use super::*;

    /// 1D chain with loss, indefinite: every fourth unknown is coarse.
    fn chain(n: usize) -> (Vec<ComplexEntry>, SchwarzLayout) {
        let mut entries = Vec::new();
        let mut push = |row, column, real, imaginary| {
            entries.push(ComplexEntry {
                row,
                column,
                real,
                imaginary,
            })
        };
        for i in 0..n {
            push(i, i, 2.0 - 0.02, 0.01);
            if i + 1 < n {
                push(i, i + 1, -1.0, 0.0);
                push(i + 1, i, -1.0, 0.0);
            }
        }
        let size = n / 8;
        let subdomains = (0..8)
            .map(|part| {
                let first = (part * size).saturating_sub(3);
                let last = ((part + 1) * size + 3).min(n);
                let rows: Vec<usize> = (first..last).collect();
                let owned = (0..rows.len())
                    .filter(|&k| rows[k] / size == part)
                    .collect();
                Subdomain { rows, owned }
            })
            .collect();
        let layout = SchwarzLayout {
            coarse: (0..n).step_by(4).collect(),
            subdomains,
            shell: (n - size - 8..n).collect(),
        };
        (entries, layout)
    }

    #[test]
    fn iterative_and_direct_solutions_agree() {
        let n = 800;
        let (entries, layout) = chain(n);
        let columns: Vec<Vec<(f64, f64)>> = (0..2)
            .map(|c| {
                (0..n)
                    .map(|i| (((i * 7 + c) % 13) as f64 - 6.0, (i % 5) as f64))
                    .collect()
            })
            .collect();
        let matrix = complex_operator(n, &entries).unwrap();
        let matrix = matrix.as_ref();
        let direct = solve_complex_symmetric_columns(
            matrix,
            &columns,
            FactorPrecision::Double,
            &KeptAnalysis::default(),
            u64::MAX,
        );
        let kept = SchwarzAnalyses::new(&layout);
        let solve = || solve_complex_schwarz_columns(matrix, &columns, &layout, &kept, 1e-10);
        let solved = solve().unwrap();
        assert!(solved.iterations > 0 && solved.working_bytes > 0);
        // A second solve reuses the analysis of every block and changes nothing.
        let runs = kept.runs();
        assert_eq!(runs, layout.subdomains.len() + 2);
        for (a, b) in solve().unwrap().columns.iter().zip(&solved.columns) {
            assert_eq!(a.solution, b.solution);
        }
        assert_eq!(kept.runs(), runs);
        for (a, b) in solved.columns.iter().zip(&direct.unwrap().columns) {
            assert!(a.relative_residual <= 1e-10);
            let norm: f64 = b.solution.iter().map(|z| z.0.hypot(z.1).powi(2)).sum();
            let error: f64 = a
                .solution
                .iter()
                .zip(&b.solution)
                .map(|(p, q)| (p.0 - q.0).hypot(p.1 - q.1).powi(2))
                .sum();
            assert!((error / norm).sqrt() < 1e-6, "{:e}", (error / norm).sqrt());
        }
    }

    #[test]
    fn a_layout_that_misses_an_unknown_is_rejected() {
        let (entries, mut layout) = chain(80);
        layout.shell.clear();
        layout.subdomains[2].owned.pop();
        let columns = [vec![(1.0, 0.0); 80]];
        let matrix = complex_operator(80, &entries).unwrap();
        let kept = SchwarzAnalyses::new(&layout);
        let result = solve_complex_schwarz_columns(matrix.as_ref(), &columns, &layout, &kept, 1e-8);
        assert!(matches!(result, Err(SparseDirectError::Factorization(m)) if m.contains("cover")));
    }
}
