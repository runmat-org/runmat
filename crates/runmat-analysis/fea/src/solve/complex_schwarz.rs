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
use super::complex_symmetric::ScaledFactor;
use super::shared_sparse::{ambient_plan, control, with_plan};
use super::sparse_direct::{
    certified_residual, complex_operator, complex_rhs, ComplexDirectSolution, ComplexEntry,
    SparseDirectError,
};
use runmat_sparse_solvers::error::{SolverError, SolverResult};
use runmat_sparse_solvers::krylov::{gmres, GmresOptions, KrylovOptions};
use runmat_sparse_solvers::par;
use runmat_sparse_solvers::{c32, c64, CsrMatrix, Preconditioner};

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

pub struct IterativeSolution {
    pub columns: Vec<ComplexDirectSolution>,
    /// Largest iteration count over the columns.
    pub iterations: usize,
}

/// Largest relative error of a single-precision block solve before the block is factored
/// again in double precision.
const SINGLE_PRECISION_ERROR: f64 = 0.05;

/// Factorization of a diagonal block. The curl-curl operator scales gradients by (k h)²
/// against everything else, so on cells far below the wavelength single precision loses
/// them. Each block solves one known system to find out.
enum BlockFactor {
    Single(ScaledFactor<c32>),
    Double(ScaledFactor<c64>),
}

impl BlockFactor {
    fn new(matrix: &CsrMatrix<c64>, rows: &[usize]) -> SolverResult<Self> {
        let block = matrix.submatrix(rows, rows);
        let single = ScaledFactor::<c32>::new(&block)?;
        if single.replaced_pivots() == 0
            && known_solution_error(&block, &single)? < SINGLE_PRECISION_ERROR
        {
            return Ok(Self::Single(single));
        }
        drop(single);
        ScaledFactor::new(&block).map(Self::Double)
    }

    /// Correction of the block for the residual entries at `rows`.
    fn solve(&self, rows: &[usize], residual: &[c64]) -> SolverResult<Vec<c64>> {
        let local: Vec<c64> = rows.iter().map(|&row| residual[row]).collect();
        match self {
            Self::Single(factor) => factor.solve(&local),
            Self::Double(factor) => factor.solve(&local),
        }
    }
}

/// ‖x − v‖/‖v‖ for the computed solution x of A x = A v, v a fixed vector with entries of
/// one size in the scaled unknowns. NaN counts as a failure in the caller's comparison.
fn known_solution_error(matrix: &CsrMatrix<c64>, factor: &ScaledFactor<c32>) -> SolverResult<f64> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let exact: Vec<c64> = factor
        .scale()
        .iter()
        .map(|s| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let angle = (state >> 11) as f64 / (1u64 << 53) as f64 * std::f64::consts::TAU;
            c64::new(angle.cos(), angle.sin()) * *s
        })
        .collect();
    let mut rhs = vec![ZERO; exact.len()];
    matrix.as_ref().spmv(&exact, &mut rhs);
    let solved = factor.solve(&rhs)?;
    let sum: f64 = solved
        .iter()
        .zip(&exact)
        .zip(factor.scale())
        .map(|((x, v), s)| ((x - v) / *s).norm_sqr())
        .sum();
    Ok((sum / exact.len() as f64).sqrt())
}

struct Schwarz<'a> {
    matrix: &'a CsrMatrix<c64>,
    layout: &'a SchwarzLayout,
    coarse: BlockFactor,
    subdomains: Vec<BlockFactor>,
    shell: Option<BlockFactor>,
}

impl<'a> Schwarz<'a> {
    fn new(matrix: &'a CsrMatrix<c64>, layout: &'a SchwarzLayout) -> SolverResult<Self> {
        check_layout(matrix.nrows(), layout)?;
        // The two large blocks spread over the cores by themselves; the subdomains are small
        // and run side by side.
        let coarse = BlockFactor::new(matrix, &layout.coarse)?;
        let shell = (!layout.shell.is_empty())
            .then(|| BlockFactor::new(matrix, &layout.shell))
            .transpose()?;
        let subdomains = par::map_range(layout.subdomains.len(), 1, |i| {
            BlockFactor::new(matrix, &layout.subdomains[i].rows)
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
}

impl Preconditioner<c64> for Schwarz<'_> {
    fn apply(&self, r: &[c64], z: &mut [c64]) -> SolverResult<()> {
        z.fill(ZERO);
        let layout = self.layout;
        for (&row, value) in layout
            .coarse
            .iter()
            .zip(self.coarse.solve(&layout.coarse, r)?)
        {
            z[row] = value;
        }
        let mut residual = vec![ZERO; r.len()];
        self.matrix.as_ref().residual(z, r, &mut residual);
        let corrections = par::map_range(layout.subdomains.len(), 1, |i| {
            self.subdomains[i].solve(&layout.subdomains[i].rows, &residual)
        });
        for (subdomain, correction) in layout.subdomains.iter().zip(corrections) {
            let correction = correction?;
            for &k in &subdomain.owned {
                z[subdomain.rows[k]] += correction[k];
            }
        }
        if let Some(shell) = &self.shell {
            self.matrix.as_ref().residual(z, r, &mut residual);
            for (&row, value) in layout
                .shell
                .iter()
                .zip(shell.solve(&layout.shell, &residual)?)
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
    dimension: usize,
    entries: &[ComplexEntry],
    columns: &[Vec<(f64, f64)>],
    layout: &SchwarzLayout,
    target: f64,
) -> Result<IterativeSolution, SparseDirectError> {
    let matrix = complex_operator(dimension, entries)?;
    let rhs = columns
        .iter()
        .map(|column| complex_rhs(dimension, column))
        .collect::<Result<Vec<_>, _>>()?;
    let failed = |error: SolverError| SparseDirectError::Factorization(error.to_string());
    with_plan(ambient_plan(), || {
        let preconditioner = Schwarz::new(&matrix, layout).map_err(failed)?;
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
                let residual = certified_residual(&matrix, b, &x);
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
        Ok(IterativeSolution {
            columns,
            iterations,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::super::complex_symmetric::solve_complex_symmetric_columns;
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
        let direct = solve_complex_symmetric_columns(n, &entries, &columns).unwrap();
        let solved = solve_complex_schwarz_columns(n, &entries, &columns, &layout, 1e-10).unwrap();
        assert!(solved.iterations > 0);
        for (a, b) in solved.columns.iter().zip(&direct) {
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
        let result = solve_complex_schwarz_columns(80, &entries, &columns, &layout, 1e-8);
        assert!(matches!(result, Err(SparseDirectError::Factorization(m)) if m.contains("cover")));
    }

    /// Stiffness scaled far above a weak shift, like curl-curl against k² on tiny cells:
    /// constant vectors are lost in single precision.
    #[test]
    fn a_block_that_single_precision_cannot_resolve_uses_double() {
        let n = 400;
        let matrix = |shift: f64| {
            let mut entries = Vec::new();
            for i in 0..n {
                let j = (i + 1) % n;
                for (row, column, real) in [(i, i, 1.0), (j, j, 1.0), (i, j, -1.0), (j, i, -1.0)] {
                    entries.push(ComplexEntry {
                        row,
                        column,
                        real,
                        imaginary: 0.0,
                    });
                }
                entries.push(ComplexEntry {
                    row: i,
                    column: i,
                    real: -shift,
                    imaginary: 0.0,
                });
            }
            complex_operator(n, &entries).unwrap()
        };
        let rows: Vec<usize> = (0..n).collect();
        let factor = |shift: f64| BlockFactor::new(&matrix(shift), &rows).unwrap();
        assert!(matches!(factor(0.7), BlockFactor::Single(_)));
        assert!(matches!(factor(1e-7), BlockFactor::Double(_)));
    }
}
