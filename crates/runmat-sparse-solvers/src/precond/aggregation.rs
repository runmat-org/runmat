//! Aggregation multigrid for non-symmetric operators (convection–diffusion, linearized
//! momentum).
//!
//! Each level smooths with restricted additive Schwarz over size-fixed subdomains, each
//! subdomain by its own incomplete factorization ([`SchwarzLocal`]), and corrects on a coarse
//! level built by pairwise aggregation with a piecewise-constant prolongation `P` and the
//! Galerkin operator `Pᵀ A P`. The coarsest level is factored directly.
//!
//! Smoothed-aggregation AMG with a Chebyshev smoother ([`super::Amg`]) suits symmetric
//! positive definite operators; on a convection-dominated block its smoother amplifies the
//! error of the complex spectrum and its smoothed prolongator spreads upwind couplings in both
//! directions. Here the smoother is an incomplete factorization, which follows the flow, and
//! the prolongation is unsmoothed, which keeps the coarse operators M-matrix-like. One-level
//! Schwarz needs more Krylov iterations as the subdomain count grows; the coarse correction
//! carries the global modes between subdomains, so the iteration count stays nearly flat in
//! the problem size.
//!
//! Every choice depends on the matrix alone (subdomain sizes are fixed in rows, aggregation
//! runs in index order, and every sum runs in a fixed order), so the preconditioner and the
//! Krylov iterates are bitwise identical for every thread count.

mod pairing;
#[cfg(test)]
mod tests;

use self::pairing::{Pairing, OUTSIDE};
use super::ilu::IlutOptions;
use super::schwarz::{AdditiveSchwarz, SchwarzLocal, SchwarzOptions};
use crate::control::SolveControl;
use crate::csr::{ComponentPattern, CsrMatrix, CsrRef};
use crate::direct::{DirectOptions, DirectSolver, FactorKind};
use crate::error::{SolverError, SolverResult};
use crate::operator::Preconditioner;
use crate::par;
use runmat_simulation_usage::UsageCategory;

/// Visits of the next coarser level per cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultigridCycle {
    /// One coarse visit per level.
    V,
    /// Two coarse visits per level (the second corrects the first). With aggregates of about
    /// four nodes the work stays within twice a V-cycle, and the convergence of unsmoothed
    /// aggregation no longer degrades with the level count.
    W,
}

/// Controls of an [`AggregationMultigrid`].
#[derive(Clone, Debug, PartialEq)]
pub struct AggregationOptions {
    /// Unknowns per node, stored component-major (rows `k·n .. (k+1)·n` are component `k`).
    /// All components of a node share its aggregate.
    pub components: usize,
    /// A node pairs only with neighbours whose symmetrized negative coupling is at least this
    /// fraction of its strongest one.
    pub strength: f64,
    /// Pairwise matching passes per level: aggregates of up to `2^passes` nodes.
    pub pairwise_passes: usize,
    /// Nodes whose rows have a diagonal at least this multiple of their off-diagonal sum stay
    /// out of the coarse space; smoothing resolves them.
    pub dominance: f64,
    /// A level with at most this many rows is factored directly.
    pub coarse_rows: usize,
    /// Largest level count, the direct level included.
    pub max_levels: usize,
    pub cycle: MultigridCycle,
    /// Subdomain solver of every level's smoother.
    pub smoother: SchwarzLocal,
    /// Rows per smoother subdomain: the subdomain count of a level is its rows over this,
    /// rounded up.
    pub subdomain_rows: usize,
    /// Rows per smoother subdomain on the coarse levels (every level below the finest);
    /// `None` takes `subdomain_rows`. A W-cycle visits level `l` up to `2^l` times, so the
    /// coarse levels' smoothing costs about as much as the finest level's, and a coarse
    /// level smaller than `subdomain_rows` would otherwise be one serial subdomain.
    pub coarse_subdomain_rows: Option<usize>,
    /// Graph layers of smoother subdomain overlap.
    pub overlap: usize,
}

impl Default for AggregationOptions {
    fn default() -> Self {
        Self {
            components: 1,
            strength: 0.25,
            pairwise_passes: 2,
            dominance: 5.0,
            coarse_rows: 2048,
            max_levels: 16,
            cycle: MultigridCycle::W,
            smoother: SchwarzLocal::Ilut(IlutOptions {
                drop_tolerance: 1e-2,
                fill: 5,
            }),
            subdomain_rows: 16_384,
            coarse_subdomain_rows: None,
            overlap: 1,
        }
    }
}

/// Sizes of a built hierarchy.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AggregationStatistics {
    pub level_rows: Vec<usize>,
    pub level_nnz: Vec<usize>,
    /// Stored entries over all levels relative to the finest.
    pub operator_complexity: f64,
    /// Rows over all smoother subdomains of each level, overlap included (the coarsest level
    /// counts zero when it is factored directly).
    pub smoother_rows: Vec<usize>,
}

struct Level {
    /// The level's operator; `None` on the finest level, which borrows the caller's matrix.
    matrix: Option<CsrMatrix<f64>>,
    smoother: AdditiveSchwarz<f64>,
    /// Coarse unknown of every row (`OUTSIDE` when the row has none).
    map: Vec<usize>,
    /// Rows of every coarse unknown, as offsets into `member_rows`.
    member_offsets: Vec<usize>,
    member_rows: Vec<usize>,
}

enum Coarsest {
    Direct(DirectSolver<f64>),
    /// Coarsening stalled above the direct size: the level is smoothed instead.
    Smoothed(AdditiveSchwarz<f64>),
}

/// Aggregation multigrid preconditioner of a non-symmetric operator (see the module notes).
/// It borrows the finest operator and owns the coarse ones.
pub struct AggregationMultigrid<'a> {
    fine: CsrRef<'a, f64>,
    /// The finest operator's shared node pattern, when it has one (vector operators).
    fine_pattern: Option<ComponentPattern>,
    levels: Vec<Level>,
    coarsest: Coarsest,
    cycle: MultigridCycle,
    statistics: AggregationStatistics,
}

fn smoother(
    matrix: CsrRef<'_, f64>,
    finest: bool,
    options: &AggregationOptions,
    control: SolveControl<'_>,
) -> SolverResult<AdditiveSchwarz<f64>> {
    let rows = match options.coarse_subdomain_rows {
        Some(coarse) if !finest => coarse,
        _ => options.subdomain_rows,
    };
    AdditiveSchwarz::with_local(
        matrix,
        &SchwarzOptions {
            subdomains: matrix.nrows().div_ceil(rows.max(1)).max(1),
            overlap: options.overlap,
            restricted: true,
            components: options.components,
            ..SchwarzOptions::default()
        },
        &options.smoother,
        control,
    )
}

fn direct(matrix: CsrRef<'_, f64>, control: SolveControl<'_>) -> SolverResult<Coarsest> {
    Ok(Coarsest::Direct(DirectSolver::new(
        matrix.into(),
        DirectOptions::new(FactorKind::Lu),
        control,
    )?))
}

impl<'a> AggregationMultigrid<'a> {
    pub fn new(
        matrix: CsrRef<'a, f64>,
        options: &AggregationOptions,
        control: SolveControl<'_>,
    ) -> SolverResult<Self> {
        if options.components == 0 || !matrix.nrows().is_multiple_of(options.components) {
            return Err(SolverError::Dimension(
                "aggregation multigrid rows are not whole nodes".into(),
            ));
        }
        let pairing = Pairing {
            strength: options.strength,
            passes: options.pairwise_passes,
            dominance: options.dominance,
        };
        let mut levels = Vec::new();
        // The level being built: `None` is the borrowed finest operator.
        let mut current: Option<CsrMatrix<f64>> = None;
        let coarsest = loop {
            control.check()?;
            let a = current.as_ref().map_or(matrix, CsrMatrix::as_ref);
            let rows = a.nrows();
            if rows <= options.coarse_rows || levels.len() + 1 >= options.max_levels {
                break if rows <= options.coarse_rows.max(1) * 4 {
                    direct(a, control)?
                } else {
                    Coarsest::Smoothed(smoother(a, levels.is_empty(), options, control)?)
                };
            }
            let (of_node, count) = super::usage::measured(
                UsageCategory::Factorization,
                super::usage::count(a.nnz(), 4)?,
                || pairing::aggregate_nodes(a, options.components, pairing),
            )?;
            let coarse = count * options.components;
            // Coarsening by less than 5/4 per level would build many levels for little gain.
            if coarse == 0 || 5 * coarse > 4 * rows {
                break if rows <= options.coarse_rows.max(1) * 4 {
                    direct(a, control)?
                } else {
                    Coarsest::Smoothed(smoother(a, levels.is_empty(), options, control)?)
                };
            }
            let map = pairing::row_map(&of_node, count, options.components);
            let next = super::usage::measured(
                UsageCategory::Factorization,
                super::usage::count(a.nnz(), 2)?,
                || pairing::galerkin(a, &map, coarse),
            )?;
            let (member_offsets, member_rows) = pairing::members(&map, coarse);
            let level_smoother = smoother(a, levels.is_empty(), options, control)?;
            levels.push(Level {
                matrix: current.replace(next),
                smoother: level_smoother,
                map,
                member_offsets,
                member_rows,
            });
        };
        let size = |m: &Option<CsrMatrix<f64>>| {
            m.as_ref()
                .map_or((matrix.nrows(), matrix.nnz()), |m| (m.nrows(), m.nnz()))
        };
        let (mut level_rows, mut level_nnz): (Vec<usize>, Vec<usize>) =
            levels.iter().map(|l| size(&l.matrix)).unzip();
        let (rows, nnz) = size(&current);
        level_rows.push(rows);
        level_nnz.push(nnz);
        let mut smoother_rows: Vec<usize> = levels
            .iter()
            .map(|l| l.smoother.overlapped_rows())
            .collect();
        smoother_rows.push(match &coarsest {
            Coarsest::Smoothed(s) => s.overlapped_rows(),
            Coarsest::Direct(_) => 0,
        });
        let statistics = AggregationStatistics {
            operator_complexity: level_nnz.iter().sum::<usize>() as f64
                / level_nnz[0].max(1) as f64,
            level_rows,
            level_nnz,
            smoother_rows,
        };
        Ok(Self {
            fine: matrix,
            fine_pattern: ComponentPattern::detect(matrix, options.components),
            levels,
            coarsest,
            cycle: options.cycle,
            statistics,
        })
    }

    pub fn statistics(&self) -> &AggregationStatistics {
        &self.statistics
    }

    fn solve_coarsest(&self, r: &[f64], z: &mut [f64]) -> SolverResult<()> {
        match &self.coarsest {
            Coarsest::Direct(solver) => {
                z.copy_from_slice(r);
                solver.solve_in_place(z, 1)
            }
            Coarsest::Smoothed(smoother) => smoother.apply(r, z),
        }
    }

    fn operator(&self, level: usize) -> CsrRef<'_, f64> {
        self.levels[level]
            .matrix
            .as_ref()
            .map_or(self.fine, CsrMatrix::as_ref)
    }

    /// `r − A z` on one level, in the product's row tasks (`(-1)·Σ + 1·r` is bitwise
    /// `r − Σ`). The finest level of a vector operator reads its shared node pattern.
    fn residual(&self, level: usize, r: &[f64], z: &[f64]) -> SolverResult<Vec<f64>> {
        let matrix = self.operator(level);
        let mut action = r.to_vec();
        super::usage::measured(
            UsageCategory::Solve,
            super::usage::count(matrix.nnz(), 2)?,
            || {
                match (&self.fine_pattern, level) {
                    (Some(pattern), 0) => pattern.view(matrix).defect(z, r, &mut action),
                    _ => matrix.spmv_scaled(-1.0, z, 1.0, &mut action),
                }
                Ok(())
            },
        )?;
        Ok(action)
    }

    fn cycle(&self, level: usize, r: &[f64], z: &mut [f64]) -> SolverResult<()> {
        let Some(this) = self.levels.get(level) else {
            return self.solve_coarsest(r, z);
        };
        // Pre-smoothing from a zero guess.
        this.smoother.apply(r, z)?;
        let residual = self.residual(level, r, z)?;
        let coarse = this.member_offsets.len() - 1;
        let restrict = |fine: &[f64]| -> SolverResult<Vec<f64>> {
            super::usage::measured(
                UsageCategory::Solve,
                super::usage::count(this.member_rows.len(), 1)?,
                || {
                    Ok(par::map_range(coarse, 1024, |c| {
                        this.member_rows[this.member_offsets[c]..this.member_offsets[c + 1]]
                            .iter()
                            .map(|&i| fine[i])
                            .sum::<f64>()
                    }))
                },
            )
        };
        let coarse_rhs = restrict(&residual)?;
        let mut correction = vec![0.0; coarse];
        self.cycle(level + 1, &coarse_rhs, &mut correction)?;
        if self.cycle == MultigridCycle::W && level + 1 < self.levels.len() {
            let coarse_residual =
                self.residual(level + 1, &coarse_rhs, &correction)?;
            let mut second = vec![0.0; coarse];
            self.cycle(level + 1, &coarse_residual, &mut second)?;
            par::axpy(1.0, &second, &mut correction);
        }
        // Prolongation: every row adds its aggregate's correction.
        super::usage::measured(
            UsageCategory::Solve,
            super::usage::count(this.member_rows.len(), 1)?,
            || {
                par::for_each_chunk_mut(z, |start, chunk| {
                    for (z, &c) in chunk.iter_mut().zip(&this.map[start..]) {
                        if c != OUTSIDE {
                            *z += correction[c];
                        }
                    }
                });
                Ok(())
            },
        )?;
        // Post-smoothing of the corrected residual.
        let residual = self.residual(level, r, z)?;
        let mut update = vec![0.0; r.len()];
        this.smoother.apply(&residual, &mut update)?;
        par::for_each_chunk_mut(z, |start, chunk| {
            for (z, u) in chunk.iter_mut().zip(&update[start..]) {
                *z += u;
            }
        });
        Ok(())
    }
}

impl Preconditioner<f64> for AggregationMultigrid<'_> {
    fn apply(&self, r: &[f64], z: &mut [f64]) -> SolverResult<()> {
        let rows = self.statistics.level_rows[0];
        if r.len() != rows || z.len() != rows {
            return Err(SolverError::Dimension(
                "aggregation multigrid extents".into(),
            ));
        }
        self.cycle(0, r, z)
    }
    fn label(&self) -> &'static str {
        "aggregation_multigrid"
    }
    fn is_symmetric_positive_definite(&self) -> bool {
        false
    }
}
