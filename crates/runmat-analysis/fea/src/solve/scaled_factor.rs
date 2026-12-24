//! Factorization of a complex-symmetric matrix scaled to a unit diagonal, in single or double
//! precision, with the symbolic analysis kept between matrices of one pattern.
use runmat_sparse_solvers::direct::multifrontal::{SymmetricAnalysis, SymmetricFactor};
use runmat_sparse_solvers::direct::FactorScalar;
use runmat_sparse_solvers::error::{SolverError, SolverResult};
use runmat_sparse_solvers::ordering::Ordering;
use runmat_sparse_solvers::{c32, c64, CsrRef};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};

/// Elimination order and front structure kept for later matrices with the same pattern, such
/// as the other frequencies of a sweep. The first factorization fills it. A matrix with an
/// entry outside the kept pattern gets an analysis of its own.
#[derive(Default)]
pub struct KeptAnalysis {
    slot: OnceLock<Arc<SymmetricAnalysis>>,
    /// Set when a preconditioner block needed double precision; later ones start with it.
    double: AtomicBool,
    runs: AtomicUsize,
}

impl KeptAnalysis {
    fn factor<T: FactorScalar>(&self, matrix: CsrRef<'_, T>) -> SolverResult<SymmetricFactor<T>> {
        let control = super::shared_sparse::control();
        if let Some(kept) = self.slot.get() {
            match SymmetricFactor::new(kept.clone(), matrix, control) {
                Err(SolverError::InvalidStructure(_) | SolverError::Dimension(_)) => {}
                result => return result,
            }
        }
        self.runs.fetch_add(1, AtomicOrdering::Relaxed);
        let analysis = Arc::new(SymmetricAnalysis::new(matrix, &Ordering::Auto, control)?);
        // Another thread may have filled the slot since; both analyses are valid.
        let _ = self.slot.set(analysis.clone());
        SymmetricFactor::new(analysis, matrix, control)
    }

    /// Bound of the bytes a factorization of `matrix` holds, known before any number is
    /// computed. Analyzes the pattern when none is kept.
    pub fn peak_bytes(
        &self,
        matrix: CsrRef<'_, c64>,
        precision: FactorPrecision,
    ) -> SolverResult<u64> {
        let analysis = match self.slot.get() {
            Some(kept) => kept.clone(),
            None => {
                self.runs.fetch_add(1, AtomicOrdering::Relaxed);
                let control = super::shared_sparse::control();
                let analysis = Arc::new(SymmetricAnalysis::new(matrix, &Ordering::Auto, control)?);
                let _ = self.slot.set(analysis.clone());
                analysis
            }
        };
        Ok(match precision {
            FactorPrecision::Mixed => peak_bytes::<c32>(&analysis, matrix),
            FactorPrecision::Double => peak_bytes::<c64>(&analysis, matrix),
        })
    }

    /// Analyses run so far.
    #[cfg(test)]
    pub fn runs(&self) -> usize {
        self.runs.load(AtomicOrdering::Relaxed)
    }
}

/// Precision of the factors of a direct solve. Refinement runs in double precision and to the
/// same residual in both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactorPrecision {
    /// Single precision when it is accurate enough to refine from.
    Mixed,
    Double,
}

/// Bytes of the factor, of the fronts alive beside it, and of the scaled matrix values.
fn peak_bytes<T>(analysis: &SymmetricAnalysis, matrix: CsrRef<'_, c64>) -> u64 {
    let entries = analysis.entries() + analysis.working_entries() + matrix.nnz() as u64;
    entries * std::mem::size_of::<T>() as u64
}

/// Factor of a complex-symmetric matrix scaled to a unit diagonal, in single or double
/// precision.
pub(super) struct ScaledFactor<T> {
    factor: SymmetricFactor<T>,
    scale: Vec<f64>,
}

impl<T: FactorScalar> ScaledFactor<T> {
    pub fn new(view: CsrRef<'_, c64>, kept: &KeptAnalysis) -> SolverResult<Self> {
        let scale: Vec<f64> = (0..view.nrows())
            .map(|row| {
                let diagonal = view.get(row, row).norm();
                let largest = || view.row(row).1.iter().map(|v| v.norm()).fold(0.0, f64::max);
                match if diagonal > 0.0 { diagonal } else { largest() } {
                    size if size > 0.0 => size.sqrt().recip(),
                    _ => 1.0,
                }
            })
            .collect();
        let mut values = Vec::with_capacity(view.nnz());
        for (row, s) in scale.iter().enumerate() {
            let (columns, entries) = view.row(row);
            values.extend(columns.iter().zip(entries).map(|(&column, a)| {
                let a = a * (s * scale[column]);
                T::from_parts(a.re, a.im)
            }));
        }
        let scaled = CsrRef::new_unchecked(
            view.nrows(),
            view.ncols(),
            view.row_ptr(),
            view.col_idx(),
            &values,
        );
        let factor = kept.factor(scaled)?;
        Ok(Self { factor, scale })
    }

    /// x with A x ≈ b. The right-hand side is normalized first, so that a small residual
    /// stays in the range of single precision.
    pub fn solve(&self, b: &[c64]) -> SolverResult<Vec<c64>> {
        let size = b
            .iter()
            .zip(&self.scale)
            .map(|(b, s)| (b * s).norm())
            .fold(0.0, f64::max);
        if size == 0.0 {
            return Ok(vec![c64::new(0.0, 0.0); b.len()]);
        }
        let mut packed: Vec<T> = b
            .iter()
            .zip(&self.scale)
            .map(|(b, s)| {
                let b = b * (s / size);
                T::from_parts(b.re, b.im)
            })
            .collect();
        self.factor.solve_in_place(&mut packed, 1)?;
        Ok(packed
            .iter()
            .zip(&self.scale)
            .map(|(x, s)| c64::new(x.re(), x.im()) * (s * size))
            .collect())
    }

    pub fn scale(&self) -> &[f64] {
        &self.scale
    }

    pub fn replaced_pivots(&self) -> usize {
        self.factor.replaced_pivots()
    }

    /// Bytes of the factor.
    pub fn bytes(&self) -> u64 {
        self.factor.bytes()
    }

    fn peak_bytes(&self, matrix: CsrRef<'_, c64>) -> u64 {
        peak_bytes::<T>(self.factor.analysis(), matrix)
    }

    /// Bytes the factorization may have held besides the factor.
    pub fn working_bytes(&self) -> u64 {
        self.factor.analysis().working_entries() * std::mem::size_of::<T>() as u64
    }
}

/// Largest relative error of a preconditioner block's solve in single precision before the
/// block is factored again in double precision.
const SINGLE_PRECISION_ERROR: f64 = 0.05;

/// Factorization in single precision where that is accurate enough, which halves its time and
/// memory, and in double precision otherwise. The curl-curl operator scales gradients by
/// (k h)² against everything else, so on cells far below the wavelength single precision
/// loses them.
pub(super) enum MixedFactor {
    Single(ScaledFactor<c32>),
    Double {
        factor: ScaledFactor<c64>,
        /// Replaced pivots of the single-precision factor that was computed first and
        /// discarded, if there was one.
        trial: Option<usize>,
    },
}

/// Numeric factorizations of one solve, over every factored matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FactorCounts {
    /// Factors used in single precision.
    pub single: usize,
    /// Factors used in double precision.
    pub double: usize,
    /// Single-precision factors found inaccurate, discarded and computed again in double
    /// precision.
    pub rejected: usize,
    /// Pivots too small to divide by that were replaced, in the factors used. A sign that a
    /// matrix is close to singular.
    pub replaced_pivots: usize,
    /// The same in the rejected factors.
    pub rejected_replaced_pivots: usize,
}

impl std::iter::Sum for FactorCounts {
    fn sum<I: Iterator<Item = Self>>(counts: I) -> Self {
        counts.fold(Self::default(), |a, b| Self {
            single: a.single + b.single,
            double: a.double + b.double,
            rejected: a.rejected + b.rejected,
            replaced_pivots: a.replaced_pivots + b.replaced_pivots,
            rejected_replaced_pivots: a.rejected_replaced_pivots + b.rejected_replaced_pivots,
        })
    }
}

impl MixedFactor {
    /// Factor to refine a solution from, in single precision unless that breaks down. Its
    /// quality is not judged here: refinement shows within two steps whether the factor is
    /// good enough, and neither replaced pivots nor a test solve predicted that. Installed
    /// antennas converged with a replaced pivot, and patches stalled with a test error no
    /// larger than that of others that converged. `again_in_double` replaces a factor that
    /// failed. Double precision runs only within `limit_bytes`.
    pub fn for_refinement(
        matrix: CsrRef<'_, c64>,
        kept: &KeptAnalysis,
        limit_bytes: u64,
    ) -> SolverResult<Self> {
        match ScaledFactor::<c32>::new(matrix, kept) {
            Ok(single) => Ok(Self::Single(single)),
            Err(SolverError::Breakdown(_)) => Self::in_double(matrix, kept, Some(0), limit_bytes),
            Err(error) => Err(error),
        }
    }

    /// Factor of a preconditioner block, which nothing corrects afterward: single precision
    /// has to solve a known system well. A later matrix of the same block starts with the
    /// precision an earlier one needed.
    pub fn for_preconditioner(matrix: CsrRef<'_, c64>, kept: &KeptAnalysis) -> SolverResult<Self> {
        let mut trial = None;
        if !kept.double.load(AtomicOrdering::Relaxed) {
            let single = ScaledFactor::<c32>::new(matrix, kept)?;
            if single.replaced_pivots() == 0
                && known_solution_error(matrix, &single)? < SINGLE_PRECISION_ERROR
            {
                return Ok(Self::Single(single));
            }
            trial = Some(single.replaced_pivots());
        }
        kept.double.store(true, AtomicOrdering::Relaxed);
        Self::in_double(matrix, kept, trial, u64::MAX)
    }

    /// Double precision without a trial in single precision.
    pub fn double(
        matrix: CsrRef<'_, c64>,
        kept: &KeptAnalysis,
        limit_bytes: u64,
    ) -> SolverResult<Self> {
        Self::in_double(matrix, kept, None, limit_bytes)
    }

    /// Replaces a single-precision factor that refinement could not work from. The next matrix
    /// of the pattern gets a trial of its own: single precision fails at low frequencies first.
    pub fn again_in_double(
        self,
        matrix: CsrRef<'_, c64>,
        kept: &KeptAnalysis,
        limit_bytes: u64,
    ) -> SolverResult<Self> {
        let trial = Some(self.counts().replaced_pivots);
        drop(self);
        Self::in_double(matrix, kept, trial, limit_bytes)
    }

    fn in_double(
        matrix: CsrRef<'_, c64>,
        kept: &KeptAnalysis,
        trial: Option<usize>,
        limit_bytes: u64,
    ) -> SolverResult<Self> {
        if limit_bytes < u64::MAX {
            let required = kept.peak_bytes(matrix, FactorPrecision::Double)?;
            if required > limit_bytes {
                return Err(SolverError::OverBudget {
                    required,
                    budget: limit_bytes,
                });
            }
        }
        ScaledFactor::new(matrix, kept).map(|factor| Self::Double { factor, trial })
    }

    pub fn is_double(&self) -> bool {
        matches!(self, Self::Double { .. })
    }

    pub fn counts(&self) -> FactorCounts {
        match self {
            Self::Single(factor) => FactorCounts {
                single: 1,
                replaced_pivots: factor.replaced_pivots(),
                ..FactorCounts::default()
            },
            Self::Double { factor, trial } => FactorCounts {
                single: 0,
                double: 1,
                rejected: usize::from(trial.is_some()),
                replaced_pivots: factor.replaced_pivots(),
                rejected_replaced_pivots: trial.unwrap_or(0),
            },
        }
    }

    pub fn bytes(&self) -> u64 {
        match self {
            Self::Single(factor) => factor.bytes(),
            Self::Double { factor, .. } => factor.bytes(),
        }
    }

    pub fn working_bytes(&self) -> u64 {
        match self {
            Self::Single(factor) => factor.working_bytes(),
            Self::Double { factor, .. } => factor.working_bytes(),
        }
    }

    /// See `KeptAnalysis::peak_bytes`.
    pub fn peak_bytes(&self, matrix: CsrRef<'_, c64>) -> u64 {
        match self {
            Self::Single(factor) => factor.peak_bytes(matrix),
            Self::Double { factor, .. } => factor.peak_bytes(matrix),
        }
    }

    /// See `ScaledFactor::solve`.
    pub fn solve(&self, b: &[c64]) -> SolverResult<Vec<c64>> {
        match self {
            Self::Single(factor) => factor.solve(b),
            Self::Double { factor, .. } => factor.solve(b),
        }
    }
}

/// ‖x − v‖/‖v‖ for the computed solution x of A x = A v, v a fixed vector with entries of
/// one size in the scaled unknowns. NaN counts as a failure in the caller's comparison.
fn known_solution_error(matrix: CsrRef<'_, c64>, factor: &ScaledFactor<c32>) -> SolverResult<f64> {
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
    let mut rhs = vec![c64::new(0.0, 0.0); exact.len()];
    matrix.spmv(&exact, &mut rhs);
    let solved = factor.solve(&rhs)?;
    let sum: f64 = solved
        .iter()
        .zip(&exact)
        .zip(factor.scale())
        .map(|((x, v), s)| ((x - v) / *s).norm_sqr())
        .sum();
    Ok((sum / exact.len() as f64).sqrt())
}

#[cfg(test)]
mod tests {
    use super::super::sparse_direct::{complex_operator, ComplexEntry};
    use super::*;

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
        let factor = |shift: f64| {
            let kept = KeptAnalysis::default();
            let factor = MixedFactor::for_preconditioner(matrix(shift).as_ref(), &kept).unwrap();
            // A later matrix starts with the precision the first one needed.
            assert_eq!(
                kept.double.load(AtomicOrdering::Relaxed),
                factor.is_double()
            );
            factor
        };
        let counts = |shift| {
            let FactorCounts {
                single,
                double,
                rejected,
                ..
            } = factor(shift).counts();
            (single, double, rejected)
        };
        assert_eq!(counts(0.7), (1, 0, 0));
        assert_eq!(counts(1e-7), (0, 1, 1));
    }
}
