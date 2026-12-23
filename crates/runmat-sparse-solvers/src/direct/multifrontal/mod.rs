//! Multifrontal factorization of symmetric indefinite matrices A = Aᵀ, real or complex.
//! For complex scalars A is complex symmetric, not Hermitian: nothing is conjugated.
//!
//! P A Pᵀ = L D Lᵀ, with D of 1×1 and 2×2 blocks. The ordering is fixed by the symbolic
//! analysis (Duff and Reid, ACM TOMS 9(3), 1983; Liu, SIAM Review 34(1), 1992). Pivots are
//! chosen by Bunch and Kaufman's test inside the diagonal blocks of a front, and a pivot
//! that is negligible against the whole matrix is replaced by a small one, as in Schenk and
//! Gärtner, ETNA 23, 2006. Solutions therefore need refinement or an outer iteration, and
//! the caller must check the residual.
//!
//! Independent branches of the elimination tree run side by side, and the large fronts near
//! the root split their updates into tiles. Each kernel call is serial, so no thread waits
//! at a barrier. Sums run in a fixed order: the factor does not depend on the thread count.
//!
//! The pivot order depends on the values, so this kernel has no reference operation count
//! and reserves no simulation work, like `FactorKind::BunchKaufman`.
mod front;
#[cfg(test)]
mod tests;
mod tree;

use self::front::NodeFactor;
use self::tree::Schedule;
use super::{FactorKind, FactorScalar, SymbolicInner};
use crate::csr::CsrRef;
use crate::direct::{DirectOptions, SymbolicFactorization};
use crate::error::{SolverError, SolverResult};
use crate::ordering::Permutation;
use crate::scalar::Scalar;
use crate::SolveControl;
use faer::sparse::linalg::cholesky::SymbolicCholeskyRaw;
use std::sync::{Arc, Mutex, OnceLock};

/// One supernode: the columns `start..end` and the rows below them.
struct Node {
    start: usize,
    end: usize,
    /// Rows of the factor below the diagonal block, ascending.
    pattern: Vec<usize>,
    /// Position of each `pattern` row in the parent's front.
    relative: Vec<usize>,
}

impl Node {
    fn pivots(&self) -> usize {
        self.end - self.start
    }
    fn front(&self) -> usize {
        self.pivots() + self.pattern.len()
    }
}

/// Elimination order and front structure of one sparsity pattern, reusable for every matrix
/// with that pattern.
pub struct SymmetricAnalysis {
    permutation: Permutation,
    nodes: Vec<Node>,
    schedule: Schedule,
    entries: u64,
    working: u64,
}

impl SymmetricAnalysis {
    /// Orders the matrix as `options.ordering` asks and finds the fronts.
    pub fn new<T: FactorScalar>(
        matrix: CsrRef<'_, T>,
        ordering: &crate::ordering::Ordering,
        control: SolveControl<'_>,
    ) -> SolverResult<Self> {
        let options = DirectOptions {
            ordering: ordering.clone(),
            ..DirectOptions::new(FactorKind::BunchKaufman)
        };
        let symbolic = SymbolicFactorization::analyze::<T>(matrix.into(), &options, control)?;
        let unsupported =
            || SolverError::Unsupported("the multifrontal factorization needs supernodes".into());
        let SymbolicInner::Cholesky(cholesky) = &symbolic.inner else {
            return Err(unsupported());
        };
        let SymbolicCholeskyRaw::Supernodal(supernodal) = cholesky.raw() else {
            return Err(unsupported());
        };
        let permutation = match cholesky.perm() {
            Some(perm) => Permutation::from_perm(perm.arrays().0.to_vec())?,
            None => Permutation::identity(matrix.nrows()),
        };
        let (begin, end) = (supernodal.supernode_begin(), supernodal.supernode_end());
        let mut node_of = vec![0; matrix.nrows()];
        for (s, (&first, &last)) in begin.iter().zip(end).enumerate() {
            node_of[first..last].fill(s);
        }
        let mut nodes: Vec<Node> = (0..supernodal.n_supernodes())
            .map(|s| Node {
                start: begin[s],
                end: end[s],
                pattern: supernodal.supernode(s).pattern().to_vec(),
                relative: Vec::new(),
            })
            .collect();
        let parents: Vec<Option<usize>> = nodes
            .iter()
            .map(|node| node.pattern.first().map(|&row| node_of[row]))
            .collect();
        for s in 0..nodes.len() {
            let Some(p) = parents[s] else { continue };
            let parent = &nodes[p];
            let relative = nodes[s]
                .pattern
                .iter()
                .map(|&row| {
                    if row < parent.end {
                        Some(row - parent.start)
                    } else {
                        let below = parent.pattern.binary_search(&row).ok()?;
                        Some(parent.pivots() + below)
                    }
                })
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| {
                    SolverError::InvalidStructure("a front is not contained in its parent".into())
                })?;
            nodes[s].relative = relative;
        }
        let work: Vec<f64> = nodes
            .iter()
            .map(|node| {
                let (k, f) = (node.pivots() as f64, node.front() as f64);
                k * f * f
            })
            .collect();
        // Entries of the updates that can be alive while a node or its subtree is factored.
        let update = |s: usize| (nodes[s].pattern.len() as u64).pow(2);
        let (mut below, mut children) = (vec![0_u64; nodes.len()], vec![0_u64; nodes.len()]);
        let mut working = 0;
        for (s, parent) in parents.iter().enumerate() {
            let peak = below[s].max(children[s] + update(s));
            match *parent {
                Some(p) => {
                    below[p] += peak;
                    children[p] += update(s);
                }
                None => working += peak,
            }
        }
        Ok(Self {
            working,
            permutation,
            schedule: Schedule::new(&parents, &work),
            entries: nodes.iter().map(|n| (n.pivots() * n.front()) as u64).sum(),
            nodes,
        })
    }

    pub fn dimension(&self) -> usize {
        self.permutation.len()
    }

    /// Entries of the factor.
    pub fn entries(&self) -> u64 {
        self.entries
    }

    /// Largest number of entries the factorization can hold besides the factor, for any
    /// thread count and order of the branches.
    pub fn working_entries(&self) -> u64 {
        self.working
    }
}

/// Factor of one symmetric matrix.
pub struct SymmetricFactor<T> {
    analysis: Arc<SymmetricAnalysis>,
    nodes: Vec<NodeFactor<T>>,
    replaced_pivots: usize,
}

fn failed_task() -> SolverError {
    SolverError::Breakdown("a front was not computed".into())
}

impl<T: FactorScalar> SymmetricFactor<T> {
    /// Factors `matrix`, whose pattern must be the analyzed one. Only the entries on one
    /// side of the permuted diagonal are read.
    pub fn new(
        analysis: Arc<SymmetricAnalysis>,
        matrix: CsrRef<'_, T>,
        control: SolveControl<'_>,
    ) -> SolverResult<Self> {
        if matrix.nrows() != analysis.dimension() || matrix.ncols() != analysis.dimension() {
            return Err(SolverError::Dimension("matrix and analysis differ".into()));
        }
        control.check()?;
        let largest = matrix
            .values()
            .iter()
            .fold(0.0_f64, |m, v| m.max(Scalar::abs(*v)));
        if !largest.is_finite() {
            return Err(SolverError::Breakdown("non-finite matrix entry".into()));
        }
        let floor = 100.0 * T::EPSILON * largest.max(f64::MIN_POSITIVE);
        let count = analysis.nodes.len();
        let updates: Vec<Mutex<Option<Vec<T>>>> = (0..count).map(|_| Mutex::new(None)).collect();
        let factors: Vec<OnceLock<SolverResult<NodeFactor<T>>>> =
            (0..count).map(|_| OnceLock::new()).collect();
        analysis.schedule.upward(|s, children, parallel| {
            let children = children.iter().filter_map(|&c| {
                let update = updates[c].lock().ok()?.take()?;
                Some((&analysis.nodes[c].relative[..], update))
            });
            let result = front::factor(
                &analysis.nodes[s],
                &analysis.permutation,
                matrix,
                children,
                floor,
                parallel,
            );
            let stored = match result {
                Ok((factor, update)) => {
                    if let Ok(mut slot) = updates[s].lock() {
                        *slot = Some(update);
                    }
                    Ok(factor)
                }
                Err(error) => Err(error),
            };
            // Each node runs once, so its slot is empty.
            let _ = factors[s].set(stored);
        });
        control.check()?;
        let nodes = factors
            .into_iter()
            .map(|slot| slot.into_inner().unwrap_or_else(|| Err(failed_task())))
            .collect::<SolverResult<Vec<_>>>()?;
        Ok(Self {
            replaced_pivots: nodes.iter().map(|n| n.replaced).sum(),
            analysis,
            nodes,
        })
    }

    pub fn dimension(&self) -> usize {
        self.analysis.dimension()
    }

    /// Negligible pivots replaced during the factorization.
    pub fn replaced_pivots(&self) -> usize {
        self.replaced_pivots
    }

    pub fn analysis(&self) -> &SymmetricAnalysis {
        &self.analysis
    }

    /// Bytes of the numeric factor.
    pub fn bytes(&self) -> u64 {
        self.analysis.entries * std::mem::size_of::<T>() as u64
    }

    /// Solves A X = B in place for `k` column-major right-hand sides.
    pub fn solve_in_place(&self, rhs: &mut [T], k: usize) -> SolverResult<()> {
        let n = self.dimension();
        if rhs.len() != n * k {
            return Err(SolverError::Dimension(format!(
                "rhs has {} entries, expected {}",
                rhs.len(),
                n * k
            )));
        }
        if rhs.is_empty() {
            return Ok(());
        }
        let nodes = &self.analysis.nodes;
        let order = &self.analysis.permutation.perm;
        let count = nodes.len();
        let input = &*rhs;
        // Forward: each node keeps its pivots and hands the rest of its front to its parent.
        let carried: Vec<Mutex<Option<Vec<T>>>> = (0..count).map(|_| Mutex::new(None)).collect();
        let pivots: Vec<Mutex<Option<Vec<T>>>> = (0..count).map(|_| Mutex::new(None)).collect();
        self.analysis.schedule.upward(|s, children, _| {
            let node = &nodes[s];
            let (own, front) = (node.pivots(), node.front());
            let mut local = vec![<T as Scalar>::zero(); front * k];
            for column in 0..k {
                let target = &mut local[column * front..][..own];
                for (value, &old) in target.iter_mut().zip(&order[node.start..node.end]) {
                    *value = input[column * n + old];
                }
            }
            for &c in children {
                let Some(part) = carried[c].lock().ok().and_then(|mut slot| slot.take()) else {
                    continue;
                };
                let relative = &nodes[c].relative;
                for (column, part) in part.chunks_exact(relative.len().max(1)).enumerate() {
                    for (&row, &value) in relative.iter().zip(part) {
                        local[column * front + row] += value;
                    }
                }
            }
            let below = self.nodes[s].forward(&mut local, k);
            local.truncate(own * k);
            if let (Ok(mut own), Ok(mut up)) = (pivots[s].lock(), carried[s].lock()) {
                *own = Some(local);
                *up = Some(below);
            }
        });
        // Backward: each node reads its lower rows from its parent's front.
        let solved: Vec<OnceLock<Vec<T>>> = (0..count).map(|_| OnceLock::new()).collect();
        self.analysis.schedule.downward(|s, parent| {
            let node = &nodes[s];
            let below = node.pattern.len();
            let mut lower = vec![<T as Scalar>::zero(); below * k];
            if let Some(values) = parent.and_then(|p| solved[p].get()) {
                let stride = values.len() / k;
                for (column, lower) in lower.chunks_exact_mut(below.max(1)).enumerate() {
                    for (value, &row) in lower.iter_mut().zip(&node.relative) {
                        *value = values[column * stride + row];
                    }
                }
            }
            let own = pivots[s].lock().ok().and_then(|mut slot| slot.take());
            let _ = solved[s].set(self.nodes[s].backward(own.unwrap_or_default(), &lower, k));
        });
        for (node, slot) in nodes.iter().zip(solved) {
            let values = slot.into_inner().ok_or_else(failed_task)?;
            let front = node.front();
            for column in 0..k {
                for (value, &old) in values[column * front..]
                    .iter()
                    .zip(&order[node.start..node.end])
                {
                    rhs[column * n + old] = *value;
                }
            }
        }
        Ok(())
    }
}
