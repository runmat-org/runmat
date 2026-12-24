//! Resource envelopes for coercivity proofs by explicit-scratch sparse Cholesky.
//!
//! The proof and the direct solve are one factorization from the shared solver layer
//! (`runmat-sparse-solvers`): nested-dissection ordering and an exact symbolic analysis give the
//! factor size and work before any numeric allocation.

use runmat_sparse_solvers::{
    control::SolveControl,
    csr::CsrRef,
    direct::{
        symmetric_ordering, DirectOptions, DirectWorkspacePolicy, FactorEstimate, FactorKind,
        SymbolicFactorization,
    },
    ordering::Ordering,
};

use crate::algebra::SparsePattern;

use super::CoercivityError;

/// Headroom (numerator/denominator) between the planned support pattern and the exact
/// numerical pattern the proof factors. The ordering is recomputed on the numerical support,
/// which may differ from the planned superset; nested dissection fill is stable to within a few
/// percent under such changes, and the 25% margin is checked against every certificate.
const HEADROOM_NUMERATOR: u64 = 5;
const HEADROOM_DENOMINATOR: u64 = 4;

fn with_headroom(value: u64) -> Option<u64> {
    value
        .checked_mul(HEADROOM_NUMERATOR)
        .map(|value| value / HEADROOM_DENOMINATOR)
}

/// The elimination order of a sparse Cholesky factorization, computed on a support pattern.
///
/// Work admission is estimated with this order. A numeric operator holds a subset of the support
/// it was planned on, because assembly drops entries that are exactly zero. Factored in the same
/// order it can't need more entries or operations than the support does. An order computed
/// afresh on the numeric operator has no such bound: dropped entries change which unknowns
/// share a row pattern, and with that the ordering.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct EliminationOrder {
    order: std::sync::Arc<Vec<usize>>,
    /// The planned support; an operator with an entry outside it is refused.
    support: SparsePattern,
}

impl EliminationOrder {
    pub(crate) fn derive(support: &SparsePattern) -> Result<Self, CoercivityError> {
        if support.rows() == 0 || support.columns() != support.rows() {
            return Err(CoercivityError::IncompatibleOperator);
        }
        let (offsets, columns) = index_words(support)?;
        // The ordering reads the pattern only.
        let values = vec![0.0_f64; columns.len()];
        let matrix = CsrRef::try_new(support.rows(), support.rows(), &offsets, &columns, &values)
            .map_err(|_| CoercivityError::SymbolicOrdering)?;
        let order = symmetric_ordering(matrix.into(), &Ordering::default())
            .map_err(|_| CoercivityError::SymbolicOrdering)?;
        Ok(Self {
            order: std::sync::Arc::new(order.perm),
            support: support.clone(),
        })
    }

    /// The planned order, for an operator whose every entry lies in the planned support.
    pub(super) fn ordering_for(
        &self,
        pattern: &SparsePattern,
    ) -> Result<Ordering, CoercivityError> {
        if pattern.rows() != self.support.rows() || pattern.columns() != self.support.columns() {
            return Err(CoercivityError::IncompatibleOperator);
        }
        for row in 0..pattern.rows() {
            // Both rows hold strictly increasing columns.
            let mut planned = self.support.row_range(row);
            for entry in pattern.row_range(row) {
                let column = pattern.column(entry);
                if !planned.any(|candidate| self.support.column(candidate) == column) {
                    return Err(CoercivityError::OutsidePlannedSupport { row, column });
                }
            }
        }
        Ok(Ordering::Custom(self.order.as_ref().clone()))
    }
}

/// Bounds the work of a sparse Cholesky proof on any numerical support of `pattern`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CoercivityWorkEnvelope {
    dimension: u64,
    factor_nonzero_limit: u64,
    update_limit: u64,
    resident_bytes_limit: u64,
    /// Resident peak and floating point work of a sparse Cholesky factorization of the pattern
    /// (with headroom).
    factor_resident_limit: u64,
    factor_flop_limit: u64,
    /// Graph-count budgets of the anchored local-energy proof (independent of factorization).
    energy_operation_limit: u64,
    energy_resident_limit: u64,
    /// Entries of the symmetrized pattern, `2 |E| + n`.
    entries: u64,
}

/// Local-energy proof budgets from the undirected graph size: work ≤ 1024 (n + |E|) + n and
/// storage ≤ 192 B · (16 (n + |E|) + n) + 256 B · n.
fn energy_limits(dimension: u64, edges: u64) -> Option<(u64, u64)> {
    let input = dimension.checked_add(edges)?;
    let operations = input.checked_mul(1024)?.checked_add(dimension)?;
    let entries = input.checked_mul(16)?.checked_add(dimension)?;
    let resident = entries
        .checked_mul(192)?
        .checked_add(dimension.checked_mul(256)?)?;
    Some((operations, resident))
}

impl CoercivityWorkEnvelope {
    pub(crate) fn derive(pattern: &SparsePattern) -> Result<Self, CoercivityError> {
        let dimension = pattern.rows();
        if dimension == 0 || pattern.columns() != dimension {
            return Err(CoercivityError::IncompatibleOperator);
        }
        let estimate = analyze(pattern)?;
        Self::from_estimate(&estimate, undirected_edge_count(pattern))
    }

    pub(super) fn from_estimate(
        estimate: &FactorEstimate,
        edges: u64,
    ) -> Result<Self, CoercivityError> {
        let dimension =
            u64::try_from(estimate.dimension).map_err(|_| CoercivityError::WorkOverflow)?;
        let (energy_operation_limit, energy_resident_limit) =
            energy_limits(dimension, edges).ok_or(CoercivityError::WorkOverflow)?;
        let entries = edges
            .checked_mul(2)
            .and_then(|entries| entries.checked_add(dimension))
            .ok_or(CoercivityError::WorkOverflow)?;
        entries
            .checked_mul(crate::algebra::anchored_energy::ENTRY_RESIDENT_BYTES)
            .ok_or(CoercivityError::WorkOverflow)?;
        Ok(Self {
            energy_operation_limit,
            energy_resident_limit,
            entries,
            dimension,
            factor_nonzero_limit: with_headroom(estimate.factor_entries)
                .ok_or(CoercivityError::WorkOverflow)?,
            // Either proof method may run: the limits cover the Cholesky factorization and the
            // anchored local-energy proof.
            update_limit: with_headroom(flop_count(estimate))
                .ok_or(CoercivityError::WorkOverflow)?
                .max(energy_operation_limit),
            resident_bytes_limit: with_headroom(estimate.peak_bytes())
                .ok_or(CoercivityError::WorkOverflow)?
                .max(energy_resident_limit),
            factor_resident_limit: with_headroom(estimate.peak_bytes())
                .ok_or(CoercivityError::WorkOverflow)?,
            factor_flop_limit: with_headroom(flop_count(estimate))
                .ok_or(CoercivityError::WorkOverflow)?,
        })
    }

    pub(crate) fn dimension(self) -> u64 {
        self.dimension
    }
    pub(crate) fn factor_nonzero_limit(self) -> u64 {
        self.factor_nonzero_limit
    }
    pub(crate) fn update_limit(self) -> u64 {
        self.update_limit
    }
    pub(crate) fn resident_bytes_limit(self) -> u64 {
        self.resident_bytes_limit
    }
    pub(crate) fn factor_resident_limit(self) -> u64 {
        self.factor_resident_limit
    }
    pub(crate) fn factor_flop_limit(self) -> u64 {
        self.factor_flop_limit
    }
    pub(crate) fn energy_operation_limit(self) -> u64 {
        self.energy_operation_limit
    }
    pub(crate) fn energy_resident_limit(self) -> u64 {
        self.energy_resident_limit
    }
    /// Entries of the symmetrized pattern, `2 |E| + n` (both triangles and the diagonal): an
    /// upper bound on the stored entries of the pattern.
    pub(crate) fn entry_count(self) -> u64 {
        self.entries
    }
    /// One outward interval per stored entry: the operator-sized storage of the anchored
    /// local-energy proof (the derivation checked this product).
    pub(crate) fn energy_entry_resident_bytes(self) -> u64 {
        self.entries * crate::algebra::anchored_energy::ENTRY_RESIDENT_BYTES
    }
}

/// Distinct unordered off-diagonal pairs `{row, column}` of a square pattern. Rows hold strictly
/// increasing columns, so a lower entry is a new pair only when its mirror is absent; counting
/// in place avoids materializing an edge set the size of the operator.
fn undirected_edge_count(pattern: &SparsePattern) -> u64 {
    let mut edges = 0_u64;
    for row in 0..pattern.rows() {
        for entry in pattern.row_range(row) {
            let column = pattern.column(entry);
            let counted = match column.cmp(&row) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Equal => false,
                std::cmp::Ordering::Less => !row_contains(pattern, column, row),
            };
            edges += u64::from(counted);
        }
    }
    edges
}

fn row_contains(pattern: &SparsePattern, row: usize, column: usize) -> bool {
    let range = pattern.row_range(row);
    let (mut low, mut high) = (range.start, range.end);
    while low < high {
        let middle = low + (high - low) / 2;
        match pattern.column(middle).cmp(&column) {
            std::cmp::Ordering::Less => low = middle + 1,
            std::cmp::Ordering::Greater => high = middle,
            std::cmp::Ordering::Equal => return true,
        }
    }
    false
}

/// Floating point operations of the numeric factorization, rounded up.
pub(super) fn flop_count(estimate: &FactorEstimate) -> u64 {
    if estimate.flops.is_finite() && estimate.flops > 0.0 {
        estimate.flops.ceil().min(u64::MAX as f64) as u64
    } else {
        0
    }
}

fn index_words(pattern: &SparsePattern) -> Result<(Vec<usize>, Vec<usize>), CoercivityError> {
    // Exact-length copies: a fallible collect cannot size its vector up front.
    let words = |values: &[u64]| {
        let mut words = Vec::with_capacity(values.len());
        for &value in values {
            words.push(usize::try_from(value).map_err(|_| CoercivityError::WorkOverflow)?);
        }
        Ok::<_, CoercivityError>(words)
    };
    Ok((
        words(pattern.row_offsets())?,
        words(pattern.column_indices())?,
    ))
}

/// Symbolic Cholesky analysis of a pattern (values are not needed).
pub(super) fn analyze(pattern: &SparsePattern) -> Result<FactorEstimate, CoercivityError> {
    let (offsets, columns) = index_words(pattern)?;
    // The counts-only analysis reports the same estimate without building the factor's
    // structure, so admitting a factor that may never run costs O(n + nnz).
    SymbolicFactorization::estimate_pattern::<f64>(
        pattern.rows(),
        &offsets,
        &columns,
        &DirectOptions {
            workspace: DirectWorkspacePolicy::CallerOwned,
            ..DirectOptions::new(FactorKind::Cholesky)
        },
        SolveControl::NONE,
    )
    .map_err(|_| CoercivityError::SymbolicOrdering)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undirected_edges_count_each_unordered_pair_once() {
        // Rows: 0 -> {0, 2, 3}, 1 -> {0, 1}, 2 -> {0, 2}, 3 -> {1}; pairs {0,2} and {0,3} upper,
        // {0,1} only lower, {0,2} mirrored, {1,3} only lower: four distinct pairs.
        let pattern =
            SparsePattern::try_new(4, 4, vec![0, 3, 5, 7, 8], vec![0, 2, 3, 0, 1, 0, 2, 1])
                .unwrap();
        let mut reference = std::collections::BTreeSet::new();
        for row in 0..pattern.rows() {
            for entry in pattern.row_range(row) {
                let column = pattern.column(entry);
                if row != column {
                    reference.insert((row.min(column), row.max(column)));
                }
            }
        }
        assert_eq!(reference.len(), 4);
        assert_eq!(undirected_edge_count(&pattern), reference.len() as u64);
    }

    #[test]
    fn envelope_quotes_exact_symbolic_counts_with_headroom() {
        // 8 × 8 grid Laplacian pattern.
        const WIDTH: usize = 8;
        let n = WIDTH * WIDTH;
        let mut offsets = vec![0u64];
        let mut columns = Vec::new();
        for row in 0..n {
            let (x, y) = (row % WIDTH, row / WIDTH);
            let mut neighbors = vec![row];
            if x > 0 {
                neighbors.push(row - 1);
            }
            if x + 1 < WIDTH {
                neighbors.push(row + 1);
            }
            if y > 0 {
                neighbors.push(row - WIDTH);
            }
            if y + 1 < WIDTH {
                neighbors.push(row + WIDTH);
            }
            neighbors.sort_unstable();
            columns.extend(neighbors.into_iter().map(|c| c as u64));
            offsets.push(columns.len() as u64);
        }
        let pattern = SparsePattern::try_new(n as u64, n as u64, offsets, columns).unwrap();
        let estimate = analyze(&pattern).unwrap();
        let envelope = CoercivityWorkEnvelope::derive(&pattern).unwrap();
        assert_eq!(envelope.dimension(), n as u64);
        assert!(envelope.factor_nonzero_limit() >= estimate.factor_entries);
        assert!(estimate.factor_entries as usize >= n);
        assert!(envelope.resident_bytes_limit() >= estimate.peak_bytes());
    }
}
