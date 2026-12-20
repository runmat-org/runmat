//! Pairwise aggregation of a component-major matrix and the Galerkin product of its
//! piecewise-constant prolongation.
//!
//! A matrix with `components` unknowns per node stores component `k` of node `i` in row
//! `k · nodes + i`. The nodes are aggregated once, on a symmetric coupling graph summed over the
//! components, and every component takes the same aggregates, so the coarse matrix keeps the
//! component-major layout and the next level aggregates it the same way.

use crate::csr::{CsrMatrix, CsrRef, TripletBuilder};
use crate::error::{SolverError, SolverResult};
use crate::par;

/// Marks a fine unknown outside the coarse space (its row of the prolongation is zero).
pub(super) const OUTSIDE: usize = usize::MAX;

/// Node-level controls of the aggregation (see `AggregationOptions`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Pairing {
    pub strength: f64,
    pub passes: usize,
    pub dominance: f64,
}

/// Coupling graph of the nodes: `w_ij = −(s_ij + s_ji) / 2` with `s_ij = Σ_k a(k n + i, k n + j)`,
/// the negative coupling of the components' own blocks, symmetrized. Upwind convection makes
/// `a` non-symmetric; the symmetrized weight keeps a pair when either direction couples it.
fn coupling_graph(a: CsrRef<'_, f64>, nodes: usize) -> CsrMatrix<f64> {
    let mut builder = TripletBuilder::with_capacity(nodes, nodes, 2 * a.nnz());
    for row in 0..a.nrows() {
        let (k, i) = (row / nodes, row % nodes);
        let (cols, vals) = a.row(row);
        for (&col, &v) in cols.iter().zip(vals) {
            if col / nodes != k || col % nodes == i {
                continue;
            }
            let j = col % nodes;
            builder.push(i, j, -0.5 * v);
            builder.push(j, i, -0.5 * v);
        }
    }
    builder.build()
}

/// Nodes whose every component row has a diagonal at least `dominance` times its off-diagonal
/// absolute sum. Smoothing alone resolves them; the coarse space leaves them out.
fn dominant_nodes(a: CsrRef<'_, f64>, nodes: usize, dominance: f64) -> Vec<bool> {
    let mut dominant = vec![true; nodes];
    for row in 0..a.nrows() {
        let i = row % nodes;
        let (cols, vals) = a.row(row);
        let (mut diagonal, mut off) = (0.0f64, 0.0f64);
        for (&col, &v) in cols.iter().zip(vals) {
            if col == row {
                diagonal = v;
            } else {
                off += v.abs();
            }
        }
        if !(diagonal > 0.0 && diagonal >= dominance * off) {
            dominant[i] = false;
        }
    }
    dominant
}

/// One pass of pairwise matching: each free node, in index order, pairs with its strongest free
/// neighbour whose weight is at least `strength` times the node's strongest weight, or stays
/// alone. Returns the aggregate of every node (`OUTSIDE` for excluded nodes) and the count.
fn pair_pass(graph: CsrRef<'_, f64>, excluded: &[bool], strength: f64) -> (Vec<usize>, usize) {
    let m = graph.nrows();
    let mut aggregate = vec![OUTSIDE; m];
    let mut count = 0usize;
    for i in 0..m {
        if excluded[i] || aggregate[i] != OUTSIDE {
            continue;
        }
        let (cols, vals) = graph.row(i);
        let strongest = cols
            .iter()
            .zip(vals)
            .filter(|(&j, _)| j != i)
            .fold(0.0f64, |m, (_, &w)| m.max(w));
        let mut best: Option<(usize, f64)> = None;
        if strongest > 0.0 {
            for (&j, &w) in cols.iter().zip(vals) {
                if j == i || excluded[j] || aggregate[j] != OUTSIDE || w < strength * strongest {
                    continue;
                }
                if best.is_none_or(|(_, b)| w > b) {
                    best = Some((j, w));
                }
            }
        }
        aggregate[i] = count;
        if let Some((j, _)) = best {
            aggregate[j] = count;
        }
        count += 1;
    }
    (aggregate, count)
}

/// Aggregates of the nodes of `a` (component-major, `components` unknowns per node): `passes`
/// pairwise passes, each on the previous pass's coarse coupling graph, so an aggregate holds up
/// to `2^passes` nodes. Returns the aggregate of every node and the aggregate count.
pub(super) fn aggregate_nodes(
    a: CsrRef<'_, f64>,
    components: usize,
    pairing: Pairing,
) -> SolverResult<(Vec<usize>, usize)> {
    if components == 0 || !a.nrows().is_multiple_of(components) || a.nrows() != a.ncols() {
        return Err(SolverError::Dimension(
            "aggregation needs a square matrix of whole nodes".into(),
        ));
    }
    let nodes = a.nrows() / components;
    let mut graph = coupling_graph(a, nodes);
    let mut excluded = dominant_nodes(a, nodes, pairing.dominance);
    let mut of_node: Vec<usize> = (0..nodes).collect();
    let mut count = nodes;
    for pass in 0..pairing.passes.max(1) {
        let (pairs, paired) = pair_pass(graph.as_ref(), &excluded, pairing.strength);
        of_node.iter_mut().for_each(|a| {
            if *a != OUTSIDE {
                *a = pairs[*a];
            }
        });
        if pass + 1 < pairing.passes {
            graph = galerkin(graph.as_ref(), &pairs, paired)?;
            excluded = vec![false; paired];
        }
        count = paired;
    }
    Ok((of_node, count))
}

/// Coarse unknown of every fine row: component `k` of node `i` maps to `k · count + of_node[i]`.
pub(super) fn row_map(of_node: &[usize], count: usize, components: usize) -> Vec<usize> {
    let nodes = of_node.len();
    (0..components * nodes)
        .map(|row| match of_node[row % nodes] {
            OUTSIDE => OUTSIDE,
            agg => (row / nodes) * count + agg,
        })
        .collect()
}

/// Fine rows of every coarse unknown, ascending, as offsets into one list.
pub(super) fn members(map: &[usize], coarse: usize) -> (Vec<usize>, Vec<usize>) {
    let mut offsets = vec![0usize; coarse + 1];
    for &c in map.iter().filter(|&&c| c != OUTSIDE) {
        offsets[c + 1] += 1;
    }
    for c in 0..coarse {
        offsets[c + 1] += offsets[c];
    }
    let mut next = offsets.clone();
    let mut rows = vec![0usize; offsets[coarse]];
    for (fine, &c) in map.iter().enumerate() {
        if c != OUTSIDE {
            rows[next[c]] = fine;
            next[c] += 1;
        }
    }
    (offsets, rows)
}

/// `Pᵀ A P` for the piecewise-constant prolongation `P(i, map[i]) = 1`: every coarse entry sums
/// the fine entries between two aggregates, in fine-row order, so the result is the same for
/// every thread count.
pub(super) fn galerkin(
    a: CsrRef<'_, f64>,
    map: &[usize],
    coarse: usize,
) -> SolverResult<CsrMatrix<f64>> {
    let (offsets, rows) = members(map, coarse);
    let coarse_rows: Vec<(Vec<usize>, Vec<f64>)> = par::map_range(coarse, 256, |c| {
        let mut entries: Vec<(usize, f64)> = Vec::new();
        for &fine in &rows[offsets[c]..offsets[c + 1]] {
            let (cols, vals) = a.row(fine);
            entries.extend(
                cols.iter()
                    .zip(vals)
                    .filter(|(&j, _)| map[j] != OUTSIDE)
                    .map(|(&j, &v)| (map[j], v)),
            );
        }
        entries.sort_by_key(|e| e.0);
        let (mut cols, mut vals) = (Vec::new(), Vec::<f64>::new());
        for (j, v) in entries {
            if cols.last() == Some(&j) {
                *vals.last_mut().expect("value per column") += v;
            } else {
                cols.push(j);
                vals.push(v);
            }
        }
        (cols, vals)
    });
    let mut row_ptr = Vec::with_capacity(coarse + 1);
    row_ptr.push(0);
    let (mut col_idx, mut values) = (Vec::new(), Vec::new());
    for (cols, vals) in coarse_rows {
        col_idx.extend(cols);
        values.extend(vals);
        row_ptr.push(col_idx.len());
    }
    CsrMatrix::try_new(coarse, coarse, row_ptr, col_idx, values)
}
