//! Reverse Cuthill–McKee: a bandwidth-reducing ordering.
//!
//! Incomplete factorizations (ILU(0), ILUT) keep or drop entries by position, so their
//! quality and fill depend on the row order. A breadth-first order from a peripheral vertex
//! keeps each row's couplings close to its own position, which keeps the factor local.

use super::Graph;

/// Breadth-first levels from `start` over unvisited vertices: (last level, level count).
fn levels(graph: &Graph, start: usize, mark: &mut [usize], stamp: usize) -> (Vec<usize>, usize) {
    let mut frontier = vec![start];
    mark[start] = stamp;
    let mut depth = 0;
    loop {
        let mut next = Vec::new();
        for &v in &frontier {
            for &u in graph.neighbors(v) {
                if mark[u] != stamp && mark[u] != usize::MAX {
                    mark[u] = stamp;
                    next.push(u);
                }
            }
        }
        if next.is_empty() {
            return (frontier, depth);
        }
        depth += 1;
        frontier = next;
    }
}

/// `perm[new] = old` of the reverse Cuthill–McKee order: each connected component in turn,
/// breadth-first from a pseudo-peripheral vertex (George–Liu), neighbours by increasing
/// degree, the whole sequence reversed. Ties break by vertex index, so the order is
/// deterministic.
pub fn reverse_cuthill_mckee(graph: &Graph) -> Vec<usize> {
    let n = graph.vertex_count();
    let degree = |v: usize| graph.neighbors(v).len();
    // mark: usize::MAX = placed; otherwise the stamp of the last level search that saw it.
    let mut mark = vec![0usize; n];
    let mut stamp = 0usize;
    let mut order = Vec::with_capacity(n);
    for seed in 0..n {
        if mark[seed] == usize::MAX {
            continue;
        }
        // Pseudo-peripheral start: move to a minimum-degree vertex of the last level while
        // the level count grows.
        let mut start = seed;
        stamp += 1;
        let (mut last, mut depth) = levels(graph, start, &mut mark, stamp);
        loop {
            let candidate = *last
                .iter()
                .min_by_key(|&&v| (degree(v), v))
                .expect("a level is never empty");
            stamp += 1;
            let (next_last, next_depth) = levels(graph, candidate, &mut mark, stamp);
            if next_depth <= depth {
                break;
            }
            (start, last, depth) = (candidate, next_last, next_depth);
        }
        let first = order.len();
        order.push(start);
        mark[start] = usize::MAX;
        let mut head = first;
        let mut neighbours = Vec::new();
        while head < order.len() {
            let v = order[head];
            head += 1;
            neighbours.clear();
            neighbours.extend(
                graph
                    .neighbors(v)
                    .iter()
                    .copied()
                    .filter(|&u| mark[u] != usize::MAX),
            );
            neighbours.sort_unstable_by_key(|&u| (degree(u), u));
            for &u in &neighbours {
                mark[u] = usize::MAX;
                order.push(u);
            }
        }
    }
    order.reverse();
    order
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::poisson3d;

    fn bandwidth(graph: &Graph, perm: &[usize]) -> usize {
        let mut inverse = vec![0; perm.len()];
        for (new, &old) in perm.iter().enumerate() {
            inverse[old] = new;
        }
        (0..graph.vertex_count())
            .flat_map(|v| graph.neighbors(v).iter().map(move |&u| (v, u)))
            .map(|(v, u)| inverse[v].abs_diff(inverse[u]))
            .max()
            .unwrap_or(0)
    }

    // A scrambled 12³ grid (the order a mesher may hand over) has a bandwidth near n; RCM
    // brings it back to about one grid plane, and the order is a permutation.
    #[test]
    fn rcm_restores_a_banded_order() {
        let a = poisson3d::<f64>(12, 12, 12);
        let n = a.nrows();
        let scramble = (0..n).map(|i| (i * 787) % n).collect::<Vec<_>>();
        let scrambled = a.as_ref().submatrix(&scramble, &scramble);
        let graph = Graph::from_matrix(scrambled.as_ref());
        let identity = (0..n).collect::<Vec<_>>();
        let perm = reverse_cuthill_mckee(&graph);
        let mut sorted = perm.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, identity);
        let (before, after) = (bandwidth(&graph, &identity), bandwidth(&graph, &perm));
        assert!(before > n / 2, "{before}");
        assert!(after <= 2 * 12 * 12, "{after}");
    }
}
