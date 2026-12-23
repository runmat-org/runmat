//! Blocks of the iterative solver's preconditioner for second-order elements.
//!
//! - Coarse: the first-order (Whitney) unknowns, port voltages and modal amplitudes.
//! - Subdomains: connected groups of tetrahedra outside the PML, each with one layer of
//!   overlap. A subdomain solves every unknown whose tetrahedra all lie inside it.
//! - Shell: the PML with two layers of overlap, solved as one block. The stretch factor
//!   reaches tens within two cells, so the first-order solution there is a poor
//!   approximation of the second-order one, and a coarse correction without this block
//!   stalls the iteration.
use super::space::{WaveSpace, NOT_FREE};
use super::FullWaveProblem;
use crate::solve::complex_schwarz::{SchwarzLayout, Subdomain};
use runmat_sparse_solvers::ordering::Graph;
use runmat_sparse_solvers::precond::graph_partition;

/// Target number of unknowns a subdomain owns.
const SUBDOMAIN_UNKNOWNS: usize = 6_000;
const SUBDOMAIN_OVERLAP: usize = 1;
const SHELL_OVERLAP: usize = 2;

/// Tetrahedra of each unknown.
struct Incidence {
    offsets: Vec<usize>,
    tets: Vec<usize>,
}

impl Incidence {
    fn new(rows_of: &[Vec<usize>], rows: usize) -> Self {
        let mut offsets = vec![0; rows + 1];
        for row in rows_of.iter().flatten() {
            offsets[row + 1] += 1;
        }
        for row in 0..rows {
            offsets[row + 1] += offsets[row];
        }
        let mut next = offsets.clone();
        let mut tets = vec![0; offsets[rows]];
        for (t, rows) in rows_of.iter().enumerate() {
            for &row in rows {
                tets[next[row]] = t;
                next[row] += 1;
            }
        }
        Self { offsets, tets }
    }

    fn of(&self, row: usize) -> &[usize] {
        &self.tets[self.offsets[row]..self.offsets[row + 1]]
    }
}

pub(super) fn schwarz_layout(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    dimension: usize,
) -> SchwarzLayout {
    let free = space.free_count();
    let first_order = space.dof_row[..space.edge_count]
        .iter()
        .filter(|&&row| row != NOT_FREE)
        .count();
    let coarse = (0..first_order).chain(free..dimension).collect();
    let rows_of: Vec<Vec<usize>> = space
        .tet_dofs
        .iter()
        .map(|dofs| {
            dofs[..space.basis_count]
                .iter()
                .map(|&dof| space.dof_row[dof])
                .filter(|&row| row != NOT_FREE)
                .collect()
        })
        .collect();
    let incidence = Incidence::new(&rows_of, free);
    let in_pml: Vec<bool> = problem
        .mesh
        .tets
        .iter()
        .map(|tet| {
            problem.pml.as_ref().is_some_and(|pml| {
                (0..3).any(|axis| {
                    let center = tet
                        .iter()
                        .map(|&n| problem.mesh.nodes[n][axis])
                        .sum::<f64>()
                        / 4.0;
                    center < pml.inner_min_m[axis] || center > pml.inner_max_m[axis]
                })
            })
        })
        .collect();
    let mut grower = Grower {
        rows_of: &rows_of,
        incidence: &incidence,
        stamp: vec![0; rows_of.len()],
        mark: 0,
    };
    let shell_tets: Vec<usize> = (0..rows_of.len()).filter(|&t| in_pml[t]).collect();
    let shell = grower.interior(&shell_tets, SHELL_OVERLAP);

    // Whatever the PML's own unknowns do not cover belongs to exactly one subdomain.
    let inner: Vec<usize> = (0..rows_of.len()).filter(|&t| !in_pml[t]).collect();
    let parts = partition(space, &inner, free.div_ceil(SUBDOMAIN_UNKNOWNS));
    let mut owner = vec![usize::MAX; free];
    for (part, tets) in parts.iter().enumerate() {
        for &row in tets.iter().flat_map(|&t| &rows_of[t]) {
            if owner[row] == usize::MAX {
                owner[row] = part;
            }
        }
    }
    let subdomains = parts
        .iter()
        .enumerate()
        .map(|(part, tets)| {
            let rows = grower.interior(tets, SUBDOMAIN_OVERLAP);
            let owned = (0..rows.len())
                .filter(|&k| owner[rows[k]] == part)
                .collect();
            Subdomain { rows, owned }
        })
        .collect();
    SchwarzLayout {
        coarse,
        subdomains,
        shell,
    }
}

struct Grower<'a> {
    rows_of: &'a [Vec<usize>],
    incidence: &'a Incidence,
    stamp: Vec<usize>,
    mark: usize,
}

impl Grower<'_> {
    /// Unknowns whose tetrahedra all lie in `tets` grown by `layers`.
    fn interior(&mut self, tets: &[usize], layers: usize) -> Vec<usize> {
        self.mark += 1;
        let mark = self.mark;
        let mut set = tets.to_vec();
        for &t in tets {
            self.stamp[t] = mark;
        }
        let mut front = 0;
        for _ in 0..layers {
            let end = set.len();
            for k in front..end {
                for &row in &self.rows_of[set[k]] {
                    for &t in self.incidence.of(row) {
                        if self.stamp[t] != mark {
                            self.stamp[t] = mark;
                            set.push(t);
                        }
                    }
                }
            }
            front = end;
        }
        let mut rows: Vec<usize> = set
            .iter()
            .flat_map(|&t| &self.rows_of[t])
            .copied()
            .collect();
        rows.sort_unstable();
        rows.dedup();
        rows.retain(|&row| {
            self.incidence
                .of(row)
                .iter()
                .all(|&t| self.stamp[t] == mark)
        });
        rows
    }
}

/// Split tetrahedra into face-connected groups of similar size.
fn partition(space: &WaveSpace, tets: &[usize], parts: usize) -> Vec<Vec<usize>> {
    let mut local = vec![usize::MAX; space.tet_dofs.len()];
    for (k, &t) in tets.iter().enumerate() {
        local[t] = k;
    }
    let mut neighbors = vec![Vec::with_capacity(4); tets.len()];
    for pair in space.face_pairs() {
        let [a, b] = pair.map(|t| local[t]);
        if a != usize::MAX && b != usize::MAX {
            neighbors[a].push(b);
            neighbors[b].push(a);
        }
    }
    let mut offsets = Vec::with_capacity(tets.len() + 1);
    offsets.push(0);
    let mut adjacency = Vec::new();
    for mut list in neighbors {
        list.sort_unstable();
        adjacency.extend(list);
        offsets.push(adjacency.len());
    }
    let parts = parts.clamp(1, tets.len().max(1));
    let label = graph_partition(&Graph::from_adjacency(offsets, adjacency), parts);
    let mut groups = vec![Vec::new(); parts];
    for (k, &t) in tets.iter().enumerate() {
        groups[label[k]].push(t);
    }
    groups.retain(|group| !group.is_empty());
    groups
}
