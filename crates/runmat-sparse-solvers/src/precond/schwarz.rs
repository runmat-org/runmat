//! Overlapping additive Schwarz with pluggable subdomain solvers.
//!
//! `M⁻¹ = Σ_i R_iᵀ A_i⁻¹ R_i` (additive, symmetric — usable in PCG) or the restricted variant
//! `Σ_i R̃_iᵀ A_i⁻¹ R_i` (RAS, for GMRES), where `R̃_i` keeps only the owned (non-overlap) rows.
//! Subdomains are solved independently in parallel. A distributed domain-decomposition driver
//! implements [`SubdomainSolver`] for remote subdomains and reuses the partitioning here.

use std::sync::Arc;

use super::ilu::{Ilut, IlutOptions};
use super::reordered::Reordered;
use crate::control::SolveControl;
use crate::csr::{CsrMatrix, CsrRef};
use crate::direct::{DirectOptions, DirectSolver, FactorKind, FactorScalar};
use crate::error::{SolverError, SolverResult};
use crate::operator::Preconditioner;
use crate::ordering::Ordering;
use crate::ordering::{edge_bisection, Graph};
use crate::par;
use runmat_simulation_usage::{UsageCategory, UsageContext};

/// Solves one subdomain problem `A_i z = r` (local numbering).
pub trait SubdomainSolver<T>: Send + Sync {
    fn solve(&self, r: &[T], z: &mut [T]) -> SolverResult<()>;
}

/// Caller-owned subdomain indices, owned-row mask, and shared solve owner.
pub type SubdomainInput<T> = (Vec<usize>, Vec<bool>, Arc<dyn SubdomainSolver<T>>);

/// Local sparse direct factorization of the subdomain matrix.
pub struct DirectSubdomainSolver<T: FactorScalar>(pub DirectSolver<T>);

impl<T: FactorScalar> SubdomainSolver<T> for DirectSubdomainSolver<T> {
    fn solve(&self, r: &[T], z: &mut [T]) -> SolverResult<()> {
        z.copy_from_slice(r);
        self.0.solve_in_place(z, 1)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SchwarzOptions {
    pub subdomains: usize,
    /// Graph layers of overlap added around each owned part.
    pub overlap: usize,
    /// Restricted additive Schwarz (not symmetric; for GMRES/BiCGStab).
    pub restricted: bool,
    /// Local factorization kind when the default direct subdomain solver is used.
    pub local_kind: FactorKind,
    /// Unknowns per node, stored component-major (rows `k·n .. (k+1)·n` are component `k`):
    /// the partition and its overlap are built on the node graph, so every component of a node
    /// lands in the same subdomains.
    pub components: usize,
}

impl Default for SchwarzOptions {
    fn default() -> Self {
        Self {
            subdomains: 8,
            overlap: 1,
            restricted: false,
            local_kind: FactorKind::Cholesky,
            components: 1,
        }
    }
}

/// Balanced graph partition into `parts` pieces by recursive multilevel bisection.
pub fn graph_partition(graph: &Graph, parts: usize) -> Vec<usize> {
    let n = graph.vertex_count();
    let mut assignment = vec![0usize; n];
    fn recurse(graph: &Graph, ids: &[usize], parts: usize, first: usize, assignment: &mut [usize]) {
        if parts <= 1 || ids.len() <= 1 {
            for &v in ids {
                assignment[v] = first;
            }
            return;
        }
        let labels = edge_bisection(graph);
        let left_parts = parts / 2;
        let (mut left, mut right) = (Vec::new(), Vec::new());
        for (local, &label) in labels.iter().enumerate() {
            if label == 0 {
                left.push(local);
            } else {
                right.push(local);
            }
        }
        let mut scratch = vec![usize::MAX; graph.vertex_count()];
        let left_graph = graph.induced(&left, &mut scratch);
        let right_graph = graph.induced(&right, &mut scratch);
        let left_ids: Vec<usize> = left.iter().map(|&v| ids[v]).collect();
        let right_ids: Vec<usize> = right.iter().map(|&v| ids[v]).collect();
        recurse(&left_graph, &left_ids, left_parts, first, assignment);
        recurse(
            &right_graph,
            &right_ids,
            parts - left_parts,
            first + left_parts,
            assignment,
        );
    }
    let ids: Vec<usize> = (0..n).collect();
    recurse(graph, &ids, parts.max(1), 0, &mut assignment);
    assignment
}

struct Subdomain<T> {
    /// Global indices (sorted) of the overlapping subdomain.
    indices: Vec<usize>,
    /// Owned flags aligned with `indices` (used by RAS).
    owned: Vec<bool>,
    solver: Arc<dyn SubdomainSolver<T>>,
}

/// Additive Schwarz preconditioner.
pub struct AdditiveSchwarz<T> {
    n: usize,
    subdomains: Vec<Subdomain<T>>,
    restricted: bool,
    /// The local solutions each row sums, in subdomain order: `(subdomain, local row)` pairs
    /// `contributions[offsets[i]..offsets[i + 1]]` of row `i`. Rows gather their sums
    /// independently, so the combination runs in parallel with the serial sum order.
    offsets: Vec<usize>,
    contributions: Vec<(usize, usize)>,
}

/// Each row's `(subdomain, local row)` contributions in subdomain order (CSR layout).
fn contributions<T>(
    n: usize,
    subdomains: &[Subdomain<T>],
    restricted: bool,
) -> (Vec<usize>, Vec<(usize, usize)>) {
    let adds = |sub: &Subdomain<T>, k: usize| !restricted || sub.owned[k];
    let mut offsets = vec![0usize; n + 1];
    for sub in subdomains {
        for (k, &i) in sub.indices.iter().enumerate() {
            if adds(sub, k) {
                offsets[i + 1] += 1;
            }
        }
    }
    for i in 0..n {
        offsets[i + 1] += offsets[i];
    }
    let mut next = offsets.clone();
    let mut contributions = vec![(0, 0); offsets[n]];
    for (s, sub) in subdomains.iter().enumerate() {
        for (k, &i) in sub.indices.iter().enumerate() {
            if adds(sub, k) {
                contributions[next[i]] = (s, k);
                next[i] += 1;
            }
        }
    }
    (offsets, contributions)
}

/// How each subdomain matrix of an [`AdditiveSchwarz`] preconditioner is solved.
#[derive(Debug, Clone, PartialEq)]
pub enum SchwarzLocal {
    /// Sparse direct factorization of the subdomain matrix.
    Direct(FactorKind),
    /// Dual-threshold incomplete LU of the subdomain matrix in reverse Cuthill–McKee order: a
    /// partitioned ILUT whose subdomains factor and solve in parallel. Suits non-symmetric
    /// operators (convection–diffusion), where a global ILUT is strong but its row-by-row
    /// factorization is serial.
    Ilut(IlutOptions),
}

/// Local incomplete factorization of the subdomain matrix, in reverse Cuthill–McKee order.
pub struct IlutSubdomainSolver<T>(pub Reordered<Ilut<T>>);

impl<T: crate::scalar::Scalar> SubdomainSolver<T> for IlutSubdomainSolver<T> {
    fn solve(&self, r: &[T], z: &mut [T]) -> SolverResult<()> {
        self.0.apply(r, z)
    }
}

impl<T: FactorScalar> AdditiveSchwarz<T> {
    /// Partitions the matrix graph and factors every overlapping subdomain matrix directly.
    pub fn new(
        matrix: CsrRef<'_, T>,
        options: &SchwarzOptions,
        control: SolveControl<'_>,
    ) -> SolverResult<Self> {
        Self::with_local(
            matrix,
            options,
            &SchwarzLocal::Direct(options.local_kind),
            control,
        )
    }

    /// Partitions the matrix graph and factors every overlapping subdomain matrix with
    /// `local` (`options.local_kind` is not read).
    pub fn with_local(
        matrix: CsrRef<'_, T>,
        options: &SchwarzOptions,
        local: &SchwarzLocal,
        control: SolveControl<'_>,
    ) -> SolverResult<Self> {
        let components = options.components.max(1);
        if !matrix.nrows().is_multiple_of(components) || matrix.nrows() != matrix.ncols() {
            return Err(SolverError::Dimension(
                "Schwarz rows are not whole nodes".into(),
            ));
        }
        let graph = if components == 1 {
            Graph::from_matrix(matrix)
        } else {
            node_graph(matrix, components)
        };
        let assignment = graph_partition(&graph, options.subdomains);
        let sets = overlapping_sets(&graph, &assignment, options.subdomains, options.overlap);
        let sets = if components == 1 {
            sets
        } else {
            let nodes = graph.vertex_count();
            sets.into_iter()
                .map(|(indices, owned)| {
                    let rows = (0..components)
                        .flat_map(|k| indices.iter().map(move |&v| k * nodes + v))
                        .collect();
                    (rows, owned.repeat(components))
                })
                .collect()
        };
        let usage = UsageContext::capture();
        let local: Vec<SolverResult<Subdomain<T>>> = par::map_range(sets.len(), 1, |part| {
            let _usage_guard = usage.as_ref().map(UsageContext::enter);
            control.check()?;
            let (indices, owned) = &sets[part];
            let sub: CsrMatrix<T> = matrix.submatrix(indices, indices);
            let solver: Arc<dyn SubdomainSolver<T>> = match local {
                SchwarzLocal::Direct(kind) => Arc::new(DirectSubdomainSolver(DirectSolver::new(
                    sub.as_ref().into(),
                    DirectOptions::new(*kind),
                    SolveControl::NONE,
                )?)),
                SchwarzLocal::Ilut(ilut) => Arc::new(IlutSubdomainSolver(Reordered::new(
                    sub.as_ref(),
                    &Ordering::ReverseCuthillMcKee,
                    |m| Ilut::new(m, *ilut),
                )?)),
            };
            Ok(Subdomain {
                indices: indices.clone(),
                owned: owned.clone(),
                solver,
            })
        });
        let subdomains = local.into_iter().collect::<SolverResult<Vec<_>>>()?;
        let (offsets, contributions) =
            contributions(matrix.nrows(), &subdomains, options.restricted);
        Ok(Self {
            n: matrix.nrows(),
            subdomains,
            restricted: options.restricted,
            offsets,
            contributions,
        })
    }
}

impl<T: crate::scalar::Scalar> AdditiveSchwarz<T> {
    /// Uses caller-supplied subdomain index sets and solvers (e.g. remote workers).
    pub fn from_subdomains(
        n: usize,
        subdomains: Vec<SubdomainInput<T>>,
        restricted: bool,
    ) -> SolverResult<Self> {
        let mut covered = vec![false; n];
        let mut out = Vec::with_capacity(subdomains.len());
        for (indices, owned, solver) in subdomains {
            if indices.len() != owned.len() || indices.iter().any(|&i| i >= n) {
                return Err(SolverError::Dimension("subdomain index sets".into()));
            }
            for &i in &indices {
                covered[i] = true;
            }
            out.push(Subdomain {
                indices,
                owned,
                solver,
            });
        }
        if let Some(missing) = covered.iter().position(|c| !c) {
            return Err(SolverError::InvalidStructure(format!(
                "row {missing} is in no subdomain"
            )));
        }
        let (offsets, contributions) = contributions(n, &out, restricted);
        Ok(Self {
            n,
            subdomains: out,
            restricted,
            offsets,
            contributions,
        })
    }

    /// Rows over all subdomains, overlap included (each subdomain factor covers its rows).
    pub fn overlapped_rows(&self) -> usize {
        self.subdomains.iter().map(|s| s.indices.len()).sum()
    }

    pub fn subdomain_count(&self) -> usize {
        self.subdomains.len()
    }
}

/// Adjacency of the nodes of a component-major matrix: nodes `i` and `j` are adjacent when any
/// component row of either couples to any component of the other.
fn node_graph<T: crate::scalar::Scalar>(matrix: CsrRef<'_, T>, components: usize) -> Graph {
    let nodes = matrix.nrows() / components;
    let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); nodes];
    for row in 0..matrix.nrows() {
        let i = row % nodes;
        for &col in matrix.row(row).0 {
            let j = col % nodes;
            if j != i {
                neighbours[i].push(j);
                neighbours[j].push(i);
            }
        }
    }
    let mut xadj = Vec::with_capacity(nodes + 1);
    let mut adjncy = Vec::new();
    xadj.push(0);
    for mut list in neighbours {
        list.sort_unstable();
        list.dedup();
        adjncy.extend(list);
        xadj.push(adjncy.len());
    }
    Graph::from_adjacency(xadj, adjncy)
}

/// Owned parts plus `overlap` layers of neighbors.
fn overlapping_sets(
    graph: &Graph,
    assignment: &[usize],
    parts: usize,
    overlap: usize,
) -> Vec<(Vec<usize>, Vec<bool>)> {
    let n = graph.vertex_count();
    (0..parts)
        .map(|part| {
            let mut member = vec![false; n];
            let mut frontier: Vec<usize> = (0..n).filter(|&v| assignment[v] == part).collect();
            for &v in &frontier {
                member[v] = true;
            }
            for _ in 0..overlap {
                let mut next = Vec::new();
                for &v in &frontier {
                    for &u in graph.neighbors(v) {
                        if !member[u] {
                            member[u] = true;
                            next.push(u);
                        }
                    }
                }
                frontier = next;
            }
            let indices: Vec<usize> = (0..n).filter(|&v| member[v]).collect();
            let owned = indices.iter().map(|&v| assignment[v] == part).collect();
            (indices, owned)
        })
        .filter(|(indices, _)| !indices.is_empty())
        .collect()
}

impl<T: crate::scalar::Scalar> Preconditioner<T> for AdditiveSchwarz<T> {
    fn apply(&self, r: &[T], z: &mut [T]) -> SolverResult<()> {
        let usage = UsageContext::capture();
        let local: Vec<SolverResult<Vec<T>>> = par::map_range(self.subdomains.len(), 1, |s| {
            let _usage_guard = usage.as_ref().map(UsageContext::enter);
            let sub = &self.subdomains[s];
            let rl: Vec<T> = sub.indices.iter().map(|&i| r[i]).collect();
            let mut zl = vec![T::zero(); rl.len()];
            sub.solver.solve(&rl, &mut zl)?;
            Ok(zl)
        });
        let local = local.into_iter().collect::<SolverResult<Vec<_>>>()?;
        // Each row sums its subdomains' values from zero in subdomain order, as a serial
        // accumulation over the subdomains would, so the result is the same for every thread
        // count.
        super::usage::measured(
            UsageCategory::Solve,
            super::usage::count(self.contributions.len(), if T::IS_COMPLEX { 2 } else { 1 })?,
            || {
                par::for_each_chunk_mut(z, |start, chunk| {
                    for (offset, value) in chunk.iter_mut().enumerate() {
                        let i = start + offset;
                        let mut sum = T::zero();
                        for &(s, k) in &self.contributions[self.offsets[i]..self.offsets[i + 1]] {
                            sum += local[s][k];
                        }
                        *value = sum;
                    }
                });
                Ok(())
            },
        )?;
        debug_assert_eq!(z.len(), self.n);
        Ok(())
    }
    fn label(&self) -> &'static str {
        if self.restricted {
            "restricted_additive_schwarz"
        } else {
            "additive_schwarz"
        }
    }
    fn is_symmetric_positive_definite(&self) -> bool {
        !self.restricted
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::krylov::{gmres as gmres_solve, GmresOptions, KrylovOptions, PreconditionerSide};
    use crate::testutil::convection_diffusion3d;

    fn iterations(a: &CsrMatrix<f64>, pre: &dyn Preconditioner<f64>) -> usize {
        let b = (0..a.nrows())
            .map(|i| 1.0 + (i % 7) as f64)
            .collect::<Vec<_>>();
        let mut x = vec![0.0; b.len()];
        let report = gmres_solve(
            a,
            Some(pre),
            &b,
            &mut x,
            &KrylovOptions {
                rtol: 1e-8,
                max_iterations: 400,
                ..Default::default()
            },
            &GmresOptions {
                restart: 400,
                side: PreconditionerSide::Right,
                ..Default::default()
            },
            SolveControl::NONE,
        )
        .unwrap();
        assert!(report.relative_residual <= 1e-8, "{report:?}");
        report.iterations
    }

    // A partitioned ILUT keeps most of a global ILUT's strength on a convection-dominated
    // operator (cell Péclet 10), far ahead of point Jacobi, and its subdomains factor apart.
    #[test]
    fn partitioned_ilut_preconditions_convection_diffusion() {
        let a = convection_diffusion3d(20, 200.0);
        let ilut = IlutOptions {
            drop_tolerance: 1e-3,
            fill: 10,
        };
        let global = iterations(&a, &Ilut::new(a.as_ref(), ilut).unwrap());
        let partitioned = AdditiveSchwarz::with_local(
            a.as_ref(),
            &SchwarzOptions {
                subdomains: 8,
                overlap: 1,
                restricted: true,
                ..Default::default()
            },
            &SchwarzLocal::Ilut(ilut),
            SolveControl::NONE,
        )
        .unwrap();
        assert_eq!(partitioned.subdomain_count(), 8);
        let partitioned = iterations(&a, &partitioned);
        let jacobi = iterations(&a, &crate::precond::Jacobi::new(a.as_ref()).unwrap());
        eprintln!("global {global}, partitioned {partitioned}, jacobi {jacobi}");
        assert!(partitioned <= 2 * global + 4, "{partitioned} vs {global}");
        assert!(
            3 * partitioned <= jacobi,
            "{partitioned} vs jacobi {jacobi}"
        );
    }

    // The combination of overlapping subdomain solutions sums each row in subdomain order, so
    // additive (overlapping sums) and restricted Schwarz give bitwise the same result for every
    // thread count.
    #[test]
    fn combination_is_identical_across_thread_counts() {
        let a = convection_diffusion3d(24, 50.0);
        let r = crate::par::seeded_vector::<f64>(a.nrows(), 7);
        for restricted in [false, true] {
            let schwarz = AdditiveSchwarz::with_local(
                a.as_ref(),
                &SchwarzOptions {
                    subdomains: 12,
                    overlap: 2,
                    restricted,
                    ..Default::default()
                },
                &SchwarzLocal::Ilut(IlutOptions {
                    drop_tolerance: 1e-2,
                    fill: 5,
                }),
                SolveControl::NONE,
            )
            .unwrap();
            let mut serial = vec![0.0; r.len()];
            schwarz.apply(&r, &mut serial).unwrap();
            for threads in [2, 5, 8] {
                let mut z = vec![0.0; r.len()];
                crate::par::with_threads(threads, || schwarz.apply(&r, &mut z)).unwrap();
                assert!(z
                    .iter()
                    .zip(&serial)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    // A component-major vector operator partitions by node: every subdomain holds all three
    // components of each of its nodes, and the solve converges.
    #[test]
    fn component_partition_keeps_the_components_of_a_node_together() {
        let scalar = convection_diffusion3d(10, 100.0);
        let n = scalar.nrows();
        let mut builder = crate::csr::TripletBuilder::new(3 * n, 3 * n);
        for k in 0..3 {
            for row in 0..n {
                let (cols, vals) = scalar.as_ref().row(row);
                for (&col, &v) in cols.iter().zip(vals) {
                    builder.push(k * n + row, k * n + col, v);
                }
                builder.push(k * n + row, ((k + 1) % 3) * n + row, 0.1);
            }
        }
        let a = builder.build();
        let ras = AdditiveSchwarz::with_local(
            a.as_ref(),
            &SchwarzOptions {
                subdomains: 6,
                overlap: 1,
                restricted: true,
                components: 3,
                ..Default::default()
            },
            &SchwarzLocal::Ilut(IlutOptions {
                drop_tolerance: 1e-2,
                fill: 5,
            }),
            SolveControl::NONE,
        )
        .unwrap();
        for sub in &ras.subdomains {
            let third = sub.indices.len() / 3;
            assert_eq!(3 * third, sub.indices.len());
            for k in 1..3 {
                assert!(sub.indices[..third]
                    .iter()
                    .zip(&sub.indices[k * third..(k + 1) * third])
                    .all(|(&a, &b)| b == a + k * n));
            }
        }
        assert!(iterations(&a, &ras) < 100);
    }

    // ILU(0) in reverse Cuthill–McKee order on a scrambled convection–diffusion operator
    // needs fewer iterations than in the scrambled order.
    #[test]
    fn reordered_ilu0_beats_the_scrambled_order() {
        let a = convection_diffusion3d(16, 200.0);
        let n = a.nrows();
        let scramble = (0..n).map(|i| (i * 787) % n).collect::<Vec<_>>();
        let a = a.as_ref().submatrix(&scramble, &scramble);
        let plain = iterations(&a, &crate::precond::Ilu0::new(a.as_ref(), false).unwrap());
        let reordered = crate::precond::Reordered::new(
            a.as_ref(),
            &crate::ordering::Ordering::ReverseCuthillMcKee,
            |m| crate::precond::Ilu0::new(m, false),
        )
        .unwrap();
        let reordered = iterations(&a, &reordered);
        eprintln!("ilu0 scrambled {plain}, rcm {reordered}");
        assert!(reordered < plain, "{reordered} vs {plain}");
    }
}
