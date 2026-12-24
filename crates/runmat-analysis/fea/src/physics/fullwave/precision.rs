//! Whether single-precision factors are worth computing.
//!
//! The operator K − k² M maps the gradient of a nodal function to −k² M alone, about (k h)²
//! of the size of its terms. The factorization finds that small remainder by cancellation,
//! so on cells far below the wavelength single precision loses it. The remainder can be read
//! off the matrix before anything is factored.
use super::space::{WaveSpace, NOT_FREE};
use super::{c64, FullWaveProblem};
use crate::topology::nedelec::TET_EDGES;
use runmat_sparse_solvers::CsrRef;

/// Smallest relative remainder at which single precision is tried: a guess that saves time
/// and decides nothing about accuracy. Over dipole, wire, patch and installed antennas of
/// 0.07 to 3.7 million unknowns, refinement converged from every single-precision factor
/// measured at 6.1e-5 or more and from none at 5.73e-5 or less; other shapes may differ. A
/// guess that is too high costs the memory and time of double precision, one that is too low
/// a wasted factorization. `solve_complex_symmetric_columns` checks the result either way.
const SMALLEST_GRADIENT: f64 = 6e-5;

pub(super) fn single_precision_fits(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    matrix: CsrRef<'_, c64>,
) -> bool {
    smallest_gradient(problem, space, matrix) >= SMALLEST_GRADIENT
}

/// Smallest |gᵀ A g| / Σ |a_ii| g_i² over the gradients g of the nodal functions whose edges
/// are all free, or infinity without any. On the lowest-order edge functions g has the
/// entries ±1, one for each edge at the node.
fn smallest_gradient(problem: &FullWaveProblem, space: &WaveSpace, matrix: CsrRef<'_, c64>) -> f64 {
    let mut free = vec![true; problem.mesh.nodes.len()];
    // (node, row, sign), the edge running from the lower node to the higher.
    let mut ends = Vec::with_capacity(12 * problem.mesh.tets.len());
    for (tet, dofs) in problem.mesh.tets.iter().zip(&space.tet_dofs) {
        for (&[a, b], &dof) in TET_EDGES.iter().zip(dofs) {
            let (low, high) = (tet[a].min(tet[b]), tet[a].max(tet[b]));
            let row = space.dof_row[dof];
            if row == NOT_FREE {
                free[low] = false;
                free[high] = false;
            } else {
                ends.extend([(low, row, false), (high, row, true)]);
            }
        }
    }
    ends.sort_unstable();
    ends.dedup();
    let stars: Vec<&[(usize, usize, bool)]> = ends
        .chunk_by(|a, b| a.0 == b.0)
        .filter(|star| free[star[0].0])
        .collect();
    let blocks: Vec<_> = stars.chunks(1024).collect();
    let smallest = |stars: &&[&[(usize, usize, bool)]]| {
        let sizes = stars.iter().map(|star| {
            let mut sum = c64::new(0.0, 0.0);
            let mut size = 0.0;
            for &(_, row, ends_here) in *star {
                size += matrix.get(row, row).norm();
                for &(_, column, too) in *star {
                    let entry = matrix.get(row, column);
                    sum += if ends_here == too { entry } else { -entry };
                }
            }
            sum.norm() / size
        });
        sizes.fold(f64::INFINITY, f64::min)
    };
    runmat_cpu_execution::ordered_map(&blocks, smallest)
        .into_iter()
        .fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests {
    use super::super::linear::Reuse;
    use super::super::method::PointMemory;
    use super::super::tests::transmission_line::{frequency, line, End};
    use super::super::{on_cpu_pool, solve_on_space, LinearMethod};
    use super::*;

    /// The same line solved at a frequency where its cells are about 1/12 of a wavelength,
    /// and at 1/1000 of it, where they are far below.
    #[test]
    fn a_solve_far_below_the_cell_size_starts_in_double_precision() {
        let problem = line(2, 12.0, 0.6, End::Absorbing);
        let space = WaveSpace::build(&problem).unwrap();
        let factors = |frequency: f64| {
            let reuse = Reuse::default();
            let solved = on_cpu_pool(|| {
                solve_on_space(
                    &problem,
                    &space,
                    frequency,
                    LinearMethod::AutoMixedPrecision,
                    &reuse,
                    PointMemory::Process(None),
                )
            });
            let factors = solved.unwrap().0.diagnostics.factors;
            (factors.single, factors.double, factors.rejected)
        };
        assert_eq!(factors(frequency()), (1, 0, 0));
        assert_eq!(factors(1e-3 * frequency()), (0, 1, 0));
    }
}
