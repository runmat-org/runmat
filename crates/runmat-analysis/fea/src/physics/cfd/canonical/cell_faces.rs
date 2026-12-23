//! Face-to-cell sums gathered per cell, so they run in parallel with the serial face order.
//!
//! A scatter over faces (`out[owner] += t_f`, `out[neighbor] -= t_f`) adds each cell's terms
//! in increasing face index. [`CellFaces`] lists each cell's faces in that order, and a cell
//! sums its own terms from zero in it: the result is bitwise the scatter's, for every thread
//! count.
use super::geometry_ops::{add, sub, V};
use crate::topology::FiniteVolumeTopology;

/// Cells per parallel task of a gather.
const CELLS_PER_TASK: usize = 2048;

/// Each cell's faces in increasing face index, with whether the cell owns the face.
pub(super) struct CellFaces {
    offsets: Vec<usize>,
    faces: Vec<(usize, bool)>,
}

impl CellFaces {
    pub(super) fn derive(topology: &FiniteVolumeTopology) -> Self {
        let n = topology.cells.len();
        let mut offsets = vec![0usize; n + 1];
        for f in &topology.faces {
            offsets[f.owner + 1] += 1;
            if let Some(other) = f.neighbor {
                offsets[other + 1] += 1;
            }
        }
        for c in 0..n {
            offsets[c + 1] += offsets[c];
        }
        let mut next = offsets.clone();
        let mut faces = vec![(0, false); offsets[n]];
        for (i, f) in topology.faces.iter().enumerate() {
            faces[next[f.owner]] = (i, true);
            next[f.owner] += 1;
            if let Some(other) = f.neighbor {
                faces[next[other]] = (i, false);
                next[other] += 1;
            }
        }
        Self { offsets, faces }
    }

    /// Per cell, `fold` over its faces in increasing face index from `zero`.
    fn gather<R: Copy + Send + Sync>(
        &self,
        zero: R,
        fold: impl Fn(R, usize, bool) -> R + Sync + Send,
    ) -> Vec<R> {
        let cells = self.offsets.len() - 1;
        let cell = |c: usize| {
            self.faces[self.offsets[c]..self.offsets[c + 1]]
                .iter()
                .fold(zero, |acc, &(f, owner)| fold(acc, f, owner))
        };
        if cells <= CELLS_PER_TASK || runmat_cpu_execution::current_threads() <= 1 {
            return (0..cells).map(cell).collect();
        }
        let chunks = (0..cells.div_ceil(CELLS_PER_TASK))
            .map(|k| k * CELLS_PER_TASK..((k + 1) * CELLS_PER_TASK).min(cells))
            .collect::<Vec<_>>();
        let parts = runmat_cpu_execution::ordered_map(&chunks, |range| {
            range.clone().map(cell).collect::<Vec<R>>()
        });
        parts.into_iter().flatten().collect()
    }

    /// `Σ_f ± term(f)` per cell: plus on the owner side, minus on the neighbour side. A face
    /// whose term is `None` adds nothing (a scatter that skips the face).
    pub(super) fn sum(&self, term: impl Fn(usize) -> Option<f64> + Sync + Send) -> Vec<f64> {
        self.gather(0.0, |sum, f, owner| match term(f) {
            Some(t) if owner => sum + t,
            Some(t) => sum - t,
            None => sum,
        })
    }

    /// The vector form of [`Self::sum`].
    pub(super) fn sum_vectors(&self, term: impl Fn(usize) -> Option<V> + Sync + Send) -> Vec<V> {
        self.gather([0.0; 3], |sum, f, owner| match term(f) {
            Some(t) if owner => add(sum, t),
            Some(t) => sub(sum, t),
            None => sum,
        })
    }
}
