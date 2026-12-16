//! Generated model problems shared by unit tests and benchmarks.

pub mod elasticity;

use crate::csr::{CsrMatrix, TripletBuilder};
use crate::scalar::Scalar;

/// 7-point Laplacian on an `nx × ny × nz` grid with Dirichlet boundaries (SPD).
pub fn poisson3d<T: Scalar>(nx: usize, ny: usize, nz: usize) -> CsrMatrix<T> {
    let n = nx * ny * nz;
    let index = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
    let mut builder = TripletBuilder::with_capacity(n, n, 7 * n);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let row = index(i, j, k);
                builder.push(row, row, T::from_f64(6.0));
                if i > 0 {
                    builder.push(row, index(i - 1, j, k), T::from_f64(-1.0));
                }
                if i + 1 < nx {
                    builder.push(row, index(i + 1, j, k), T::from_f64(-1.0));
                }
                if j > 0 {
                    builder.push(row, index(i, j - 1, k), T::from_f64(-1.0));
                }
                if j + 1 < ny {
                    builder.push(row, index(i, j + 1, k), T::from_f64(-1.0));
                }
                if k > 0 {
                    builder.push(row, index(i, j, k - 1), T::from_f64(-1.0));
                }
                if k + 1 < nz {
                    builder.push(row, index(i, j, k + 1), T::from_f64(-1.0));
                }
            }
        }
    }
    builder.build()
}

/// First-order upwind convection–diffusion `−Δu + Pe (a·∇)u` on the unit cube's `n³` grid
/// (7-point, Dirichlet boundaries) in the recirculating field
/// `a = (sin πx cos πy, −cos πx sin πy, 0.3)`: a non-symmetric M-matrix whose cell Péclet
/// number is `Pe / n` at unit speed.
pub fn convection_diffusion3d(n: usize, peclet: f64) -> CsrMatrix<f64> {
    let h = 1.0 / (n + 1) as f64;
    let index = |i: usize, j: usize, k: usize| (k * n + j) * n + i;
    let mut builder = TripletBuilder::with_capacity(n * n * n, n * n * n, 7 * n * n * n);
    let pi = std::f64::consts::PI;
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let (x, y) = ((i + 1) as f64 * h, (j + 1) as f64 * h);
                let a = [
                    (pi * x).sin() * (pi * y).cos(),
                    -(pi * x).cos() * (pi * y).sin(),
                    0.3,
                ];
                let row = index(i, j, k);
                let mut diagonal = 6.0;
                let neighbours = [
                    (i > 0).then(|| (index(i.wrapping_sub(1), j, k), 0, -1.0)),
                    (i + 1 < n).then(|| (index(i + 1, j, k), 0, 1.0)),
                    (j > 0).then(|| (index(i, j.wrapping_sub(1), k), 1, -1.0)),
                    (j + 1 < n).then(|| (index(i, j + 1, k), 1, 1.0)),
                    (k > 0).then(|| (index(i, j, k.wrapping_sub(1)), 2, -1.0)),
                    (k + 1 < n).then(|| (index(i, j, k + 1), 2, 1.0)),
                ];
                for d in 0..3 {
                    // Upwind: the inflow side's neighbour carries −Pe h |a_d|.
                    diagonal += peclet * h * a[d].abs();
                }
                for (column, d, side) in neighbours.into_iter().flatten() {
                    let inflow = side * a[d] < 0.0;
                    let convection = if inflow { peclet * h * a[d].abs() } else { 0.0 };
                    builder.push(row, column, -1.0 - convection);
                }
                builder.push(row, row, diagonal);
            }
        }
    }
    builder.build()
}

/// 5-point Laplacian on an `nx × ny` grid.
pub fn poisson2d<T: Scalar>(nx: usize, ny: usize) -> CsrMatrix<T> {
    poisson3d(nx, ny, 1).with_shifted_diagonal(T::from_f64(-2.0))
}

impl<T: Scalar> CsrMatrix<T> {
    /// Adds `shift` to every stored diagonal entry.
    pub fn with_shifted_diagonal(mut self, shift: T) -> Self {
        let n = self.nrows().min(self.ncols());
        for row in 0..n {
            let (start, end) = (self.row_ptr()[row], self.row_ptr()[row + 1]);
            if let Some(offset) = self.col_idx()[start..end].iter().position(|&c| c == row) {
                self.values_mut()[start + offset] += shift;
            }
        }
        self
    }
}
