//! Products of component-major vector operators through one shared node pattern.
//!
//! A vector physics operator with `c` components per node, stored component-major (row
//! `k·n + i` for component `k` of node `i`), often couples every component of node `i` to
//! every component of the same neighbour nodes: each of its rows holds the columns
//! `j·n + m` for `j = 0..c` and `m` in the node's neighbour list. [`ComponentCsr`] keeps the
//! CSR values and reads one `u32` neighbour list per node instead of a `usize` column per
//! entry. A product moves a third less memory, and each row is summed in exactly the CSR
//! order, so results are bitwise those of [`CsrRef::spmv`].
use rayon::prelude::*;

use super::CsrRef;
use crate::error::SolverResult;
use crate::operator::LinearOperator;
use crate::scalar::Scalar;

/// A component-major CSR matrix whose rows share their node's neighbour list.
#[derive(Clone, Copy)]
pub struct ComponentCsr<'a, T> {
    matrix: CsrRef<'a, T>,
    pattern: &'a ComponentPattern,
}

/// The node neighbour lists of a [`ComponentCsr`].
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentPattern {
    components: usize,
    nodes: usize,
    node_ptr: Vec<usize>,
    node_cols: Vec<u32>,
}

impl ComponentPattern {
    /// The shared pattern of `matrix` with `components` components per node, or `None` when
    /// some row is not its node's neighbour list repeated once per component block.
    pub fn detect<T: Scalar>(matrix: CsrRef<'_, T>, components: usize) -> Option<Self> {
        let rows = matrix.nrows();
        if components < 2 || rows != matrix.ncols() || !rows.is_multiple_of(components) {
            return None;
        }
        let nodes = rows / components;
        u32::try_from(nodes).ok()?;
        let (row_ptr, col_idx) = (matrix.row_ptr(), matrix.col_idx());
        let mut node_ptr = Vec::with_capacity(nodes + 1);
        let mut node_cols = Vec::new();
        node_ptr.push(0);
        for i in 0..nodes {
            let first = &col_idx[row_ptr[i]..row_ptr[i + 1]];
            if !first.len().is_multiple_of(components) {
                return None;
            }
            let len = first.len() / components;
            let neighbours = &first[..len];
            if neighbours.last().is_some_and(|&m| m >= nodes) {
                return None;
            }
            for k in 0..components {
                let row = k * nodes + i;
                let columns = &col_idx[row_ptr[row]..row_ptr[row + 1]];
                if columns.len() != components * len {
                    return None;
                }
                for (j, block) in columns.chunks_exact(len.max(1)).enumerate() {
                    if len > 0
                        && block
                            .iter()
                            .zip(neighbours)
                            .any(|(&c, &m)| c != j * nodes + m)
                    {
                        return None;
                    }
                }
            }
            node_cols.extend(neighbours.iter().map(|&m| m as u32));
            node_ptr.push(node_cols.len());
        }
        Some(Self {
            components,
            nodes,
            node_ptr,
            node_cols,
        })
    }

    /// The matrix the pattern was detected on, as a [`ComponentCsr`].
    pub fn view<'a, T>(&'a self, matrix: CsrRef<'a, T>) -> ComponentCsr<'a, T> {
        ComponentCsr {
            matrix,
            pattern: self,
        }
    }
}

impl<T: Scalar> ComponentCsr<'_, T> {
    pub fn matrix(&self) -> CsrRef<'_, T> {
        self.matrix
    }

    /// `Σ_e a_e x_col(e)` of one row, in CSR entry order.
    #[inline]
    fn row_sum(&self, row: usize, x: &[T]) -> T {
        let p = self.pattern;
        let node = row % p.nodes;
        let neighbours = &p.node_cols[p.node_ptr[node]..p.node_ptr[node + 1]];
        let mut entry = self.matrix.row_ptr()[row];
        let values = self.matrix.values();
        let mut sum = T::zero();
        for j in 0..p.components {
            let block = &x[j * p.nodes..(j + 1) * p.nodes];
            for &m in neighbours {
                sum += values[entry] * block[m as usize];
                entry += 1;
            }
        }
        sum
    }

    fn for_rows(&self, y: &mut [T], row: impl Fn(usize, &mut T) + Sync) {
        let rows = self.matrix.nrows();
        match self.matrix.product_rows_per_task() {
            Some(per_task) => y
                .par_chunks_mut(per_task)
                .enumerate()
                .for_each(|(task, chunk)| {
                    for (offset, value) in chunk.iter_mut().enumerate() {
                        row(task * per_task + offset, value);
                    }
                }),
            None => {
                debug_assert_eq!(y.len(), rows);
                for (r, value) in y.iter_mut().enumerate() {
                    row(r, value);
                }
            }
        }
    }

    /// `y = A x`, bitwise [`CsrRef::spmv`].
    pub fn spmv(&self, x: &[T], y: &mut [T]) {
        assert_eq!(x.len(), self.matrix.ncols(), "spmv input length");
        assert_eq!(y.len(), self.matrix.nrows(), "spmv output length");
        self.for_rows(y, |row, value| *value = self.row_sum(row, x));
    }

    /// `y = b − A x`, bitwise `CsrRef::spmv_scaled(-1, x, 1, y)` with `y = b`.
    pub fn defect(&self, x: &[T], b: &[T], y: &mut [T]) {
        assert_eq!(x.len(), self.matrix.ncols(), "defect input length");
        assert_eq!(
            b.len(),
            self.matrix.nrows(),
            "defect right-hand side length"
        );
        assert_eq!(y.len(), self.matrix.nrows(), "defect output length");
        // `(-1)·Σ + 1·b`, the arithmetic of `spmv_scaled(-1, x, 1, ·)`.
        let minus_one = T::zero() - T::one();
        self.for_rows(y, |row, value| {
            *value = minus_one * self.row_sum(row, x) + T::one() * b[row]
        });
    }
}

impl<T: Scalar> LinearOperator<T> for ComponentCsr<'_, T> {
    fn nrows(&self) -> usize {
        self.matrix.nrows()
    }
    fn ncols(&self) -> usize {
        self.matrix.ncols()
    }
    fn apply(&self, x: &[T], y: &mut [T]) -> SolverResult<()> {
        self.spmv(x, y);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr::TripletBuilder;

    /// A three-component operator on a scalar convection–diffusion pattern, every block
    /// filled, so each row is its node's neighbours once per component.
    fn vector_operator() -> crate::csr::CsrMatrix<f64> {
        let scalar = crate::testutil::convection_diffusion3d(12, 30.0);
        let n = scalar.nrows();
        let mut builder = TripletBuilder::new(3 * n, 3 * n);
        for k in 0..3 {
            for j in 0..3 {
                for row in 0..n {
                    let (cols, vals) = scalar.as_ref().row(row);
                    for (&col, &v) in cols.iter().zip(vals) {
                        let w = v * (1.0 + 0.1 * k as f64) + if j == k { 0.0 } else { 0.03 };
                        builder.push(k * n + row, j * n + col, w);
                    }
                }
            }
        }
        builder.build()
    }

    #[test]
    fn products_are_bitwise_the_csr_products_for_every_thread_count() {
        let a = vector_operator();
        let pattern = ComponentPattern::detect(a.as_ref(), 3).expect("shared node pattern");
        let fast = pattern.view(a.as_ref());
        let x = crate::par::seeded_vector::<f64>(a.ncols(), 3);
        let b = crate::par::seeded_vector::<f64>(a.nrows(), 4);
        let mut reference = vec![0.0; a.nrows()];
        a.as_ref().spmv(&x, &mut reference);
        let mut defect_reference = b.clone();
        a.as_ref().spmv_scaled(-1.0, &x, 1.0, &mut defect_reference);
        for threads in [1, 3, 8] {
            let (mut y, mut d) = (vec![0.0; a.nrows()], vec![0.0; a.nrows()]);
            crate::par::with_threads(threads, || {
                fast.spmv(&x, &mut y);
                fast.defect(&x, &b, &mut d);
            });
            assert!(y
                .iter()
                .zip(&reference)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(d
                .iter()
                .zip(&defect_reference)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn a_row_off_its_node_pattern_is_not_detected() {
        let a = vector_operator();
        let n = a.nrows() / 3;
        let mut builder = TripletBuilder::new(3 * n, 3 * n);
        for row in 0..a.nrows() {
            let (cols, vals) = a.as_ref().row(row);
            for (&col, &v) in cols.iter().zip(vals) {
                if !(row == n + 5 && col == 2 * n + 5) {
                    builder.push(row, col, v);
                }
            }
        }
        assert!(ComponentPattern::detect(builder.build().as_ref(), 3).is_none());
        assert!(ComponentPattern::detect(a.as_ref(), 2).is_none());
    }
}
