//! Dense work on one front: assembly, partial factorization and the two substitutions.
use super::super::{try_vec, FactorScalar};
use super::Node;
use crate::csr::CsrRef;
use crate::error::{SolverError, SolverResult};
use crate::ordering::Permutation;
use crate::scalar::Scalar;
use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::{
    solve_unit_lower_triangular_in_place, solve_unit_upper_triangular_in_place,
};
use faer::{Accum, MatMut, MatRef, Par};
use rayon::prelude::*;

/// Columns factored together; pivots are chosen inside this block.
const BLOCK: usize = 64;
/// Columns of one tile of an update, and rows of one tile of a triangular solve.
const TILE: usize = 192;

/// Factor columns of one supernode.
pub(super) struct NodeFactor<T> {
    pivots: usize,
    front: usize,
    /// `front × pivots`, column-major: L below the diagonal (its unit diagonal is implied),
    /// D on the diagonal.
    columns: Vec<T>,
    /// Entry of D that couples pivot i with pivot i + 1, zero for a 1×1 pivot.
    coupling: Vec<T>,
    /// Column of the front eliminated as pivot i.
    order: Vec<usize>,
    pub replaced: usize,
}

fn view<T>(data: &[T], rows: usize, columns: usize, stride: usize) -> MatRef<'_, T> {
    MatRef::from_column_major_slice_with_stride(data, rows, columns, stride)
}

fn view_mut<T>(data: &mut [T], rows: usize, columns: usize, stride: usize) -> MatMut<'_, T> {
    MatMut::from_column_major_slice_with_stride_mut(data, rows, columns, stride)
}

/// Assembles and factors one front. Returns its factor and the update for its parent, the
/// lower triangle of a square of `pattern.len()` rows.
pub(super) fn factor<'a, T: FactorScalar>(
    node: &Node,
    permutation: &Permutation,
    matrix: CsrRef<'_, T>,
    children: impl Iterator<Item = (&'a [usize], Vec<T>)>,
    floor: f64,
    parallel: bool,
) -> SolverResult<(NodeFactor<T>, Vec<T>)> {
    let (pivots, front, below) = (node.pivots(), node.front(), node.pattern.len());
    let mut columns = try_vec(front * pivots, <T as Scalar>::zero())?;
    let mut update = try_vec(below * below, <T as Scalar>::zero())?;
    for (j, column) in columns.chunks_exact_mut(front).enumerate() {
        let (cols, values) = matrix.row(permutation.perm[node.start + j]);
        for (&old, &value) in cols.iter().zip(values) {
            let row = permutation.inverse[old];
            if row < node.start + j {
                continue;
            }
            let position = if row < node.end {
                row - node.start
            } else {
                pivots
                    + node.pattern.binary_search(&row).map_err(|_| {
                        SolverError::InvalidStructure(
                            "matrix entry outside the analyzed pattern".into(),
                        )
                    })?
            };
            column[position] += value;
        }
    }
    for (relative, child) in children {
        let size = relative.len();
        for (j, &target) in relative.iter().enumerate() {
            let source = &child[j * size + j..(j + 1) * size];
            let (column, shift) = if target < pivots {
                (&mut columns[target * front..(target + 1) * front], 0)
            } else {
                let c = target - pivots;
                (&mut update[c * below..(c + 1) * below], pivots)
            };
            for (&row, &value) in relative[j..].iter().zip(source) {
                column[row - shift] += value;
            }
        }
    }
    let mut factor = NodeFactor {
        pivots,
        front,
        columns,
        coupling: vec![<T as Scalar>::zero(); pivots],
        order: (0..pivots).collect(),
        replaced: 0,
    };
    let mut first = 0;
    while first < pivots {
        let size = factor.eliminate(first, BLOCK.min(pivots - first), floor, parallel);
        first += size;
    }
    factor.update(&mut update, parallel);
    let finite = |values: &[T]| values.iter().all(|v| Scalar::is_finite(*v));
    if !finite(&factor.columns) {
        return Err(SolverError::Breakdown("non-finite factor entry".into()));
    }
    Ok((factor, update))
}

/// The dense symmetric block being factored, held in full.
struct Block<T> {
    size: usize,
    a: Vec<T>,
}

impl<T: FactorScalar> Block<T> {
    fn at(&self, i: usize, j: usize) -> T {
        self.a[i + j * self.size]
    }

    /// Exchange unknowns p < q. Columns before `p` hold L, so only their rows move.
    fn swap(&mut self, p: usize, q: usize) {
        if p == q {
            return;
        }
        let n = self.size;
        for j in 0..n {
            self.a.swap(p + j * n, q + j * n);
        }
        for i in p..n {
            self.a.swap(i + p * n, i + q * n);
        }
    }

    /// Bunch–Kaufman elimination. Returns the pivot order, the couplings of D and the
    /// number of replaced pivots; L and the diagonal of D stay in `a`.
    fn eliminate(&mut self, floor: f64) -> (Vec<usize>, Vec<T>, usize) {
        let n = self.size;
        let alpha = (1.0 + 17.0_f64.sqrt()) / 8.0;
        let mut order: Vec<usize> = (0..n).collect();
        let mut coupling = vec![<T as Scalar>::zero(); n];
        let mut replaced = 0;
        let mut p = 0;
        while p < n {
            let size = |z: T| Scalar::abs(z);
            let largest = |column: usize, skip: usize| {
                (p..n)
                    .filter(|&i| i != skip)
                    .map(|i| (size(self.at(i, column)), i))
                    .fold((0.0, p), |m, v| if v.0 > m.0 { v } else { m })
            };
            let diagonal = size(self.at(p, p));
            let (beside, r) = largest(p, p);
            let mut pair = false;
            let mut chosen = p;
            if diagonal.max(beside) > floor && diagonal < alpha * beside {
                let (sigma, _) = largest(r, r);
                if diagonal * sigma < alpha * beside * beside {
                    if size(self.at(r, r)) >= alpha * sigma {
                        chosen = r;
                    } else {
                        pair = true;
                    }
                }
            }
            if pair {
                self.swap(p + 1, r);
                order.swap(p + 1, r);
                let (a, b, c) = (self.at(p, p), self.at(p + 1, p), self.at(p + 1, p + 1));
                let determinant = a * c - b * b;
                coupling[p] = b;
                for j in p + 2..n {
                    let (u, v) = (self.at(j, p), self.at(j, p + 1));
                    let lp = (c * u - b * v) / determinant;
                    let lq = (a * v - b * u) / determinant;
                    for i in p + 2..n {
                        let change = self.at(i, p) * lp + self.at(i, p + 1) * lq;
                        self.a[i + j * n] -= change;
                    }
                    // Row p, p + 1 of column j hold U; keep L there until the end.
                    self.a[p + j * n] = lp;
                    self.a[p + 1 + j * n] = lq;
                }
                for j in p + 2..n {
                    self.a[j + p * n] = self.a[p + j * n];
                    self.a[j + (p + 1) * n] = self.a[p + 1 + j * n];
                }
                self.a[p + 1 + p * n] = <T as Scalar>::zero();
                p += 2;
            } else {
                self.swap(p, chosen);
                order.swap(p, chosen);
                let mut d = self.at(p, p);
                if size(d) <= floor {
                    d = <T as Scalar>::from_f64(floor);
                    self.a[p + p * n] = d;
                    replaced += 1;
                }
                for j in p + 1..n {
                    let l = self.at(j, p) / d;
                    for i in p + 1..n {
                        let change = self.at(i, p) * l;
                        self.a[i + j * n] -= change;
                    }
                    self.a[p + j * n] = l;
                }
                for j in p + 1..n {
                    self.a[j + p * n] = self.a[p + j * n];
                }
                p += 1;
            }
        }
        (order, coupling, replaced)
    }
}

/// w ← w D⁻¹ for `rows × columns` w, one row per equation.
fn divide_by_pivots<T: FactorScalar>(w: &mut [T], rows: usize, diagonal: &[T], coupling: &[T]) {
    let mut j = 0;
    while j < diagonal.len() {
        if coupling[j] == <T as Scalar>::zero() {
            let d = diagonal[j];
            for value in &mut w[j * rows..(j + 1) * rows] {
                *value /= d;
            }
            j += 1;
        } else {
            let (a, b, c) = (diagonal[j], coupling[j], diagonal[j + 1]);
            let determinant = a * c - b * b;
            let (left, right) = w[j * rows..(j + 2) * rows].split_at_mut(rows);
            for (u, v) in left.iter_mut().zip(right) {
                let (x, y) = (*u, *v);
                *u = (c * x - b * y) / determinant;
                *v = (a * y - b * x) / determinant;
            }
            j += 2;
        }
    }
}

/// X ← X L⁻ᵀ with the rows of X shared among the threads.
#[cfg(not(target_arch = "wasm32"))]
fn solve_rows_in_tiles<T: FactorScalar>(lower: MatRef<'_, T>, rows: MatMut<'_, T>) {
    rows.par_row_chunks_mut(TILE).for_each(|rows| {
        solve_unit_lower_triangular_in_place(lower, rows.transpose_mut(), Par::Seq)
    });
}

/// The browser build has one thread, and faer no parallel iterators there.
#[cfg(target_arch = "wasm32")]
fn solve_rows_in_tiles<T: FactorScalar>(lower: MatRef<'_, T>, rows: MatMut<'_, T>) {
    solve_unit_lower_triangular_in_place(lower, rows.transpose_mut(), Par::Seq);
}

impl<T: FactorScalar> NodeFactor<T> {
    /// Eliminates `size` pivots from `first` on and updates the remaining pivot columns.
    fn eliminate(&mut self, first: usize, size: usize, floor: f64, parallel: bool) -> usize {
        let (front, next) = (self.front, first + size);
        let (done, rest) = self.columns.split_at_mut(next * front);
        let (previous, current) = done.split_at_mut(first * front);
        let mut block = Block {
            size,
            a: vec![<T as Scalar>::zero(); size * size],
        };
        for j in 0..size {
            for i in j..size {
                let value = current[first + i + j * front];
                block.a[i + j * size] = value;
                block.a[j + i * size] = value;
            }
        }
        let (order, coupling, replaced) = block.eliminate(floor);
        self.replaced += replaced;
        self.coupling[first..next].copy_from_slice(&coupling);
        let old = self.order[first..next].to_vec();
        for (slot, &k) in self.order[first..next].iter_mut().zip(&order) {
            *slot = old[k];
        }
        let mut moved = vec![<T as Scalar>::zero(); size];
        for column in previous.chunks_exact_mut(front) {
            let rows = &mut column[first..next];
            for (value, &k) in moved.iter_mut().zip(&order) {
                *value = rows[k];
            }
            rows.copy_from_slice(&moved);
        }
        let below = front - next;
        // W = X Pᵀ L⁻ᵀ, which is L D for the rows below the block.
        let mut w = vec![<T as Scalar>::zero(); below * size];
        for (target, &k) in w.chunks_exact_mut(below.max(1)).zip(&order) {
            target.copy_from_slice(&current[next + k * front..(k + 1) * front]);
        }
        let diagonal: Vec<T> = (0..size).map(|j| block.at(j, j)).collect();
        let lower = view(&block.a, size, size, size);
        if below > 0 {
            let all = view_mut(&mut w, below, size, below);
            if parallel && below > TILE {
                solve_rows_in_tiles(lower, all);
            } else {
                solve_unit_lower_triangular_in_place(lower, all.transpose_mut(), Par::Seq);
            }
        }
        let mut l = w.clone();
        divide_by_pivots(&mut l, below, &diagonal, &coupling);
        for (j, column) in current.chunks_exact_mut(front).enumerate() {
            column[first..next].copy_from_slice(&block.a[j * size..(j + 1) * size]);
            column[next..].copy_from_slice(&l[j * below..(j + 1) * below]);
        }
        let minus_one = <T as Scalar>::from_f64(-1.0);
        let tile = |(t, target): (usize, &mut [T])| {
            let (skip, width) = (t * TILE, target.len() / front);
            let rows = below - skip;
            matmul(
                view_mut(&mut target[next + skip..], rows, width, front),
                Accum::Add,
                view(&l[skip..], rows, size, below),
                view(&w[skip..], width, size, below).transpose(),
                minus_one,
                Par::Seq,
            );
        };
        if parallel {
            rest.par_chunks_mut(TILE * front).enumerate().for_each(tile);
        } else {
            rest.chunks_mut(TILE * front).enumerate().for_each(tile);
        }
        size
    }

    /// `update` −= L₂ D L₂ᵀ on its lower triangle, L₂ the rows below the pivots.
    fn update(&self, update: &mut [T], parallel: bool) {
        let (k, front) = (self.pivots, self.front);
        let below = front - k;
        if below == 0 || k == 0 {
            return;
        }
        let minus_one = <T as Scalar>::from_f64(-1.0);
        let tile = |(t, target): (usize, &mut [T])| {
            let (skip, width) = (t * TILE, target.len() / below);
            // D L₂ᵀ for the columns of this tile.
            let mut right = vec![<T as Scalar>::zero(); k * width];
            for j in 0..k {
                let l = |i: usize, j: usize| self.columns[k + skip + i + j * front];
                let d = self.columns[j + j * front];
                for i in 0..width {
                    let mut value = l(i, j) * d;
                    if self.coupling[j] != <T as Scalar>::zero() {
                        value += l(i, j + 1) * self.coupling[j];
                    }
                    if j > 0 && self.coupling[j - 1] != <T as Scalar>::zero() {
                        value += l(i, j - 1) * self.coupling[j - 1];
                    }
                    right[j + i * k] = value;
                }
            }
            let rows = below - skip;
            matmul(
                view_mut(&mut target[skip..], rows, width, below),
                Accum::Add,
                view(&self.columns[k + skip..], rows, k, front),
                view(&right, k, width, k),
                minus_one,
                Par::Seq,
            );
        };
        if parallel {
            update
                .par_chunks_mut(TILE * below)
                .enumerate()
                .for_each(tile);
        } else {
            update.chunks_mut(TILE * below).enumerate().for_each(tile);
        }
    }

    fn triangle(&self) -> MatRef<'_, T> {
        view(&self.columns, self.pivots, self.pivots, self.front)
    }

    fn lower(&self) -> MatRef<'_, T> {
        let below = self.front - self.pivots;
        view(&self.columns[self.pivots..], below, self.pivots, self.front)
    }

    /// Substitutes L and D for the `k` columns of a front's right-hand side. On return the
    /// first `pivots · k` entries are the pivots' values; the rest is returned.
    pub fn forward(&self, local: &mut [T], k: usize) -> Vec<T> {
        let (own, front) = (self.pivots, self.front);
        let below = front - own;
        let mut top = vec![<T as Scalar>::zero(); own * k];
        let mut bottom = vec![<T as Scalar>::zero(); below * k];
        for column in 0..k {
            let source = &local[column * front..(column + 1) * front];
            for (value, &i) in top[column * own..].iter_mut().zip(&self.order) {
                *value = source[i];
            }
            bottom[column * below..(column + 1) * below].copy_from_slice(&source[own..]);
        }
        solve_unit_lower_triangular_in_place(
            self.triangle(),
            view_mut(&mut top, own, k, own),
            Par::Seq,
        );
        if below > 0 {
            matmul(
                view_mut(&mut bottom, below, k, below),
                Accum::Add,
                self.lower(),
                view(&top, own, k, own),
                <T as Scalar>::from_f64(-1.0),
                Par::Seq,
            );
        }
        let diagonal: Vec<T> = (0..own).map(|j| self.columns[j + j * front]).collect();
        for x in top.chunks_exact_mut(own) {
            divide_by_pivots(x, 1, &diagonal, &self.coupling);
        }
        local[..own * k].copy_from_slice(&top);
        bottom
    }

    /// Values of the whole front from the pivots' values `own` and the rows below them.
    pub fn backward(&self, mut own: Vec<T>, lower: &[T], k: usize) -> Vec<T> {
        let (pivots, front) = (self.pivots, self.front);
        let below = front - pivots;
        if below > 0 {
            matmul(
                view_mut(&mut own, pivots, k, pivots),
                Accum::Add,
                self.lower().transpose(),
                view(lower, below, k, below),
                <T as Scalar>::from_f64(-1.0),
                Par::Seq,
            );
        }
        solve_unit_upper_triangular_in_place(
            self.triangle().transpose(),
            view_mut(&mut own, pivots, k, pivots),
            Par::Seq,
        );
        let mut values = vec![<T as Scalar>::zero(); front * k];
        for column in 0..k {
            let target = &mut values[column * front..(column + 1) * front];
            for (&value, &i) in own[column * pivots..].iter().zip(&self.order) {
                target[i] = value;
            }
            target[pivots..].copy_from_slice(&lower[column * below..(column + 1) * below]);
        }
        values
    }
}
