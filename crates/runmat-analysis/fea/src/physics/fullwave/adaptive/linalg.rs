//! Small dense real least squares by Householder QR with column scaling.

/// Row-major dense matrix.
#[derive(Debug, Clone)]
pub(super) struct Dense {
    pub rows: usize,
    pub columns: usize,
    pub values: Vec<f64>,
}

impl Dense {
    pub fn zeros(rows: usize, columns: usize) -> Self {
        Self {
            rows,
            columns,
            values: vec![0.0; rows * columns],
        }
    }

    pub fn row_mut(&mut self, row: usize) -> &mut [f64] {
        &mut self.values[row * self.columns..(row + 1) * self.columns]
    }

    pub fn get(&self, row: usize, column: usize) -> f64 {
        self.values[row * self.columns + column]
    }

    /// Reduce the first `count` columns to upper-triangular form in place.
    pub fn householder(&mut self, count: usize) {
        let (m, n) = (self.rows, self.columns);
        for k in 0..count.min(m.saturating_sub(1)) {
            let norm = (k..m).map(|i| self.get(i, k).powi(2)).sum::<f64>().sqrt();
            if norm == 0.0 {
                continue;
            }
            let alpha = if self.get(k, k) > 0.0 { -norm } else { norm };
            let mut v: Vec<f64> = (k..m).map(|i| self.get(i, k)).collect();
            v[0] -= alpha;
            let vv: f64 = v.iter().map(|x| x * x).sum();
            if vv == 0.0 {
                continue;
            }
            for j in k..n {
                let projection: f64 = v
                    .iter()
                    .enumerate()
                    .map(|(i, x)| x * self.values[(k + i) * n + j])
                    .sum();
                let scale = 2.0 * projection / vv;
                for (i, x) in v.iter().enumerate() {
                    self.values[(k + i) * n + j] -= scale * x;
                }
            }
        }
    }
}

/// Minimize ‖A x − b‖. Columns are scaled to unit norm first; a direction whose pivot
/// falls below 1e-13 of the largest is set to zero.
pub(super) fn least_squares(a: &Dense, b: &[f64]) -> Vec<f64> {
    let n = a.columns;
    let scale: Vec<f64> = (0..n)
        .map(|j| {
            let norm = (0..a.rows).map(|i| a.get(i, j).powi(2)).sum::<f64>().sqrt();
            if norm > 0.0 {
                norm.recip()
            } else {
                0.0
            }
        })
        .collect();
    let mut work = Dense::zeros(a.rows.max(n + 1), n + 1);
    for i in 0..a.rows {
        for j in 0..n {
            work.values[i * (n + 1) + j] = a.get(i, j) * scale[j];
        }
        work.values[i * (n + 1) + n] = b[i];
    }
    work.householder(n);
    let largest = (0..n).map(|k| work.get(k, k).abs()).fold(0.0, f64::max);
    let mut x = vec![0.0; n];
    for k in (0..n).rev() {
        let pivot = work.get(k, k);
        if pivot.abs() > 1e-13 * largest {
            let rest: f64 = (k + 1..n).map(|j| work.get(k, j) * x[j]).sum();
            x[k] = (work.get(k, n) - rest) / pivot;
        }
    }
    x.iter().zip(&scale).map(|(x, s)| x * s).collect()
}
