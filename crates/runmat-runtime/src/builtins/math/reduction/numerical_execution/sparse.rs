//! Reduce compressed columns without allocating a buffer for the implicit zeros.
use crate::builtins::common::spec::ReductionNaN;
use runmat_value::{NumericDType, SparseTensor, Value};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub(crate) enum Operation {
    Product,
    Mean,
    Median,
    Std { sample: bool },
}

fn reduce_group(op: Operation, values: &mut [f64], zeros: usize) -> f64 {
    let n = values.len() + zeros;
    if matches!(op, Operation::Product) {
        if zeros > 0 {
            return if values.iter().any(|x| !x.is_finite()) {
                f64::NAN
            } else {
                0.
            };
        }
        return values.iter().product::<f64>();
    }
    if n == 0 || values.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    if matches!(op, Operation::Median) {
        values.sort_unstable_by(f64::total_cmp);
        let negative = values.partition_point(|&x| x < 0.);
        let select = |k: usize| {
            if k < negative {
                values[k]
            } else if k < negative + zeros {
                0.
            } else {
                values[k - zeros]
            }
        };
        return if n.is_multiple_of(2) {
            select(n / 2 - 1).midpoint(select(n / 2))
        } else {
            select(n / 2)
        };
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    if let Operation::Std { sample } = op {
        let mut norm = if zeros == 0 {
            0.
        } else {
            mean.abs() * (zeros as f64).sqrt()
        };
        for &x in values.iter() {
            norm = norm.hypot(x - mean);
        }
        let divisor = if sample && n > 1 { n - 1 } else { n };
        norm / (divisor as f64).sqrt()
    } else {
        mean
    }
}

pub(crate) fn reduce(
    matrix: &SparseTensor,
    axes: &[usize],
    op: Operation,
    nan: ReductionNaN,
    double: bool,
) -> Result<Value, String> {
    let vertical = axes.contains(&0);
    let horizontal = axes.contains(&1);
    let rows = if vertical { 1 } else { matrix.rows };
    let cols = if horizontal { 1 } else { matrix.cols };
    let h = if vertical { matrix.rows } else { 1 };
    let w = if horizontal { matrix.cols } else { 1 };
    let len = h.checked_mul(w).ok_or("sparse reduction size overflow")?;
    let single = matrix.numeric_dtype() == Some(NumericDType::F32) && !double;
    let mut ptrs = vec![0];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    for col in 0..cols {
        let start = if horizontal { 0 } else { col };
        let mut groups = BTreeMap::<usize, (usize, Vec<f64>)>::new();
        for i in matrix.col_ptrs[start]..matrix.col_ptrs[start + w] {
            let row = if vertical { 0 } else { matrix.row_indices[i] };
            let group = groups.entry(row).or_default();
            group.0 += 1;
            let x = matrix
                .numeric_value_at(i)
                .ok_or("expected real sparse storage")?
                .materialize_f64();
            if !x.is_nan() || nan != ReductionNaN::Omit {
                group.1.push(x);
            }
        }
        if len == 0 {
            let identity = reduce_group(op, &mut [], 0);
            data.try_reserve(rows).map_err(|e| e.to_string())?;
            indices.try_reserve(rows).map_err(|e| e.to_string())?;
            indices.extend(0..rows);
            data.resize(indices.len(), identity);
        }
        for (row, (stored, mut values)) in groups {
            let answer = reduce_group(op, &mut values, len - stored);
            if if single {
                answer as f32 != 0.
            } else {
                answer != 0.
            } {
                indices.push(row);
                data.push(answer);
            }
        }
        ptrs.push(indices.len());
    }
    if single {
        SparseTensor::new_f32(
            rows,
            cols,
            ptrs,
            indices,
            data.into_iter().map(|x| x as f32).collect(),
        )
    } else {
        SparseTensor::new(rows, cols, ptrs, indices, data)
    }
    .map(Value::SparseTensor)
}
