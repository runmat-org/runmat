//! Scan only occupied lines. An implicit zero affects a difference at
//! either end of a run, and repeats a nonzero running sum within a gap.
use crate::builtins::common::elementwise::sparse;
use runmat_value::{NumericDType, SparseTensor, Value};
use std::collections::BTreeMap;

type Pair = (f64, f64);
type Line = BTreeMap<usize, Pair>;

pub(super) enum Scan {
    Difference(usize),
    Sum { reverse: bool, omit: bool },
}

fn cast((r, i): Pair, single: bool) -> Pair {
    if single {
        ((r as f32).into(), (i as f32).into())
    } else {
        (r, i)
    }
}

fn differences(mut line: Line, len: usize, order: usize, single: bool) -> Line {
    if order >= len {
        return Line::new();
    }
    for step in 0..order {
        let mut next: Line = Line::new();
        for (k, (r, i)) in line {
            if k > 0 {
                let prev = next.remove(&(k - 1)).unwrap_or_default();
                let value = cast((prev.0 + r, prev.1 + i), single);
                if value != (0., 0.) {
                    next.insert(k - 1, value);
                }
            }
            if k < len - step - 1 {
                next.insert(k, (-r, -i));
            }
        }
        line = next;
        if line.is_empty() {
            break;
        }
    }
    line
}

pub(super) fn apply(a: &SparseTensor, dim: usize, scan: Scan) -> Result<Value, String> {
    let vertical = dim == 1;
    let len = if vertical { a.rows } else { a.cols };
    let single = a.numeric_dtype() == Some(NumericDType::F32);
    let mut lines: BTreeMap<usize, Line> = BTreeMap::new();
    for col in 0..a.cols {
        for k in a.col_ptrs[col]..a.col_ptrs[col + 1] {
            let row = a.row_indices[k];
            let (key, pos) = if vertical { (col, row) } else { (row, col) };
            let z = if let Some(z) = a.complex_value_at(k) {
                (z.0, z.1)
            } else {
                (
                    a.numeric_value_at(k)
                        .ok_or("invalid numeric storage")?
                        .materialize_f64(),
                    0.,
                )
            };
            lines.entry(key).or_default().insert(pos, z);
        }
    }
    let out = match scan {
        Scan::Difference(n) => len.saturating_sub(n),
        Scan::Sum { .. } => len,
    };
    let (rows, cols) = if vertical {
        (out, a.cols)
    } else {
        (a.rows, out)
    };
    let mut columns: Vec<Vec<(usize, Pair)>> = vec![vec![]; cols];
    for (key, line) in lines {
        let mut put = |pos: usize, z: Pair| -> Result<(), String> {
            let (col, row) = if vertical { (key, pos) } else { (pos, key) };
            columns[col].try_reserve(1).map_err(|e| e.to_string())?;
            columns[col].push((row, z));
            Ok(())
        };
        match scan {
            Scan::Difference(n) => {
                for (pos, z) in differences(line, len, n, single) {
                    if z != (0., 0.) {
                        put(pos, z)?;
                    }
                }
            }
            Scan::Sum { reverse, omit } => {
                let mut sum = (0., 0.);
                let mut iter = line;
                while let Some((k, (r, i))) = if reverse {
                    iter.pop_last()
                } else {
                    iter.pop_first()
                } {
                    if !(omit && (r.is_nan() || i.is_nan())) {
                        sum = cast((sum.0 + r, sum.1 + i), single);
                    }
                    if sum == (0., 0.) {
                        continue;
                    }
                    let run = if reverse {
                        iter.last_key_value().map_or(0, |(&p, _)| p + 1)..k + 1
                    } else {
                        k..iter.first_key_value().map_or(len, |(&p, _)| p)
                    };
                    for pos in run {
                        put(pos, sum)?;
                    }
                }
            }
        }
    }
    let mut ptrs = vec![0];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    for mut col in columns {
        if vertical && matches!(scan, Scan::Sum { reverse: true, .. }) {
            col.sort_unstable_by_key(|v| v.0);
        }
        for (i, z) in col {
            indices.push(i);
            data.push(z);
        }
        ptrs.push(data.len());
    }
    sparse::assemble(rows, cols, ptrs, indices, data, a.is_complex(), single)
}
