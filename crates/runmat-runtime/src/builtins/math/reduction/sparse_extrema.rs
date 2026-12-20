//! Reduce CSC coordinates in storage order. Each group needs only the
//! earliest omitted coordinate, since subsequent implicit zeros tie it.
use super::extrema_provider::{ExtremaDemand, ExtremaResult};
use crate::builtins::common::elementwise::sparse;
use runmat_value::{NumericDType, SparseTensor, Tensor, Value};
use std::collections::BTreeMap;

type Pair = (f64, f64);
#[derive(Default)]
struct Group {
    next: usize,
    best: Option<(usize, Pair)>,
}
fn missing(z: Pair) -> bool {
    z.0.is_nan() || z.1.is_nan()
}
impl Group {
    fn visit(&mut self, k: usize, z: Pair, omit: bool, replace: &impl Fn(Pair, Pair) -> bool) {
        let take = match self.best {
            None => true,
            Some((_, v)) if missing(v) => omit && !missing(z),
            Some(_) if missing(z) => !omit,
            Some((_, v)) => replace(v, z),
        };
        if take {
            self.best = Some((k, z));
        }
    }
}

pub(super) fn reduce(
    a: &SparseTensor,
    axes: &[usize],
    linear: bool,
    omit: bool,
    demand: ExtremaDemand,
    replace: impl Fn(Pair, Pair) -> bool,
) -> Result<ExtremaResult, String> {
    if a.integer_storage().is_some() {
        return Err("sparse integer extrema are unsupported".into());
    }
    let (m, n) = (a.rows, a.cols);
    let v = axes.contains(&0);
    let h = axes.contains(&1);
    let rows = if v { m.min(1) } else { m };
    let cols = if h { n.min(1) } else { n };
    let count = rows.checked_mul(cols).ok_or("extrema shape overflow")?;
    let len = (if v { m } else { 1 })
        .checked_mul(if h { n } else { 1 })
        .ok_or("extrema reduction overflow")?;
    let mut groups = BTreeMap::<usize, Group>::new();
    for c in 0..n {
        for k in a.col_ptrs[c]..a.col_ptrs[c + 1] {
            let r = a.row_indices[k];
            let key = (if h { 0 } else { c * rows }) + if v { 0 } else { r };
            let pos = (if h { c * if v { m } else { 1 } } else { 0 }) + if v { r } else { 0 };
            let group = groups.entry(key).or_default();
            if group.next < pos {
                group.visit(group.next, (0., 0.), omit, &replace);
            }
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
            group.visit(pos, z, omit, &replace);
            group.next = pos + 1;
        }
    }
    let index = |key: usize, p: usize| {
        let i = if !linear || (v && h) {
            p
        } else if v {
            key * m + p
        } else if h {
            p * m + key
        } else {
            key
        };
        (i + 1) as f64
    };
    let mut indices = Vec::new();
    if demand == ExtremaDemand::ValuesAndIndices {
        indices
            .try_reserve_exact(count)
            .map_err(|e| e.to_string())?;
        indices.extend((0..count).map(|key| index(key, 0)));
    }
    let mut ptrs = vec![0; cols + 1];
    let mut offsets = Vec::new();
    let mut values = Vec::new();
    for (key, mut group) in groups {
        if group.next < len {
            group.visit(group.next, (0., 0.), omit, &replace);
        }
        let (pos, z) = group.best.ok_or("empty extrema group")?;
        if !indices.is_empty() {
            indices[key] = index(key, pos);
        }
        if z != (0., 0.) {
            ptrs[key / rows + 1] += 1;
            offsets.push(key % rows);
            values.push(z);
        }
    }
    for c in 0..cols {
        ptrs[c + 1] += ptrs[c];
    }
    let result = if a.is_logical() {
        Value::SparseTensor(SparseTensor::new_logical(rows, cols, ptrs, offsets)?)
    } else {
        sparse::assemble(
            rows,
            cols,
            ptrs,
            offsets,
            values,
            a.is_complex(),
            a.numeric_dtype() == Some(NumericDType::F32),
        )?
    };
    Ok(match demand {
        ExtremaDemand::ValuesOnly => ExtremaResult::Values(result),
        ExtremaDemand::ValuesAndIndices => ExtremaResult::Pair {
            values: result,
            indices: crate::builtins::common::tensor::tensor_into_value(Tensor::new(
                indices,
                vec![rows, cols],
            )?),
        },
    })
}
