use super::{
    invalid_argument,
    numeric::{summary_value, Summary},
    scalar_text, scalar_usize, FillLines,
};
use crate::BuiltinResult;
use runmat_value::Value;

#[derive(Clone)]
pub(super) enum Ends {
    None,
    Previous,
    Next,
    Nearest,
    Constant(Vec<f64>),
}
impl Ends {
    pub(super) fn parse(value: &Value) -> BuiltinResult<Option<Self>> {
        if let Some(name) = scalar_text(value)? {
            return Ok(match name.to_ascii_lowercase().as_str() {
                "none" => Some(Self::None),
                "extrap" => None,
                "previous" => Some(Self::Previous),
                "next" => Some(Self::Next),
                "nearest" => Some(Self::Nearest),
                _ => return Err(invalid_argument("fillmissing: invalid EndValues method")),
            });
        }
        let values = match value {
            Value::Tensor(t)
                if !t.is_empty() && t.shape().iter().filter(|&&n| n > 1).count() <= 1 =>
            {
                t.materialize_f64()
            }
            _ => vec![super::numeric_scalar(value, "EndValues")?],
        };
        Ok(Some(Self::Constant(values)))
    }
    pub(super) fn validate(&self, lines: &FillLines) -> BuiltinResult<()> {
        if let Self::Constant(values) = self {
            if values.len() != 1 && values.len() != lines.iter().count() {
                return Err(invalid_argument(
                    "fillmissing: supply one end value per line or a scalar",
                ));
            }
        }
        Ok(())
    }
    pub(super) fn apply(&self, data: &mut [f64], mask: &[u8], lines: &FillLines) {
        for (j, line) in lines.iter().enumerate() {
            let at = |i: usize| line.start + line.stride * i;
            let first = (0..line.length).find(|&i| mask[at(i)] == 0);
            let last = (0..line.length).rfind(|&i| mask[at(i)] == 0);
            for i in 0..line.length {
                let leading = first.is_none_or(|f| i < f);
                if !leading && last.is_some_and(|l| i <= l) {
                    continue;
                }
                data[at(i)] = match self {
                    Self::None => f64::NAN,
                    Self::Constant(v) => v[if v.len() == 1 { 0 } else { j }],
                    Self::Previous if leading => f64::NAN,
                    Self::Next if !leading => f64::NAN,
                    _ => (if leading { first } else { last })
                        .map(|k| data[at(k)])
                        .unwrap_or(f64::NAN),
                };
            }
        }
    }
}
pub(super) fn window(value: &Value) -> BuiltinResult<(usize, usize)> {
    if let Value::Tensor(t) = value {
        if t.len() == 2 {
            let side = |i| {
                super::super::numeric::numeric_size_to_usize(
                    crate::builtins::common::tensor::tensor_value_f64(t, i),
                    "fillmissing window",
                )
            };
            return Ok((side(0)?, side(1)?));
        }
    }
    let n = scalar_usize(value, "fillmissing window")?;
    if n == 0 {
        return Err(invalid_argument(
            "fillmissing: window length must be positive",
        ));
    }
    Ok((n / 2, (n - 1) / 2))
}
pub(super) fn moving(
    data: &mut [f64],
    lines: &FillLines,
    before: usize,
    after: usize,
    method: Summary,
) {
    // A replacement must never contribute to the next window.
    for line in lines.iter() {
        let input: Vec<_> = (0..line.length)
            .map(|i| data[line.start + i * line.stride])
            .collect();
        for (i, value) in input.iter().enumerate() {
            if !value.is_nan() {
                continue;
            }
            let lower = i.saturating_sub(before);
            let upper = i.saturating_add(after).min(line.length - 1);
            let values = input[lower..=upper]
                .iter()
                .copied()
                .filter(|x| !x.is_nan())
                .collect();
            data[line.start + i * line.stride] = summary_value(values, &method);
        }
    }
}
/// Compare observations using only their shared measurements. Compute every
/// distance from the input so imputed values never influence later distances.
pub(super) fn neighbors(data: &mut [f64], rows: usize, cols: usize, k: usize, transpose: bool) {
    let (n, p) = if transpose {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let at = |i: usize, j: usize| {
        if transpose {
            j + i * rows
        } else {
            i + j * rows
        }
    };
    let input = data.to_vec();
    for i in 0..n {
        if !(0..p).any(|j| input[at(i, j)].is_nan()) {
            continue;
        }
        let mut candidates = Vec::new();
        for r in 0..n {
            if r == i {
                continue;
            }
            let mut distance = 0.0_f64;
            let mut count = 0usize;
            for j in 0..p {
                let (x, y) = (input[at(i, j)], input[at(r, j)]);
                if !x.is_nan() && !y.is_nan() {
                    count += 1;
                    distance = distance.hypot(x - y);
                }
            }
            if count != 0 && distance.is_finite() {
                candidates.push((distance / (count as f64).sqrt(), r))
            }
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        for j in 0..p {
            if !input[at(i, j)].is_nan() {
                continue;
            }
            let values = candidates
                .iter()
                .filter_map(|&(_, r)| {
                    let x = input[at(r, j)];
                    (!x.is_nan()).then_some(x)
                })
                .take(k)
                .collect();
            data[at(i, j)] = summary_value(values, &Summary::Mean);
        }
    }
}
