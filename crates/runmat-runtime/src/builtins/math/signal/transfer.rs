//! Single-input companion realization. Each numerator row is one output.
use super::common::{
    samples::{invalid, zeros, Samples},
    SignalCooperation,
};
use crate::{context::RuntimeContext, BuiltinResult};
use num_complex::Complex64 as C;
use runmat_value::Value;

const NAME: &str = "tf2ss";

fn ratio(v: C, lead: C) -> C {
    // Avoid squaring the leading coefficient when rescaling a polynomial.
    if lead.im == 0.0 {
        return v / lead.re;
    }
    let scale = lead.re.abs().max(lead.im.abs());
    (v / scale) / (lead / scale)
}

#[runmat_macros::runtime_builtin(
    name = "tf2ss",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::transfer"
)]
async fn tf2ss_builtin(
    runtime: Option<RuntimeContext>,
    b: Value,
    a: Value,
) -> BuiltinResult<Value> {
    let count = crate::output_count::current_output_count().unwrap_or(1);
    if count > 4 {
        return Err(invalid(NAME, "expected at most four outputs"));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        NAME,
        "state-space conversion requires host workspace",
    )?;
    let mut coop = SignalCooperation::new(runtime.as_ref(), NAME);
    coop.completed(0).await?;
    let a = Samples::read(NAME, &a).await?;
    let b = Samples::read(NAME, &b).await?;
    if a.channels != 1 || a.data.iter().chain(&b.data).any(|v| !v.is_finite()) {
        return Err(invalid(
            NAME,
            "expected finite coefficients and a denominator vector",
        ));
    }
    let start = a
        .data
        .iter()
        .position(|v| *v != C::default())
        .ok_or_else(|| invalid(NAME, "denominator cannot be zero"))?;
    let denominator = &a.data[start..];
    let lead = denominator[0];
    let n = denominator.len() - 1;
    let rows = if b.channels == 1 { 1 } else { b.len };
    let width = b.data.len() / rows;
    let extra = width.saturating_sub(n + 1);
    if b.data[..extra * rows].iter().any(|v| *v != C::default()) {
        return Err(invalid(NAME, "numerator degree exceeds denominator degree"));
    }
    let mut state = zeros(
        NAME,
        n.checked_mul(n)
            .ok_or_else(|| invalid(NAME, "state matrix is too large"))?,
    )?;
    for j in 0..n {
        state[j * n] = -ratio(denominator[j + 1], lead);
        if j + 1 < n {
            state[j * n + j + 1] = C::from(1.0);
        }
        coop.completed(n as u64).await?;
    }
    let mut out = Vec::new();
    if count >= 2 {
        let mut input = zeros(NAME, n)?;
        if let Some(first) = input.first_mut() {
            *first = C::from(1.0);
        }
        out.push(a.output(&b, input, vec![n, 1])?);
    }
    if count >= 3 {
        // Align constant coefficients even when b omits leading zeros.
        let coefficient = |row: usize, col: usize| {
            (width + col)
                .checked_sub(n + 1)
                .map_or(C::default(), |j| ratio(b.data[j * rows + row], lead))
        };
        let mut feed = zeros(NAME, rows)?;
        for (row, d) in feed.iter_mut().enumerate() {
            *d = coefficient(row, 0);
        }
        let mut output = zeros(
            NAME,
            rows.checked_mul(n)
                .ok_or_else(|| invalid(NAME, "output matrix is too large"))?,
        )?;
        for (j, column) in output.chunks_exact_mut(rows).enumerate() {
            for (r, v) in column.iter_mut().enumerate() {
                *v = coefficient(r, j + 1) + feed[r] * state[j * n];
            }
            coop.completed(rows as u64).await?;
        }
        out.push(a.output(&b, output, vec![rows, n])?);
        if count == 4 {
            out.push(a.output(&b, feed, vec![rows, 1])?);
        }
    }
    let matrix = a.output(&b, state, vec![n, n])?;
    if out.is_empty() {
        Ok(matrix)
    } else {
        out.insert(0, matrix);
        Ok(Value::output_list(out))
    }
}
