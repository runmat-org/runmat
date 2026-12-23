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
    let (b, a, denominator, rows, width) = coefficients(NAME, &b, &a).await?;
    let lead = denominator[0];
    let n = denominator.len() - 1;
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

async fn coefficients(
    name: &'static str,
    b: &Value,
    a: &Value,
) -> BuiltinResult<(Samples, Samples, Vec<C>, usize, usize)> {
    let a = Samples::read(name, a).await?;
    let b = Samples::read(name, b).await?;
    if a.channels != 1 || a.data.iter().chain(&b.data).any(|v| !v.is_finite()) {
        return Err(invalid(
            name,
            "expected finite coefficients and a denominator vector",
        ));
    }
    let start = a
        .data
        .iter()
        .position(|v| *v != C::default())
        .ok_or_else(|| invalid(name, "denominator cannot be zero"))?;
    let denominator = &a.data[start..];

    let n = denominator.len() - 1;
    let rows = if b.channels == 1 { 1 } else { b.len };
    let width = b.data.len() / rows;
    let extra = width.saturating_sub(n + 1);
    if b.data[..extra * rows].iter().any(|v| *v != C::default()) {
        return Err(invalid(name, "numerator degree exceeds denominator degree"));
    }
    let den = denominator.to_vec();
    Ok((b, a, den, rows, width))
}

// Return the roots and the gain of one numerator, stripping leading
// zero coefficients before constructing the companion matrix.
fn factors(coeff: &[C], divisor: C) -> BuiltinResult<(Vec<C>, C)> {
    let Some(i) = coeff.iter().position(|v| *v != C::default()) else {
        return Ok((Vec::new(), C::default()));
    };
    let lead = coeff[i];
    let normalized: Vec<_> = coeff[i..].iter().map(|&v| ratio(v, lead)).collect();
    if normalized.iter().any(|x| !x.is_finite()) {
        return Err(invalid("tf2zp", "coefficient normalization overflow"));
    }
    Ok((
        super::super::poly::roots::solve_roots(&normalized)?,
        ratio(lead, divisor),
    ))
}

#[runmat_macros::runtime_builtin(
    name = "tf2zp",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::transfer"
)]
async fn tf2zp_builtin(
    runtime: Option<RuntimeContext>,
    b: Value,
    a: Value,
) -> BuiltinResult<Value> {
    const NAME: &str = "tf2zp";
    let count = crate::output_count::current_output_count().unwrap_or(1);
    if count > 3 {
        return Err(invalid(NAME, "expected at most three outputs"));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        NAME,
        "root extraction requires host workspace",
    )?;
    let mut coop = SignalCooperation::new(runtime.as_ref(), NAME);
    let (b, a, den, rows, width) = coefficients(NAME, &b, &a).await?;
    let single = a.single || b.single;
    let mut roots = Vec::with_capacity(rows);
    let mut gains = Vec::with_capacity(rows);
    let mut height = 0;
    for r in 0..rows {
        coop.completed(width as u64).await?;
        let coeff: Vec<_> = b.data[r..].iter().step_by(rows).copied().collect();
        let (z, k) = factors(&coeff, den[0])?;
        height = height.max(z.len());
        roots.push(z);
        gains.push(k);
    }
    let mut z = zeros(
        NAME,
        height
            .checked_mul(rows)
            .ok_or_else(|| invalid(NAME, "zero matrix too large"))?,
    )?;
    for (j, col) in roots.into_iter().enumerate() {
        let target = &mut z[j * height..(j + 1) * height];
        target[..col.len()].copy_from_slice(&col);
        target[col.len()..].fill(C::from(f64::INFINITY));
    }
    let z = publish(z, height, rows, single)?;
    if count < 2 {
        return Ok(z);
    }
    let (p, _) = factors(&den, den[0])?;
    let n = p.len();
    let mut out = vec![z, publish(p, n, 1, single)?];
    if count == 3 {
        out.push(publish(gains, rows, 1, single)?);
    }
    Ok(Value::output_list(out))
}

fn publish(v: Vec<C>, m: usize, n: usize, single: bool) -> BuiltinResult<Value> {
    use runmat_value::NumericDType;
    let complex = v.iter().any(|x| x.im != 0.);
    super::common::complex_vector_to_value_with_dtype(
        v,
        vec![m, n],
        complex,
        if single {
            NumericDType::F32
        } else {
            NumericDType::F64
        },
    )
}

// Multiplication by (s-root) updates the coefficients from right to left.
// Validate conjugacy before discarding the imaginary roundoff.
async fn polynomial(
    roots: &[C],
    single: bool,
    coop: &mut SignalCooperation,
) -> BuiltinResult<Vec<C>> {
    let mut row = zeros("zp2tf", roots.len() + 1)?;
    row[0] = C::from(1.);
    let mut paired = vec![false; roots.len()];
    let eps = if single {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    };
    for (i, &root) in roots.iter().enumerate() {
        coop.completed((i + 1) as u64).await?;
        if !root.is_finite() {
            return Err(invalid("zp2tf", "nonfinite polynomial root"));
        }
        if !paired[i] && root.im != 0. {
            let tol = 128. * eps * root.norm().max(1.);
            if let Some(j) = (i + 1..roots.len())
                .filter(|&j| !paired[j] && (roots[j] - root.conj()).norm() <= tol)
                .min_by(|&j, &k| {
                    (roots[j] - root.conj())
                        .norm()
                        .total_cmp(&(roots[k] - root.conj()).norm())
                })
            {
                paired[j] = true;
            } else if root.im.abs() > tol {
                return Err(invalid("zp2tf", "roots must be real or conjugate pairs"));
            }
        }
        for j in (1..=i + 1).rev() {
            let prev = row[j - 1];
            row[j] -= root * prev;
        }
    }
    for v in &mut row {
        v.im = 0.;
    }
    Ok(row)
}
#[runmat_macros::runtime_builtin(
    name = "zp2tf",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::transfer"
)]
async fn zp2tf_builtin(
    runtime: Option<RuntimeContext>,
    z: Value,
    p: Value,
    k: Value,
) -> BuiltinResult<Value> {
    const NAME: &str = "zp2tf";
    let count = crate::output_count::current_output_count().unwrap_or(1);
    if count > 2 {
        return Err(invalid(NAME, "expected at most two outputs"));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        NAME,
        "polynomial expansion requires host workspace",
    )?;
    let mut coop = SignalCooperation::new(runtime.as_ref(), NAME);
    let z = Samples::read_matrix(NAME, &z).await?;
    let p = Samples::read_matrix(NAME, &p).await?;
    let k = Samples::read(NAME, &k).await?;
    let rows = k.data.len();
    if p.channels > 1
        || k.channels != 1
        || (z.channels != rows && !(z.channels == 0 && rows == 1))
        || k.data.iter().any(|x| !x.is_finite())
    {
        return Err(invalid(
            NAME,
            "expected a pole column and one gain per zero column",
        ));
    }
    let single = z.single || p.single || k.single;
    let a = polynomial(&p.data, single, &mut coop).await?;
    let width = a.len().max(z.len + 1);
    let mut b = zeros(
        NAME,
        width
            .checked_mul(rows)
            .ok_or_else(|| invalid(NAME, "coefficient matrix too large"))?,
    )?;
    for (r, gain) in k.data.iter().enumerate() {
        let roots: Vec<_> = z.data[r * z.len..(r + 1) * z.len]
            .iter()
            .copied()
            .filter(|x| *x != C::from(f64::INFINITY))
            .collect();
        let coeff = polynomial(&roots, single, &mut coop).await?;
        let start = width - coeff.len();
        for (j, v) in coeff.into_iter().enumerate() {
            b[(start + j) * rows + r] = v * *gain;
        }
    }
    let b = publish(b, rows, width, single)?;
    if count < 2 {
        return Ok(b);
    }
    let n = a.len();
    Ok(Value::output_list(vec![b, publish(a, 1, n, single)?]))
}
