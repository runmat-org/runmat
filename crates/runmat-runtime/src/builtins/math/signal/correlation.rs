//! Linear pairwise correlation and periodic convolution on host samples.
use super::common::{
    complex_vector_to_value_with_dtype, keyword, parse_nonnegative_integer,
    real_vector_to_row_value, signal_error, window_tensor, SignalCooperation, WindowOptions,
    WindowOutputType, WindowSampling,
};
use crate::{call::BuiltinArguments, context::RuntimeContext, BuiltinResult, RuntimeError};
use num_complex::Complex64 as C;
use runmat_value::{NumericDType, Value};
use rustfft::FftPlanner;

fn invalid(name: &'static str, msg: &str) -> RuntimeError {
    signal_error(
        name,
        Some("RunMat:signal:InvalidInput"),
        format!("{name}: {msg}"),
    )
}

struct Samples {
    data: Vec<C>,
    len: usize,
    channels: usize,
    row: bool,
    complex: bool,
    single: bool,
}
impl Samples {
    async fn read(name: &'static str, v: &Value) -> BuiltinResult<Self> {
        let x = crate::gather_if_needed_async(v).await?;
        let complex = matches!(x, Value::Complex(..) | Value::ComplexTensor(_));
        let (data, shape, single): (Vec<C>, _, _) = match x {
            Value::Num(a) => (vec![a.into()], vec![1, 1], false),
            Value::Complex(a, b) => (vec![C::new(a, b)], vec![1, 1], false),
            Value::Tensor(t) if t.integer_storage().is_none() => (
                t.materialize_f64().into_iter().map(C::from).collect(),
                t.shape().to_vec(),
                t.as_f32_slice().is_some(),
            ),
            Value::ComplexTensor(t) if t.integer_storage().is_none() => (
                t.materialize_f64()
                    .into_iter()
                    .map(|(a, b)| C::new(a, b))
                    .collect(),
                t.shape().to_vec(),
                t.as_f32_slice().is_some(),
            ),
            _ => return Err(invalid(name, "expected single or double samples")),
        };
        if data.is_empty() || shape.iter().skip(2).any(|&n| n != 1) {
            return Err(invalid(
                name,
                "expected nonempty samples with at most two dimensions",
            ));
        }
        let row = shape.first() == Some(&1);
        let len = if row {
            data.len()
        } else {
            shape.first().copied().unwrap_or(1)
        };
        Ok(Self {
            channels: data.len() / len,
            len,
            row,
            data,
            complex,
            single,
        })
    }
    fn columns(&self) -> std::slice::ChunksExact<'_, C> {
        self.data.chunks_exact(self.len)
    }
    fn output(&self, y: &Self, mut result: Vec<C>, shape: Vec<usize>) -> BuiltinResult<Value> {
        let complex = self.complex || y.complex;
        if !complex {
            for z in &mut result {
                z.im = 0.;
            }
        }
        complex_vector_to_value_with_dtype(
            result,
            shape,
            complex,
            if self.single || y.single {
                NumericDType::F32
            } else {
                NumericDType::F64
            },
        )
    }
}

fn zeros(name: &'static str, n: usize) -> BuiltinResult<Vec<C>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| invalid(name, "requested result is too large"))?;
    v.resize(n, C::default());
    Ok(v)
}

fn option(name: &'static str, v: &Value) -> BuiltinResult<Option<String>> {
    keyword(v).map_err(|_| invalid(name, "invalid option text"))
}

#[runmat_macros::runtime_builtin(
    name = "rectwin",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::correlation"
)]
async fn rectwin_builtin(
    runtime: Option<RuntimeContext>,
    n: Value,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    let name = "rectwin";
    let err = || {
        invalid(
            name,
            "expected a nonnegative length and optional 'single' or 'double'",
        )
    };
    if rest.len() > 1 || crate::output_count::current_output_count().unwrap_or(1) > 1 {
        return Err(err());
    }
    let output_type = if let Some(arg) = rest.first() {
        match option(name, arg)?.as_deref() {
            Some("single") => WindowOutputType::Single,
            Some("double") => WindowOutputType::Double,
            _ => return Err(err()),
        }
    } else {
        WindowOutputType::Double
    };
    let len = super::common::scalar_length_arg(n).map_err(|_| err())?;
    let options = WindowOptions {
        len,
        sampling: WindowSampling::Symmetric,
        output_type,
    };
    window_tensor(
        options,
        |_, _| 1.,
        &mut SignalCooperation::new(runtime.as_ref(), name),
    )
    .await?
    .map_err(|_| invalid(name, "window allocation failed"))
}

// The inverse DFT of X*conj(Y) has negative lags at the end of the period.
fn spectral_product(a: &mut [C], b: &mut [C], correlation: bool, planner: &mut FftPlanner<f64>) {
    let n = a.len();
    let forward = planner.plan_fft_forward(n);
    forward.process(a);
    forward.process(b);
    for (x, y) in a.iter_mut().zip(b) {
        *x *= if correlation { y.conj() } else { *y };
        *x /= n as f64;
    }
    planner.plan_fft_inverse(n).process(a);
}

#[runmat_macros::runtime_builtin(
    name = "cconv",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::correlation"
)]
async fn cconv_builtin(
    runtime: Option<RuntimeContext>,
    x: Value,
    y: Value,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    let name = "cconv";
    if rest.len() > 1 || crate::output_count::current_output_count().unwrap_or(1) > 1 {
        return Err(invalid(
            name,
            "expected two vectors, optional period and one output",
        ));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        name,
        "periodic convolution requires host workspace",
    )?;
    let mut coop = SignalCooperation::new(runtime.as_ref(), name);
    coop.completed(0).await?;
    let x = Samples::read(name, &x).await?;
    let y = Samples::read(name, &y).await?;
    if x.channels != 1 || y.channels != 1 {
        return Err(invalid(name, "expected vectors"));
    }
    let n = match rest.first() {
        Some(v) => parse_nonnegative_integer(name, "period", v)?,
        None => x.len + y.len - 1,
    };
    if n == 0 {
        return Err(invalid(name, "period must be positive"));
    }
    let mut a = zeros(name, n)?;
    let mut b = zeros(name, n)?;
    for (src, dst) in [(&x.data, &mut a), (&y.data, &mut b)] {
        for (i, z) in src.iter().enumerate() {
            dst[i % n] += *z;
        }
        coop.completed(src.len() as u64).await?;
    }
    if n <= 64 {
        let mut out = zeros(name, n)?;
        for (i, z) in a.iter().enumerate() {
            for (j, w) in b.iter().enumerate() {
                out[(i + j) % n] += *z * *w;
            }
        }
        a = out;
    } else {
        spectral_product(&mut a, &mut b, false, &mut FftPlanner::new());
    }
    coop.completed(n as u64).await?;
    x.output(
        &y,
        a,
        if x.row && y.row {
            vec![1, n]
        } else {
            vec![n, 1]
        },
    )
}

fn correlate(
    x: &[C],
    y: &[C],
    out: &mut [C],
    scale: &str,
    planner: &mut FftPlanner<f64>,
) -> BuiltinResult<()> {
    let lag = out.len() / 2;
    let n = x.len().max(y.len());
    let lo = lag.min(y.len() - 1);
    let hi = lag.min(x.len() - 1);
    if n > 128 && (lo + hi + 1).saturating_mul(x.len().min(y.len())) > 32768 {
        let size = (x.len() + y.len() - 1).next_power_of_two();
        let mut a = zeros("xcorr", size)?;
        let mut b = zeros("xcorr", size)?;
        a[..x.len()].copy_from_slice(x);
        b[..y.len()].copy_from_slice(y);
        spectral_product(&mut a, &mut b, true, planner);
        out[lag - lo..lag].copy_from_slice(&a[size - lo..]);
        out[lag..=lag + hi].copy_from_slice(&a[..=hi]);
    } else {
        for (k, r) in out.iter_mut().enumerate().take(lag + hi + 1).skip(lag - lo) {
            *r = x[k.saturating_sub(lag)..]
                .iter()
                .zip(&y[lag.saturating_sub(k)..])
                .map(|(a, b)| *a * b.conj())
                .sum();
        }
    }
    let norm = |a: &[C]| a.iter().fold(0_f64, |acc, z| acc.hypot(z.norm()));
    match scale {
        "biased" => {
            for z in out {
                *z /= n as f64;
            }
        }
        "unbiased" => {
            for (i, z) in out.iter_mut().enumerate() {
                *z /= n.saturating_sub(i.abs_diff(lag)).max(1) as f64;
            }
        }
        "coeff" | "normalized" => {
            let factor = norm(x) * norm(y);
            for z in out {
                *z /= factor;
            }
        }
        _ => {}
    }
    Ok(())
}

#[runmat_macros::runtime_builtin(
    name = "xcorr",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::correlation"
)]
async fn xcorr_builtin(
    runtime: Option<RuntimeContext>,
    x: Value,
    rest: BuiltinArguments,
) -> BuiltinResult<Value> {
    let name = "xcorr";
    let count = crate::output_count::current_output_count().unwrap_or(1);
    let err = || {
        invalid(
            name,
            "expected samples, optional second vector, maximum lag and normalization",
        )
    };
    if rest.len() > 3 || count > 2 {
        return Err(err());
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        name,
        "correlation requires host workspace",
    )?;
    let mut coop = SignalCooperation::new(runtime.as_ref(), name);
    coop.completed(0).await?;
    let x = Samples::read(name, &x).await?;
    let mut args: Vec<_> = rest.iter().collect();
    let scale = args.last().map(|v| option(name, v)).transpose()?.flatten();
    if scale.is_some() {
        args.pop();
    }
    let scale = scale.as_deref().unwrap_or("none");
    if !matches!(
        scale,
        "none" | "biased" | "unbiased" | "normalized" | "coeff"
    ) || args.len() > 2
    {
        return Err(err());
    }
    let mut other = None;
    if let Some(&v) = args.first() {
        let empty = matches!(v,Value::Tensor(t) if t.shape().contains(&0));
        if empty {
            args.remove(0);
        } else if args.len() == 2
            || crate::builtins::common::tensor::scalar_f64_from_host_value(v)
                .ok()
                .flatten()
                .is_none()
        {
            let y = Samples::read(name, v).await?;
            if x.channels != 1 || y.channels != 1 {
                return Err(invalid(name, "two inputs must be vectors"));
            }
            if scale != "none" && x.len != y.len {
                return Err(invalid(name, "scaled correlation requires equal lengths"));
            }
            other = Some(y);
            args.remove(0);
        }
    }
    let y = other.as_ref().unwrap_or(&x);
    let lag = match args.first() {
        Some(v) => parse_nonnegative_integer(name, "maximum lag", v)?,
        None => x.len.max(y.len) - 1,
    };
    let width = lag
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .ok_or_else(err)?;
    let pairs = x.channels * y.channels;
    let mut result = zeros(name, width.checked_mul(pairs).ok_or_else(err)?)?;
    let mut planner = FftPlanner::new();
    for (a, row) in x.columns().zip(result.chunks_exact_mut(width * y.channels)) {
        for (b, col) in y.columns().zip(row.chunks_exact_mut(width)) {
            correlate(a, b, col, scale, &mut planner)?;
            coop.completed((width + x.len + y.len) as u64).await?;
        }
    }
    let value = x.output(
        y,
        result,
        if x.row {
            vec![1, width]
        } else {
            vec![width, pairs]
        },
    )?;
    if count == 2 {
        let lags = real_vector_to_row_value((0..width).map(|i| i as f64 - lag as f64).collect())?;
        Ok(Value::output_list(vec![value, lags]))
    } else {
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spectral_lags_match_direct_complex_products() {
        let x: Vec<_> = (0..267)
            .map(|i| C::new((i % 13) as f64, (i % 5) as f64))
            .collect();
        let y = &x[31..];
        let mut out = vec![C::default(); 601];
        correlate(&x, y, &mut out, "none", &mut FftPlanner::new()).unwrap();
        for (k, z) in out.into_iter().enumerate() {
            let expected: C = x
                .iter()
                .enumerate()
                .filter_map(|(i, a)| y.get((i + 300).checked_sub(k)?).map(|b| *a * b.conj()))
                .sum();
            assert!((z - expected).norm() < 1e-8);
        }
    }
}
