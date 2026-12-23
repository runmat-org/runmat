//! Add independent Gaussian samples using the same ordered stream as randn.
use super::common::{
    complex_vector_to_value_with_dtype, parse_scalar_f64, samples::invalid, SignalCooperation,
};
use crate::builtins::common::{arg_tokens::scalar_keyword_of, random};
use crate::{call::BuiltinArguments, context::RuntimeContext, BuiltinResult};
use runmat_builtins::AwgnUnits;
use runmat_value::{NumericDType, Tensor, Value};

const NAME: &str = "awgn";

async fn normals(
    runtime: Option<&RuntimeContext>,
    source: Option<&Value>,
    count: usize,
) -> BuiltinResult<Vec<f64>> {
    if let Some(input) = source {
        if matches!(input, Value::HandleObject(_)) {
            let args = BuiltinArguments::from_borrowed(
                &[input.clone(), Value::Num(count as f64), Value::Num(1.)],
                runtime,
            )?;
            let result = crate::builtins::stats::random::rng::stream::draw(&args, true).await?;
            return match result {
                Some(Value::Tensor(values)) => Ok(values.materialize_f64()),
                Some(Value::Num(x)) => Ok(vec![x]),
                _ => Err(invalid(NAME, "expected a RandStream or seed")),
            };
        }
        let seed = parse_scalar_f64(NAME, "seed", input)?;
        if seed.fract() != 0. || !(0.0..=u32::MAX as f64).contains(&seed) {
            return Err(invalid(NAME, "seed must be an unsigned 32-bit integer"));
        }
        let mut state = random::RandomState::seeded(seed as u64);
        state.prepare_mutation(runtime)?;
        let mut result = Vec::new();
        result
            .try_reserve_exact(count)
            .map_err(|_| invalid(NAME, "noise allocation failed"))?;
        let mut work = SignalCooperation::new(runtime, NAME);
        while result.len() < count {
            let n = (count - result.len()).min(4096);
            result.extend((0..n).map(|_| random::next_normal(&mut state)));
            work.completed(n as u64).await?;
        }
        return Ok(result);
    }
    let mut turn = random::acquire_turn(runtime, NAME).await?;
    if let Some(ctx) = runtime {
        let mut budget = crate::execution::CpuCooperationBudget::new(
            ctx.execution().clone(),
            ctx.cancellation(),
        );
        random::generate_normal_cooperative(&mut turn, count, NAME, runtime, &mut budget).await
    } else {
        random::generate_normal(&mut turn, count, NAME)
    }
}

#[runmat_macros::runtime_builtin(
    name = "awgn",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::signal::awgn"
)]
async fn awgn_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let form = runmat_builtins::AWGN_CATALOG_ENTRY.descriptor;
    let outputs = crate::output_count::current_output_count().unwrap_or(1);
    if !form
        .output_limit(Some(args.len()))
        .is_some_and(|k| outputs <= k)
    {
        return Err(invalid(NAME,"expected signal, SNR, optional power, stream or seed and units, and at most two outputs"));
    }
    let runtime = runtime.as_ref();
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        NAME,
        "noise generation needs host storage",
    )?;
    let (linear, end) = if args.len() >= 4 {
        match scalar_keyword_of(&args[args.len() - 1], NAME)?.as_deref() {
            Some(text) => (
                AwgnUnits::parse(text)
                    .ok_or_else(|| invalid(NAME, "power units must be dB or linear"))?
                    == AwgnUnits::Linear,
                args.len() - 1,
            ),
            None if args.len() == 4 => (false, 4),
            _ => return Err(invalid(NAME, "power units must be dB or linear")),
        }
    } else {
        (false, args.len())
    };
    let source = (end == 4).then(|| &args[3]);
    let (mut data, shape, single, complex) =
        super::common::samples::sample_data(NAME, &args[0]).await?;
    if data.is_empty() || shape.iter().skip(3).any(|n| *n != 1) {
        return Err(invalid(
            NAME,
            "expected a nonempty signal with at most three dimensions",
        ));
    }
    let batches = shape.get(2).copied().unwrap_or(1);
    let (ratios, ratio_shape) = match &args[1] {
        Value::Tensor(t)
            if t.integer_storage().is_none()
                && t.shape().iter().filter(|n| **n > 1).count() <= 1 =>
        {
            (t.materialize_f64(), t.shape().to_vec())
        }
        v => (vec![parse_scalar_f64(NAME, "snr", v)?], vec![1, 1]),
    };
    if ratios.len() != 1 && ratios.len() != batches {
        return Err(invalid(NAME, "supply one SNR or one value per batch"));
    }
    let mut coop = SignalCooperation::new(runtime, NAME);
    let power = match args.get(2) {
        None => 0.,
        Some(value) if scalar_keyword_of(value, NAME)?.as_deref() == Some("measured") => {
            if ratios.len() != 1 {
                return Err(invalid(NAME, "measured power requires scalar SNR"));
            }
            // Scale before squaring to avoid overflowing the sum of squares.
            let mut scale = 0.0_f64;
            let mut sum = 0.0;
            for chunk in data.chunks(4096) {
                for x in chunk {
                    let a = x.norm();
                    if !a.is_finite() {
                        return Err(invalid(NAME, "cannot measure nonfinite samples"));
                    }
                    if a > scale {
                        sum = 1. + sum * (scale / a).powi(2);
                        scale = a;
                    } else if scale != 0. {
                        sum += (a / scale).powi(2);
                    }
                }
                coop.completed(chunk.len() as u64).await?;
            }
            let rms = scale * (sum / data.len() as f64).sqrt();
            if linear {
                rms * rms
            } else {
                20. * rms.log10()
            }
        }
        Some(v) => parse_scalar_f64(NAME, "power", v)?,
    };
    let mut variances = ratios;
    for r in &mut variances {
        if !r.is_finite() || linear && (*r <= 0. || power < 0.) {
            return Err(invalid(
                NAME,
                "expected finite SNR, positive linear ratio and nonnegative power",
            ));
        }
        *r = if linear {
            power / *r
        } else {
            10f64.powf((power - *r) / 10.)
        };
        if !r.is_finite() {
            return Err(invalid(NAME, "noise variance exceeds numeric range"));
        }
    }
    let width = if complex { 2 } else { 1 };
    let count = data
        .len()
        .checked_mul(width)
        .ok_or_else(|| invalid(NAME, "noise length overflow"))?;
    let noise = normals(runtime, source, count).await?;
    if noise.len() != count {
        return Err(invalid(
            NAME,
            "normal generator returned an unexpected number of samples",
        ));
    }
    let step = data.len() / variances.len();
    for (batch, variance) in variances.iter().enumerate() {
        let scale = (variance / width as f64).sqrt();
        for (i, x) in data[batch * step..(batch + 1) * step]
            .iter_mut()
            .enumerate()
        {
            let offset = (batch * step + i) * width;
            x.re += noise[offset] * scale;
            if complex {
                x.im += noise[offset + 1] * scale;
            }
            if i % 4096 == 4095 {
                coop.completed(4096).await?;
            }
        }
        coop.completed((step % 4096) as u64).await?;
    }
    let result = complex_vector_to_value_with_dtype(
        data,
        shape,
        complex,
        if single {
            NumericDType::F32
        } else {
            NumericDType::F64
        },
    )?;
    if outputs < 2 {
        return Ok(result);
    }
    let var = if variances.len() == 1 {
        Value::Num(variances[0])
    } else {
        Value::Tensor(
            Tensor::new(variances, ratio_shape).map_err(|_| invalid(NAME, "invalid SNR shape"))?,
        )
    };
    Ok(Value::output_list(vec![result, var]))
}
