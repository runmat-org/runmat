//! `ctc`: connectionist temporal classification loss between unaligned
//! sequences (R2026a dlarray method). The loss is `-log p(targets|Y)` per
//! observation from the forward-backward recursion over the blank-extended
//! target, averaged over the batch. Inside `dlfeval` the derivative with
//! respect to Y is recorded on the tape as a local derivative.

use super::*;

const FUNCTION: &str = "ctc";

fn fail(message: impl std::fmt::Display) -> crate::RuntimeError {
    deep_learning_error(FUNCTION, format!("{FUNCTION}: {message}"))
}

fn is_dlarray(value: &Value) -> bool {
    matches!(value, Value::Object(object) if object.class_name().is(runmat_types::standard::DL_ARRAY))
}

/// Mask values as a flat array the size of `len` (logical, numeric or dlarray).
fn mask_data(value: &Value, len: usize, label: &str) -> BuiltinResult<Vec<f64>> {
    let data = match value {
        Value::Object(object) if object.class_name().is(runmat_types::standard::DL_ARRAY) => {
            let data = object
                .properties()
                .get("Data")
                .ok_or_else(|| fail("dlarray is missing Data"))?;
            return mask_data(data, len, label);
        }
        Value::Bool(flag) => vec![f64::from(u8::from(*flag))],
        Value::LogicalArray(array) => array.data.iter().map(|value| f64::from(*value)).collect(),
        Value::Num(n) => vec![*n],
        Value::Tensor(tensor) => tensor::tensor_values_f64(tensor),
        _ => {
            return Err(fail(format!(
                "{label} must be a logical, numeric or dlarray array"
            )))
        }
    };
    if data.len() != len {
        return Err(fail(format!("{label} must be the same size as its data")));
    }
    Ok(data)
}

fn extent(shape: &[usize], axis: Option<usize>) -> usize {
    axis.map_or(1, |axis| shape.get(axis).copied().unwrap_or(1))
}

fn log_sum_exp(values: &[f64]) -> f64 {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return max;
    }
    max + values.iter().map(|v| (v - max).exp()).sum::<f64>().ln()
}

/// One observation: the negative log likelihood and its gradient with respect
/// to each `probabilities[t][k]`.
fn observation_loss(
    probabilities: &[Vec<f64>],
    labels: &[usize],
    blank: usize,
) -> (f64, Vec<Vec<f64>>) {
    let steps = probabilities.len();
    let classes = probabilities.first().map_or(0, Vec::len);
    let extended: Vec<usize> = std::iter::once(blank)
        .chain(labels.iter().flat_map(|&label| [label, blank]))
        .collect();
    let states = extended.len();
    let log_y = |t: usize, k: usize| probabilities[t][k].max(f64::MIN_POSITIVE).ln();
    let skip = |s: usize| s >= 2 && extended[s] != blank && extended[s] != extended[s - 2];
    let mut alpha = vec![vec![f64::NEG_INFINITY; states]; steps];
    let mut beta = vec![vec![f64::NEG_INFINITY; states]; steps];
    if steps == 0 {
        let loss = if labels.is_empty() {
            0.0
        } else {
            f64::INFINITY
        };
        return (loss, Vec::new());
    }
    alpha[0][0] = log_y(0, extended[0]);
    if states > 1 {
        alpha[0][1] = log_y(0, extended[1]);
    }
    for t in 1..steps {
        for s in 0..states {
            let mut terms = vec![alpha[t - 1][s]];
            if s >= 1 {
                terms.push(alpha[t - 1][s - 1]);
            }
            if skip(s) {
                terms.push(alpha[t - 1][s - 2]);
            }
            alpha[t][s] = log_sum_exp(&terms) + log_y(t, extended[s]);
        }
    }
    let last = steps - 1;
    beta[last][states - 1] = log_y(last, extended[states - 1]);
    if states > 1 {
        beta[last][states - 2] = log_y(last, extended[states - 2]);
    }
    for t in (0..last).rev() {
        for s in 0..states {
            let mut terms = vec![beta[t + 1][s]];
            if s + 1 < states {
                terms.push(beta[t + 1][s + 1]);
            }
            if s + 2 < states && skip(s + 2) {
                terms.push(beta[t + 1][s + 2]);
            }
            beta[t][s] = log_sum_exp(&terms) + log_y(t, extended[s]);
        }
    }
    let tail: Vec<f64> = alpha[last][states.saturating_sub(2)..].to_vec();
    let log_p = log_sum_exp(&tail);
    let mut gradient = vec![vec![0.0; classes]; steps];
    if log_p.is_finite() {
        for t in 0..steps {
            for k in 0..classes {
                let terms: Vec<f64> = (0..states)
                    .filter(|&s| extended[s] == k)
                    .map(|s| alpha[t][s] + beta[t][s])
                    .collect();
                if terms.is_empty() {
                    continue;
                }
                // alpha and beta both include y(t,k), so the paths through
                // (t,k) sum to alpha*beta/y and their derivative is alpha*beta/y^2.
                let y = probabilities[t][k].max(f64::MIN_POSITIVE);
                let occupancy = (log_sum_exp(&terms) - log_p).exp();
                gradient[t][k] = -occupancy / (y * y);
            }
        }
    }
    (-log_p, gradient)
}

#[runtime_builtin(
    name = "ctc",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::deep_learning::losses"
)]
pub(super) async fn ctc_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    predictions: Value,
    targets: Value,
    y_mask: Value,
    targets_mask: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::super::errors::admit_single_output(FUNCTION, &runmat_builtins::LOSS_INVALID_INPUT)?;
    if ![&predictions, &targets, &y_mask, &targets_mask]
        .into_iter()
        .any(is_dlarray)
    {
        return Err(fail("Y, targets, YMask or targetsMask must be a dlarray"));
    }
    let inputs = [predictions, targets, y_mask, targets_mask];
    let inputs = crate::call::BuiltinArguments::from_borrowed(&inputs, runtime.as_ref())?;
    let mut inputs = gather_args(inputs, runtime.as_ref()).await?;
    let prediction_input = inputs.pop_front().expect("Y");
    let target_input = inputs.pop_front().expect("targets");
    let y_mask = inputs.pop_front().expect("YMask");
    let targets_mask = inputs.pop_front().expect("targetsMask");
    let args = gather_args(rest, runtime.as_ref()).await?;
    if !args.len().is_multiple_of(2) {
        return Err(fail("name-value options must be paired"));
    }
    let mut blank_option = None;
    let mut data_format = None;
    for pair in args.view().chunks_exact(2) {
        let name = scalar_text(&pair[0], FUNCTION)?;
        if name.eq_ignore_ascii_case("BlankIndex") {
            blank_option = Some(pair[1].clone());
        } else if name.eq_ignore_ascii_case("DataFormat") {
            data_format = Some(scalar_text(&pair[1], FUNCTION)?);
        } else {
            return Err(fail(format!("unsupported option '{name}'")));
        }
    }
    let y = LossPayload::parse(&prediction_input, "Y", FUNCTION)?;
    let t = LossPayload::parse(&target_input, "targets", FUNCTION)?;
    let format = parse_loss_format(data_format.as_deref(), &y.shape, "DataFormat", FUNCTION)?;
    let layout = y
        .format_or_default(format.as_ref())
        .ok_or_else(|| fail("DataFormat is required when Y is not a formatted dlarray"))?;
    let (channel_axis, batch_axis, time_axis) = (
        layout.index(Axis::Channel),
        layout.index(Axis::Batch),
        layout.index(Axis::Time),
    );
    if channel_axis.is_none() || batch_axis.is_none() || time_axis.is_none() {
        return Err(fail("Y must have 'C', 'B' and 'T' dimensions"));
    }
    let classes = extent(&y.shape, channel_axis);
    let batch = extent(&y.shape, batch_axis);
    let steps = extent(&y.shape, time_axis);
    let strides = column_major_strides(&y.shape);
    let stride = |axis: Option<usize>| {
        axis.and_then(|axis| strides.get(axis).copied())
            .unwrap_or(0)
    };
    let (c_stride, b_stride, t_stride) =
        (stride(channel_axis), stride(batch_axis), stride(time_axis));
    let y_index = |k: usize, b: usize, s: usize| k * c_stride + b * b_stride + s * t_stride;
    let blank = match &blank_option {
        None => 0,
        Some(value) => match scalar_text(value, FUNCTION) {
            Ok(text) if text.eq_ignore_ascii_case("last") => classes - 1,
            Ok(text) => return Err(fail(format!("unsupported BlankIndex '{text}'"))),
            Err(_) => {
                let index = numeric_scalar(value, FUNCTION, "BlankIndex")?;
                if index.fract() != 0.0 || index < 1.0 || index > classes as f64 {
                    return Err(fail(
                        "BlankIndex must be an integer from 1 to the number of channels",
                    ));
                }
                index as usize - 1
            }
        },
    };
    // Targets: observations by time steps (formatted, or B-by-T when unformatted).
    let (tb_axis, tt_axis) = match &t.format {
        Some(layout) => (layout.index(Axis::Batch), layout.index(Axis::Time)),
        None => (Some(0), Some(1)),
    };
    if extent(&t.shape, tb_axis) != batch {
        return Err(fail(
            "targets must have the same number of observations as Y",
        ));
    }
    let target_steps = extent(&t.shape, tt_axis);
    let target_strides = column_major_strides(&t.shape);
    let target_stride = |axis: Option<usize>| {
        axis.and_then(|axis| target_strides.get(axis).copied())
            .unwrap_or(0)
    };
    let (tb_stride, tt_stride) = (target_stride(tb_axis), target_stride(tt_axis));
    let y_mask = mask_data(&y_mask, y.data.len(), "YMask")?;
    let targets_mask = mask_data(&targets_mask, t.data.len(), "targetsMask")?;
    let mut total = 0.0;
    let mut derivative = vec![0.0; y.data.len()];
    for b in 0..batch {
        let mut frames = Vec::new();
        for s in 0..steps {
            let included: Vec<bool> = (0..classes)
                .map(|k| y_mask[y_index(k, b, s)] != 0.0)
                .collect();
            if included.iter().any(|&on| on) != included.iter().all(|&on| on) {
                return Err(fail(
                    "YMask must be all ones or all zeros across the channels of each time step",
                ));
            }
            if included[0] {
                frames.push(s);
            }
        }
        let mut labels = Vec::new();
        for s in 0..target_steps {
            let index = b * tb_stride + s * tt_stride;
            if targets_mask[index] == 0.0 {
                continue;
            }
            let label = t.data[index];
            if label.fract() != 0.0 || label < 1.0 || label > classes as f64 {
                return Err(fail(
                    "targets must be integers from 1 to the number of channels of Y",
                ));
            }
            let label = label as usize - 1;
            if label == blank {
                return Err(fail("targets must not contain the blank index"));
            }
            labels.push(label);
        }
        let probabilities: Vec<Vec<f64>> = frames
            .iter()
            .map(|&s| (0..classes).map(|k| y.data[y_index(k, b, s)]).collect())
            .collect();
        let (loss, gradient) = observation_loss(&probabilities, &labels, blank);
        total += loss;
        for (frame, &s) in frames.iter().enumerate() {
            for k in 0..classes {
                derivative[y_index(k, b, s)] = gradient[frame][k] / batch as f64;
            }
        }
    }
    let loss = total / batch as f64;
    if let Some(traced) = super::super::autodiff::traced_local_derivative_output(
        &prediction_input,
        vec![loss],
        vec![1, 1],
        y.dtype,
        String::new(),
        true,
        || Ok(derivative),
        FUNCTION,
    )? {
        return Ok(traced);
    }
    LossPayload { dlarray: true, ..y }.materialize_scalar(loss)
}
