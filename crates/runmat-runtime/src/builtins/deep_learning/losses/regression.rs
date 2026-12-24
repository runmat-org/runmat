//! Regression losses on deep-learning arrays: `mse`, `l1loss`, `l2loss` and
//! `huber` (R2026a). They share the payload, weight, mask, format and
//! normalization helpers of the losses module; inside `dlfeval` each one
//! records its elementwise derivative on the tape as a local derivative.

use super::*;

/// The elementwise term of one regression loss.
#[derive(Clone, Copy)]
pub(super) enum RegressionLoss {
    /// `mse`: half squared error, normalized by the number of observations.
    HalfSquared,
    /// `l1loss`: absolute error.
    Absolute,
    /// `l2loss`: squared error.
    Squared,
    /// `huber`: quadratic up to the transition point, linear beyond it.
    Huber,
}

impl RegressionLoss {
    fn term(self, difference: f64, transition: f64) -> f64 {
        match self {
            Self::HalfSquared => 0.5 * difference * difference,
            Self::Absolute => difference.abs(),
            Self::Squared => difference * difference,
            Self::Huber if difference.abs() <= transition => 0.5 * difference * difference,
            Self::Huber => transition * difference.abs() - 0.5 * transition * transition,
        }
    }

    /// d(term)/d(prediction).
    fn derivative(self, difference: f64, transition: f64) -> f64 {
        let sign = if difference > 0.0 {
            1.0
        } else if difference < 0.0 {
            -1.0
        } else {
            0.0
        };
        match self {
            Self::HalfSquared => difference,
            Self::Absolute => sign,
            Self::Squared => 2.0 * difference,
            Self::Huber if difference.abs() <= transition => difference,
            Self::Huber => transition * sign,
        }
    }

    /// The name-value options the function documents.
    fn options(self) -> &'static [&'static str] {
        match self {
            Self::HalfSquared => &["DataFormat"],
            Self::Absolute | Self::Squared => &[
                "Mask",
                "Reduction",
                "NormalizationFactor",
                "DataFormat",
                "WeightsFormat",
            ],
            Self::Huber => &[
                "TransitionPoint",
                "Mask",
                "Reduction",
                "NormalizationFactor",
                "DataFormat",
                "WeightsFormat",
            ],
        }
    }

    fn takes_weights(self) -> bool {
        !matches!(self, Self::HalfSquared)
    }
}

fn is_dlarray(value: &Value) -> bool {
    matches!(value, Value::Object(object) if object.class_name().is(runmat_types::standard::DL_ARRAY))
}

pub(super) async fn regression_loss(
    runtime: Option<crate::context::RuntimeContext>,
    function: &'static str,
    kind: RegressionLoss,
    predictions: Value,
    targets: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::super::errors::admit_single_output(function, &runmat_builtins::LOSS_INVALID_INPUT)?;
    let is_option = |value: &Value| {
        scalar_text(value, function).is_ok_and(|name| {
            kind.options()
                .iter()
                .any(|option| option.eq_ignore_ascii_case(&name))
        })
    };
    let positional_weights =
        kind.takes_weights() && rest.first().is_some_and(|value| !is_option(value));
    let has_dlarray = is_dlarray(&predictions)
        || is_dlarray(&targets)
        || (positional_weights && is_dlarray(&rest[0]));
    if !has_dlarray {
        return Err(deep_learning_error(
            function,
            format!("{function}: Y or targets must be a dlarray"),
        ));
    }
    let gathered = [predictions, targets];
    let gathered = crate::call::BuiltinArguments::from_borrowed(&gathered, runtime.as_ref())?;
    let mut gathered = gather_args(gathered, runtime.as_ref()).await?;
    let prediction_input = gathered.pop_front().expect("prediction slot");
    let target_input = gathered.pop_front().expect("target slot");
    let mut args = gather_args(rest, runtime.as_ref()).await?;
    let predictions = LossPayload::parse(&prediction_input, "predictions", function)?;
    let targets = LossPayload::parse(&target_input, "targets", function)?;
    if predictions.data.is_empty() {
        return Err(deep_learning_error(
            function,
            format!("{function}: Y and targets must not be empty"),
        ));
    }
    let weights = if positional_weights {
        Some(LossWeights::parse(
            &args.pop_front().expect("positional weights"),
            "weights",
            function,
        )?)
    } else {
        None
    };
    let names = super::options::loss_option_names(
        function,
        2 + usize::from(positional_weights),
        args.len(),
    )?;
    let mut parsed = ParsedLossOptions::from_names(args.view(), function, names)?;
    let transition = match parsed.remove_unknown("TransitionPoint") {
        Some(value) if matches!(kind, RegressionLoss::Huber) => {
            let transition = numeric_scalar(&value, function, "TransitionPoint")?;
            if !(transition > 0.0 && transition.is_finite()) {
                return Err(deep_learning_error(
                    function,
                    format!("{function}: TransitionPoint must be a positive finite scalar"),
                ));
            }
            transition
        }
        Some(_) => {
            return Err(deep_learning_error(
                function,
                format!("{function}: unsupported option 'TransitionPoint'"),
            ))
        }
        None => 1.0,
    };
    let mut take = |key: OptionKey| {
        if kind
            .options()
            .iter()
            .any(|option| option.eq_ignore_ascii_case(key.canonical_name()))
        {
            parsed.remove(key)
        } else {
            None
        }
    };
    let data_format = take(OptionKey::DataFormat)
        .map(|value| scalar_text(&value, function))
        .transpose()?;
    let reduction = take(OptionKey::Reduction)
        .map(|value| parse_reduction(&value, function))
        .transpose()?
        .unwrap_or(CrossentropyReduction::Sum);
    let normalization = take(OptionKey::NormalizationFactor)
        .map(|value| NormalizationFactor::parse(&value, function))
        .transpose()?
        .unwrap_or(NormalizationFactor::Named(NormalizationMode::BatchSize));
    let weights_format = take(OptionKey::WeightsFormat)
        .map(|value| scalar_text(&value, function))
        .transpose()?;
    let mask = take(OptionKey::Mask)
        .map(|value| LossMask::parse(&value, &predictions))
        .transpose()?;
    if let Some(first) = parsed.unsupported_name() {
        return Err(deep_learning_error(
            function,
            format!("{function}: unsupported option '{first}'"),
        ));
    }
    let data_format = parse_loss_format(
        data_format.as_deref(),
        &predictions.shape,
        "DataFormat",
        function,
    )?;
    if predictions.format.is_none() && data_format.is_none() {
        return Err(deep_learning_error(
            function,
            format!("{function}: DataFormat is required when Y is not a formatted dlarray"),
        ));
    }
    if predictions.data.len() != targets.data.len() {
        return Err(deep_learning_error(
            function,
            format!("{function}: Y and targets must be the same size"),
        ));
    }
    require_loss_payload_compatible(&predictions, &targets, data_format.as_ref())?;
    if matches!(
        normalization,
        NormalizationFactor::Named(NormalizationMode::MaskIncluded)
    ) && mask.is_none()
    {
        return Err(deep_learning_error(
            function,
            format!("{function}: NormalizationFactor \"mask-included\" requires Mask"),
        ));
    }
    let mask = match mask {
        Some(mask) => mask.data,
        None => vec![1.0; predictions.data.len()],
    };
    let weights = match &weights {
        Some(weights) => {
            let weights_format = parse_loss_format(
                weights_format.as_deref(),
                &weights.shape,
                "WeightsFormat",
                function,
            )?;
            weights.materialize(&predictions, data_format.as_ref(), weights_format.as_ref())?
        }
        None => vec![1.0; predictions.data.len()],
    };
    let differences: Vec<f64> = predictions
        .data
        .iter()
        .zip(&targets.data)
        .map(|(y, t)| y - t)
        .collect();
    let losses: Vec<f64> = differences
        .iter()
        .enumerate()
        .map(|(idx, d)| kind.term(*d, transition) * weights[idx] * mask[idx])
        .collect();
    let local_derivative = |coefficients: Option<Vec<f64>>| -> BuiltinResult<Vec<f64>> {
        Ok(differences
            .iter()
            .enumerate()
            .map(|(idx, d)| {
                let scale = coefficients.as_ref().map_or(1.0, |entries| entries[idx]);
                kind.derivative(*d, transition) * weights[idx] * mask[idx] * scale
            })
            .collect())
    };
    match reduction {
        CrossentropyReduction::Sum => {
            let format = data_format.as_ref();
            let loss = normalization.reduce(&predictions, &losses, &mask, format)?;
            if let Some(traced) = super::super::autodiff::traced_local_derivative_output(
                &prediction_input,
                vec![loss],
                vec![1, 1],
                predictions.dtype,
                String::new(),
                true,
                || {
                    local_derivative(Some(normalization.coefficients(
                        &predictions,
                        &mask,
                        format,
                    )?))
                },
                function,
            )? {
                return Ok(traced);
            }
            if predictions.dlarray || targets.dlarray {
                LossPayload {
                    dlarray: true,
                    ..predictions
                }
                .materialize_scalar(loss)
            } else {
                predictions.materialize_scalar(loss)
            }
        }
        CrossentropyReduction::None => {
            if let Some(traced) = super::super::autodiff::traced_local_derivative_output(
                &prediction_input,
                losses.clone(),
                predictions.shape.clone(),
                predictions.dtype,
                String::new(),
                false,
                || local_derivative(None),
                function,
            )? {
                return Ok(traced);
            }
            LossPayload {
                dlarray: true,
                ..predictions
            }
            .materialize_array(losses, false)
        }
    }
}

#[rustfmt::skip]
macro_rules! regression_builtin {
    ($function:ident, $name:literal, $kind:ident) => {
        #[runtime_builtin(
            name = $name,
            binding_variant = "default",
            context = true,
            builtin_path = "crate::builtins::deep_learning::losses"
        )]
        pub(super) async fn $function(
            runtime: Option<crate::context::RuntimeContext>,
            predictions: Value,
            targets: Value,
            rest: crate::call::BuiltinArguments,
        ) -> BuiltinResult<Value> {
            regression_loss(
                runtime,
                $name,
                RegressionLoss::$kind,
                predictions,
                targets,
                rest,
            )
            .await
        }
    };
}

regression_builtin!(mse_builtin, "mse", HalfSquared);
regression_builtin!(l1loss_builtin, "l1loss", Absolute);
regression_builtin!(l2loss_builtin, "l2loss", Squared);
regression_builtin!(huber_builtin, "huber", Huber);
