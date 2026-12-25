//! Native-precision terminal losses and adjoints for the shared network trace.
//!
//! Inputs and targets have already been aligned to one admitted semantic axis
//! plan. This module does no provider access and does not mutate a network.

use runmat_value::{NumericDType, NumericStorage, Tensor};

use crate::builtins::deep_learning::{
    deep_learning_error,
    model::{
        execution::host::{numeric::Real, softmax},
        plan::axes::AxisPlan,
    },
};
use crate::BuiltinResult;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PredictionDomain {
    Probabilities,
    Logits,
}

pub(super) struct LossResult {
    pub(super) value: f64,
    pub(super) output_gradient: Tensor,
}

/// The percentage of channel vectors (observations) whose largest score is
/// in the target's class channel: trainNetwork's training and validation
/// accuracy. The first channel wins a tie.
pub(super) fn accuracy(
    prediction: &Tensor,
    target: &Tensor,
    axes: &AxisPlan,
    function: &'static str,
) -> BuiltinResult<f64> {
    let geometry =
        softmax::ChannelGeometry::new(prediction, axes).map_err(|error| fail(function, error))?;
    if geometry.samples() == 0 {
        return Ok(f64::NAN);
    }
    let scores = prediction.materialize_f64();
    let targets = target.materialize_f64();
    let class = |values: &[f64], base: usize| {
        (0..geometry.channels()).fold(0, |best, channel| {
            if values[geometry.offset(base, channel)] > values[geometry.offset(base, best)] {
                channel
            } else {
                best
            }
        })
    };
    let correct = (0..geometry.samples())
        .filter(|&sample| {
            let base = geometry.base(sample);
            class(&scores, base) == class(&targets, base)
        })
        .count();
    Ok(100.0 * correct as f64 / geometry.samples() as f64)
}

fn fail(function: &'static str, detail: impl std::fmt::Display) -> crate::RuntimeError {
    deep_learning_error(function, format!("{function}: {detail}"))
}

fn matching(
    prediction: &Tensor,
    target: &Tensor,
    axes: &AxisPlan,
    function: &'static str,
) -> BuiltinResult<()> {
    if prediction.shape() != axes.shape()
        || target.shape() != axes.shape()
        || prediction.len() != axes.element_count()
        || target.len() != axes.element_count()
    {
        return Err(fail(
            function,
            "prediction and target must match admitted output axes",
        ));
    }
    if prediction.numeric_dtype() != target.numeric_dtype()
        || !matches!(
            prediction.numeric_dtype(),
            NumericDType::F32 | NumericDType::F64
        )
    {
        return Err(fail(
            function,
            "prediction and target must have matching single or double precision",
        ));
    }
    if prediction.is_empty() {
        return Err(fail(
            function,
            "training loss requires at least one output element",
        ));
    }
    Ok(())
}

/// Validate target values before initializer callbacks or random draws. The
/// terminal loss repeats its checks against the actual minibatch prediction;
/// this admission only moves target-owned failures ahead of those effects.
pub(super) fn admit_target(
    target: &Tensor,
    axes: &AxisPlan,
    classification: bool,
    function: &'static str,
) -> BuiltinResult<()> {
    if target.shape() != axes.shape() || target.len() != axes.element_count() {
        return Err(fail(
            function,
            "target differs from admitted output geometry",
        ));
    }
    match target.numeric_dtype() {
        NumericDType::F32 => admit_target_values(
            target.as_f32_slice().expect("admitted F32"),
            target,
            axes,
            classification,
            1.0e-5_f32,
            function,
        ),
        NumericDType::F64 => admit_target_values(
            target.as_f64_slice().expect("admitted F64"),
            target,
            axes,
            classification,
            1.0e-10,
            function,
        ),
        _ => Err(fail(function, "training target must be single or double")),
    }
}

fn admit_target_values<T: Real>(
    values: &[T],
    target: &Tensor,
    axes: &AxisPlan,
    classification: bool,
    tolerance: T,
    function: &'static str,
) -> BuiltinResult<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(fail(function, "training target must contain finite values"));
    }
    if !classification {
        return Ok(());
    }
    let geometry =
        softmax::ChannelGeometry::new(target, axes).map_err(|error| fail(function, error))?;
    for sample in 0..geometry.samples() {
        let base = geometry.base(sample);
        let mut sum = T::zero();
        for channel in 0..geometry.channels() {
            let value = values[geometry.offset(base, channel)];
            if value < T::zero() || value > T::one() {
                return Err(fail(function, "classification target must be in [0, 1]"));
            }
            sum += value;
        }
        if !sum.is_finite() || (sum - T::one()).abs() > tolerance {
            return Err(fail(
                function,
                "classification target probabilities must sum to one",
            ));
        }
    }
    Ok(())
}

/// Mean squared error over all output elements. The adjoint is expressed in
/// the prediction's native class, ready for the immutable shared trace.
pub(super) fn mse(
    prediction: &Tensor,
    target: &Tensor,
    axes: &AxisPlan,
    function: &'static str,
) -> BuiltinResult<LossResult> {
    matching(prediction, target, axes, function)?;
    let (value, storage) = match prediction.numeric_dtype() {
        NumericDType::F32 => {
            let (value, gradient) = mse_values(
                prediction.as_f32_slice().expect("admitted F32"),
                target.as_f32_slice().expect("admitted F32"),
                function,
            )?;
            (value as f64, NumericStorage::F32(gradient))
        }
        NumericDType::F64 => {
            let (value, gradient) = mse_values(
                prediction.as_f64_slice().expect("admitted F64"),
                target.as_f64_slice().expect("admitted F64"),
                function,
            )?;
            (value, NumericStorage::F64(gradient))
        }
        _ => unreachable!("admitted floating precision"),
    };
    Ok(LossResult {
        value,
        output_gradient: Tensor::from_numeric_storage(storage, prediction.shape().to_vec())
            .map_err(|error| fail(function, error))?,
    })
}

fn mse_values<T: Real>(
    prediction: &[T],
    target: &[T],
    function: &'static str,
) -> BuiltinResult<(T, Vec<T>)> {
    let divisor = T::from_f64(prediction.len() as f64);
    let mut sum = T::zero();
    let mut gradient = Vec::with_capacity(prediction.len());
    for (&estimate, &expected) in prediction.iter().zip(target) {
        if !estimate.is_finite() || !expected.is_finite() {
            return Err(fail(
                function,
                "training loss requires finite real predictions and targets",
            ));
        }
        let difference = estimate - expected;
        sum += difference * difference;
        gradient.push((T::one() + T::one()) * difference / divisor);
    }
    let value = sum / divisor;
    if !value.is_finite() || gradient.iter().any(|value| !value.is_finite()) {
        return Err(fail(
            function,
            "training loss or adjoint exceeds native precision",
        ));
    }
    Ok((value, gradient))
}

/// Cross entropy over each semantic channel vector. Targets are admitted
/// probability distributions (including one-hot targets). For logits the
/// shared channel-softmax kernel supplies stable probabilities; for a network
/// with a final softmax, the adjoint is with respect to those probabilities.
pub(super) fn crossentropy(
    prediction: &Tensor,
    target: &Tensor,
    axes: &AxisPlan,
    domain: PredictionDomain,
    function: &'static str,
) -> BuiltinResult<LossResult> {
    matching(prediction, target, axes, function)?;
    let geometry =
        softmax::ChannelGeometry::new(prediction, axes).map_err(|error| fail(function, error))?;
    if geometry.samples() == 0 {
        return Err(fail(
            function,
            "crossentropy requires at least one channel vector",
        ));
    }
    let probabilities = match domain {
        PredictionDomain::Probabilities => None,
        PredictionDomain::Logits => {
            Some(softmax::forward(prediction, axes).map_err(|error| fail(function, error))?)
        }
    };
    let values = probabilities.as_ref().unwrap_or(prediction);
    let (value, storage) = match prediction.numeric_dtype() {
        NumericDType::F32 => {
            let (value, gradient) = crossentropy_values(
                values.as_f32_slice().expect("admitted F32"),
                target.as_f32_slice().expect("admitted F32"),
                &geometry,
                domain,
                Tolerance::Single,
                function,
            )?;
            (value as f64, NumericStorage::F32(gradient))
        }
        NumericDType::F64 => {
            let (value, gradient) = crossentropy_values(
                values.as_f64_slice().expect("admitted F64"),
                target.as_f64_slice().expect("admitted F64"),
                &geometry,
                domain,
                Tolerance::Double,
                function,
            )?;
            (value, NumericStorage::F64(gradient))
        }
        _ => unreachable!("admitted floating precision"),
    };
    Ok(LossResult {
        value,
        output_gradient: Tensor::from_numeric_storage(storage, prediction.shape().to_vec())
            .map_err(|error| fail(function, error))?,
    })
}

enum Tolerance {
    Single,
    Double,
}

fn crossentropy_values<T: Real>(
    probability: &[T],
    target: &[T],
    geometry: &softmax::ChannelGeometry,
    domain: PredictionDomain,
    tolerance: Tolerance,
    function: &'static str,
) -> BuiltinResult<(T, Vec<T>)> {
    let one = T::one();
    let inverse_count = one / T::from_f64(geometry.samples() as f64);
    let tolerance = T::from_f64(match tolerance {
        Tolerance::Single => 1.0e-5,
        Tolerance::Double => 1.0e-10,
    });
    let mut value = T::zero();
    let mut gradient = vec![T::zero(); target.len()];
    for sample in 0..geometry.samples() {
        let base = geometry.base(sample);
        let mut target_sum = T::zero();
        let mut probability_sum = T::zero();
        for channel in 0..geometry.channels() {
            let index = geometry.offset(base, channel);
            let expected = target[index];
            let predicted = probability[index];
            if !expected.is_finite()
                || expected < T::zero()
                || expected > one
                || !predicted.is_finite()
                || predicted < T::zero()
                || predicted > one
            {
                return Err(fail(
                    function,
                    "crossentropy requires finite probabilities in [0, 1]",
                ));
            }
            target_sum += expected;
            probability_sum += predicted;
            if expected > T::zero() {
                if predicted <= T::zero() {
                    return Err(fail(
                        function,
                        "crossentropy is undefined for a positive target at zero probability",
                    ));
                }
                value += (T::zero() - expected * predicted.ln()) * inverse_count;
            }
            gradient[index] = match domain {
                PredictionDomain::Probabilities if expected > T::zero() => {
                    (T::zero() - expected / predicted) * inverse_count
                }
                PredictionDomain::Probabilities => T::zero(),
                PredictionDomain::Logits => (predicted - expected) * inverse_count,
            };
        }
        if (target_sum - one).abs() > tolerance || (probability_sum - one).abs() > tolerance {
            return Err(fail(function, "crossentropy channels must each sum to one"));
        }
    }
    if !value.is_finite() || gradient.iter().any(|entry| !entry.is_finite()) {
        return Err(fail(
            function,
            "crossentropy loss or adjoint exceeds native precision",
        ));
    }
    Ok((value, gradient))
}

#[cfg(test)]
mod tests;
