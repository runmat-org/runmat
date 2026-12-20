//! Typed, effect-free per-learnable training-factor admission.

#[cfg(test)]
use crate::builtins::deep_learning::arguments::DeepLearningObjectEdit as _;
use std::collections::HashMap;

use runmat_builtins::{DeepLearningLayerKind, DeepLearningLayerOption as O};
use runmat_value::{ObjectInstance, Value};

use crate::builtins::deep_learning::{
    deep_learning_error,
    model::{
        execution::host::{numeric::Real, recurrent::RecurrentGateRows},
        parameters::{self, ParameterKey, ParameterRole, ParameterShape},
    },
    numeric_values,
};
use crate::BuiltinResult;

fn fail(function: &'static str, detail: impl std::fmt::Display) -> crate::RuntimeError {
    deep_learning_error(function, format!("{function}: {detail}"))
}

#[derive(Clone, Copy, Debug)]
enum FactorValues {
    Uniform(f64),
    RecurrentGates([f64; 8]),
}

impl FactorValues {
    fn at_slot(self, slot: usize) -> f64 {
        match self {
            Self::Uniform(value) => value,
            Self::RecurrentGates(values) => values[slot],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Factors {
    learning: FactorValues,
    l2: FactorValues,
    gate_rows: Option<RecurrentGateRows>,
}

impl Factors {
    #[cfg(test)]
    pub(super) fn uniform(learning: f64, l2: f64) -> Self {
        Self {
            learning: FactorValues::Uniform(learning),
            l2: FactorValues::Uniform(l2),
            gate_rows: None,
        }
    }

    pub(super) fn native<T: Real>(
        self,
        learn_rate: f64,
        l2_regularization: f64,
        function: &'static str,
    ) -> BuiltinResult<NativeFactors<T>> {
        let mut rates = [T::zero(); 8];
        let mut regularization = [T::zero(); 8];
        let count = self.gate_rows.map_or(1, RecurrentGateRows::factor_count);
        for slot in 0..count {
            rates[slot] = T::from_f64(learn_rate * self.learning.at_slot(slot));
            regularization[slot] = T::from_f64(l2_regularization * self.l2.at_slot(slot));
            if !rates[slot].is_finite()
                || rates[slot] < T::zero()
                || !regularization[slot].is_finite()
                || regularization[slot] < T::zero()
            {
                return Err(fail(
                    function,
                    "effective training factors exceed parameter precision",
                ));
            }
        }
        Ok(NativeFactors {
            rates,
            regularization,
            gate_rows: self.gate_rows,
        })
    }
}

pub(super) struct NativeFactors<T> {
    rates: [T; 8],
    regularization: [T; 8],
    gate_rows: Option<RecurrentGateRows>,
}

impl<T: Copy> NativeFactors<T> {
    pub(super) fn at(&self, index: usize) -> (T, T) {
        let slot = self.gate_rows.map_or(0, |rows| rows.factor_index(index));
        (self.rates[slot], self.regularization[slot])
    }
}

pub(super) struct FactorPlan {
    values: HashMap<ParameterKey, Factors>,
}

fn options(role: ParameterRole) -> (O, O) {
    use ParameterRole as R;
    match role {
        R::Weights => (O::WeightLearnRateFactor, O::WeightL2Factor),
        R::InputWeights => (O::InputWeightsLearnRateFactor, O::InputWeightsL2Factor),
        R::RecurrentWeights => (
            O::RecurrentWeightsLearnRateFactor,
            O::RecurrentWeightsL2Factor,
        ),
        R::Bias => (O::BiasLearnRateFactor, O::BiasL2Factor),
        R::Scale => (O::ScaleLearnRateFactor, O::ScaleL2Factor),
        R::Offset => (O::OffsetLearnRateFactor, O::OffsetL2Factor),
        // Imported PReLU layers carry no factor options and run inference
        // only (the host planner rejects training through them first), so
        // they read the weight factors, which are absent and keep defaults.
        R::Alpha => (O::WeightLearnRateFactor, O::WeightL2Factor),
        R::Attention(part) if part.is_bias() => (O::BiasLearnRateFactor, O::BiasL2Factor),
        R::Attention(_) => (O::WeightLearnRateFactor, O::WeightL2Factor),
    }
}

fn decode(
    layer: &ObjectInstance,
    option: O,
    default: f64,
    gate_rows: Option<RecurrentGateRows>,
    gate_count: usize,
    function: &'static str,
) -> BuiltinResult<FactorValues> {
    let mut found = None;
    for (name, value) in layer.properties() {
        if O::from_name(name) != Some(option) {
            continue;
        }
        if found.is_some() {
            return Err(fail(
                function,
                format!("{} is specified more than once", option.canonical_name()),
            ));
        }
        let decoded = numeric_values(value, function, option.canonical_name())?;
        if decoded.is_empty()
            || decoded
                .iter()
                .any(|factor| !factor.is_finite() || *factor < 0.0)
        {
            return Err(fail(
                function,
                format!(
                    "{} must contain finite nonnegative factors",
                    option.canonical_name()
                ),
            ));
        }
        let factor = if decoded.len() == 1 {
            FactorValues::Uniform(decoded[0])
        } else {
            let valid_shape = matches!(value, Value::Tensor(tensor) if tensor.shape() == [1, gate_count].as_slice());
            if gate_rows.is_none() || decoded.len() != gate_count || !valid_shape {
                return Err(fail(
                    function,
                    format!(
                        "{} must be a finite nonnegative scalar or a 1-by-{gate_count} recurrent gate vector",
                        option.canonical_name()
                    ),
                ));
            }
            let mut values = [0.0; 8];
            values[..gate_count].copy_from_slice(&decoded);
            FactorValues::RecurrentGates(values)
        };
        found = Some(factor);
    }
    Ok(found.unwrap_or(FactorValues::Uniform(default)))
}

fn recurrent_geometry(
    layer: &ObjectInstance,
    kind: DeepLearningLayerKind,
    role: ParameterRole,
    shape: &ParameterShape,
    function: &'static str,
) -> BuiltinResult<(Option<RecurrentGateRows>, usize)> {
    let Some(gate_count) = kind.recurrent_gate_count() else {
        return Ok((None, 0));
    };
    if !matches!(
        role,
        ParameterRole::InputWeights | ParameterRole::RecurrentWeights | ParameterRole::Bias
    ) {
        return Err(fail(
            function,
            "recurrent factor role differs from parameter schema",
        ));
    }
    let rows = match shape {
        ParameterShape::Matrix { rows, .. } => *rows,
        ParameterShape::Dimensions(dimensions) => match dimensions.as_slice() {
            [Some(rows), Some(1)] => *rows,
            _ => {
                return Err(fail(
                    function,
                    "recurrent bias geometry differs from parameter schema",
                ))
            }
        },
        ParameterShape::Elements(_) | ParameterShape::ScalarOr(_) => {
            return Err(fail(function, "recurrent factor requires row geometry"));
        }
    };
    let bias_sets = if role == ParameterRole::Bias && kind == DeepLearningLayerKind::Gru {
        crate::builtins::deep_learning::layers::gru_reset_mode(layer, function)?.bias_sets()
    } else {
        1
    };
    let gate_rows = RecurrentGateRows::for_layer(rows, kind, bias_sets)
        .ok_or_else(|| fail(function, "recurrent gate geometry is invalid"))?;
    Ok((Some(gate_rows), gate_count))
}

impl FactorPlan {
    pub(super) fn admit(
        layers: &[Value],
        dag: Option<&crate::builtins::deep_learning::model::topology::HostDag>,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        let mut values = HashMap::new();
        for row in parameters::view_layers_with_dag(layers, dag, function)? {
            let Value::Object(layer) = &layers[row.key.layer_index] else {
                unreachable!("canonical parameter view admitted layer")
            };
            let kind = DeepLearningLayerKind::from_identity(layer.class_name())
                .ok_or_else(|| fail(function, "unknown layer in parameter factor plan"))?;
            let (gate_rows, gate_count) =
                recurrent_geometry(layer, kind, row.key.role, &row.expected_shape, function)?;
            let (learning, l2) = options(row.key.role);
            let default_l2 = if row.key.role == ParameterRole::Bias {
                0.0
            } else {
                1.0
            };
            let factors = Factors {
                learning: decode(layer, learning, 1.0, gate_rows, gate_count, function)?,
                l2: decode(layer, l2, default_l2, gate_rows, gate_count, function)?,
                gate_rows,
            };
            values.insert(row.key, factors);
        }
        Ok(Self { values })
    }

    pub(super) fn get(&self, key: &ParameterKey, function: &'static str) -> BuiltinResult<Factors> {
        self.values
            .get(key)
            .copied()
            .ok_or_else(|| fail(function, "optimizer key has no admitted factor plan"))
    }
}

#[cfg(test)]
mod tests;
