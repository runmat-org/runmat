//! Whole-table validation and atomic replacement of canonical layer parameters.
use super::super::layer_collection::{EditedLayers, LayerSlots as _};
use super::*;
use crate::builtins::deep_learning::arguments::DeepLearningObjectEdit as _;
use runmat_value::NumericDType;
use std::collections::HashMap;

/// A selected native-precision replacement for one canonical layer role.
/// The key is obtained from `view`; it is not a parallel parameter store.
pub(in crate::builtins::deep_learning) struct ParameterUpdate {
    pub key: ParameterKey,
    pub value: Tensor,
}

fn install(
    network: &mut ObjectInstance,
    replacements: Vec<(ParameterKey, Option<Value>)>,
    function: &'static str,
) -> BuiltinResult<()> {
    let context = crate::context::legacy::active();
    let mut layers = EditedLayers::copy(network, context.as_ref(), function)?;
    for (key, value) in replacements {
        layers.edit_layer(key.layer_index, |layer| {
            match value {
                Some(value) => {
                    layer.replace_dl_property(key.role.name(), value)?;
                }
                None => {
                    layer.remove_dl_property(key.role.name())?;
                }
            }
            Ok(())
        })?;
    }
    layers.publish(network)
}

/// Running statistics of the batch normalization layers after one training
/// iteration (batchNormalizationLayer `MeanDecay` and `VarianceDecay`, 0.1
/// by default): `TrainedMean = decay*mu + (1-decay)*TrainedMean`, and the
/// same for `TrainedVariance` with the mini-batch variance. `statistics`
/// holds (layer index, mini-batch mean, mini-batch variance).
pub(in crate::builtins::deep_learning) fn apply_batch_statistics(
    network: &mut ObjectInstance,
    statistics: Vec<(usize, Vec<f64>, Vec<f64>)>,
    function: &'static str,
) -> BuiltinResult<()> {
    if statistics.is_empty() {
        return Ok(());
    }
    let context = crate::context::legacy::active();
    let mut layers = EditedLayers::copy(network, context.as_ref(), function)?;
    for (index, mean, variance) in statistics {
        layers.edit_layer(index, |layer| {
            for (property, decay, batch) in [
                ("TrainedMean", "MeanDecay", &mean),
                ("TrainedVariance", "VarianceDecay", &variance),
            ] {
                let decay = match layer.property(decay) {
                    Some(Value::Num(value)) => *value,
                    _ => 0.1,
                };
                let Some(Value::Tensor(current)) = layer.property(property) else {
                    continue;
                };
                let old: Vec<f64> = match current.numeric_dtype() {
                    NumericDType::F32 => current
                        .as_f32_slice()
                        .map(|values| values.iter().map(|&v| f64::from(v)).collect())
                        .unwrap_or_default(),
                    _ => current
                        .as_f64_slice()
                        .map(<[f64]>::to_vec)
                        .unwrap_or_default(),
                };
                if old.len() != batch.len() {
                    continue;
                }
                let next: Vec<f64> = old
                    .iter()
                    .zip(batch.iter())
                    .map(|(old, new)| decay * new + (1.0 - decay) * old)
                    .collect();
                let shape = current.shape().to_vec();
                let tensor = match current.numeric_dtype() {
                    NumericDType::F32 => runmat_value::Tensor::from_f32(
                        next.into_iter().map(|v| v as f32).collect(),
                        shape,
                    ),
                    _ => runmat_value::Tensor::new(next, shape),
                }
                .map_err(|error| deep_learning_error(function, error))?;
                layer.replace_dl_property(property, Value::Tensor(tensor))?;
            }
            Ok(())
        })?;
    }
    layers.publish(network)
}

/// Atomic selected-role publication for the native trainer. Full topology,
/// physical class, and canonical State admission happens before any edit.
pub(in crate::builtins::deep_learning) fn apply_updates(
    mut network: ObjectInstance,
    updates: Vec<ParameterUpdate>,
    function: &'static str,
) -> BuiltinResult<Value> {
    let rows = view(&network, function)?;
    let state_filled = super::super::state::all_filled(&network, function)?;
    let mut selected = HashMap::with_capacity(updates.len());
    for update in updates {
        if selected.insert(update.key, update.value).is_some() {
            return Err(deep_learning_error(
                function,
                format!("{function}: duplicate parameter update"),
            ));
        }
    }
    let mut replacements = Vec::with_capacity(selected.len());
    let mut initialized = state_filled;
    for row in rows {
        if let Some(value) = selected.remove(&row.key) {
            if !matches!(value.numeric_dtype(), NumericDType::F32 | NumericDType::F64) {
                return Err(deep_learning_error(
                    function,
                    format!("{function}: native training updates must be single or double"),
                ));
            }
            validate_parameter(
                &Value::Tensor(value.clone()),
                &row.expected_shape,
                row.key.role,
                function,
            )?;
            if value.shape().contains(&0) {
                return Err(deep_learning_error(
                    function,
                    format!("{function}: native training update must not be empty"),
                ));
            }
            let original = row.value.ok_or_else(|| {
                deep_learning_error(function, format!("{function}: parameter is uninitialized"))
            })?;
            if matches!(parameter_data(original, function)?, Value::GpuTensor(handle)
                if runmat_accelerate_api::handle_is_explicit(handle))
            {
                return Err(deep_learning_error(
                    function,
                    format!("{function}: explicit gpuArray parameter cannot be replaced by a host training update"),
                ));
            }
            if floating_precision(original) != Some(value.numeric_dtype()) {
                return Err(deep_learning_error(
                    function,
                    format!("{function}: native training update changes parameter precision"),
                ));
            }
            let replacement = match original {
                Value::Object(original_wrapper)
                    if original_wrapper.class_name().is(super::DLARRAY_CLASS) =>
                {
                    let data = Value::Tensor(value);
                    let fields = std::iter::once(("Data", &data)).chain(
                        ["Format", "Labels"].into_iter().filter_map(|property| {
                            original_wrapper
                                .property(property)
                                .map(|value| (property, value))
                        }),
                    );
                    let context = crate::context::legacy::active();
                    crate::execution::object::construct_object_from_borrowed_fields(
                        context.as_ref(),
                        super::DLARRAY_CLASS.display_name(),
                        fields,
                    )?
                    .with_owned(|value| value)
                }
                _ => Value::Tensor(value),
            };
            validate_parameter(&replacement, &row.expected_shape, row.key.role, function)?;
            replacements.push((row.key, Some(replacement)));
        } else {
            initialized &= row
                .value
                .map(|value| parameter_data(value, function).map(|data| !empty_parameter(data)))
                .transpose()?
                .unwrap_or(false);
        }
    }
    if !selected.is_empty() {
        return Err(deep_learning_error(
            function,
            format!("{function}: parameter update key differs from network Layers"),
        ));
    }
    install(&mut network, replacements, function)?;
    network.replace_dl_property("Initialized", Value::Bool(initialized))?;
    Ok(Value::Object(network))
}

/// All metadata and replacement values are admitted before the owned network is changed.
/// A failed replacement leaves its input network and GPU leases untouched.
pub(in crate::builtins) fn apply(
    mut network: ObjectInstance,
    replacement: Value,
    function: &'static str,
) -> BuiltinResult<Value> {
    let Value::Object(table) = replacement else {
        return Err(deep_learning_error(
            function,
            format!("{function}: Learnables must be a table"),
        ));
    };
    super::super::table_rows::require_columns(&table, "Learnables", function)?;
    let layer_names = super::super::table_rows::text(&table, "Learnables", "Layer", function)?;
    let parameter_names =
        super::super::table_rows::text(&table, "Learnables", "Parameter", function)?;
    let values = super::super::table_rows::values(&table, "Learnables", function)?;
    let parameters = view(&network, function)?;
    if layer_names.len() != parameters.len()
        || parameter_names.len() != parameters.len()
        || values.data().len() != parameters.len()
    {
        return Err(deep_learning_error(
            function,
            format!("{function}: Learnables rows do not match network parameters"),
        ));
    }
    let mut supplied = HashMap::with_capacity(parameters.len());
    for (row, (layer, role)) in layer_names.iter().zip(&parameter_names).enumerate() {
        let role = ParameterRole::parse(role).ok_or_else(|| {
            deep_learning_error(
                function,
                format!("{function}: unknown Learnables parameter role '{role}'"),
            )
        })?;
        if supplied.insert((layer.as_str(), role), row).is_some() {
            return Err(deep_learning_error(
                function,
                format!("{function}: duplicate Learnables parameter identity"),
            ));
        }
    }
    let mut initialized = true;
    let mut rows = Vec::with_capacity(parameters.len());
    for parameter in &parameters {
        let row = supplied
            .get(&(parameter.key.layer_name.as_str(), parameter.key.role))
            .copied()
            .ok_or_else(|| {
                deep_learning_error(
                    function,
                    format!("{function}: Learnables parameter identity differs from Layers"),
                )
            })?;
        validate_parameter(
            &values.data()[row],
            &parameter.expected_shape,
            parameter.key.role,
            function,
        )?;
        initialized &= !empty_parameter(parameter_data(&values.data()[row], function)?);
        rows.push(row);
    }
    initialized &= super::super::state::all_filled(&network, function)?;
    let replacements = parameters
        .into_iter()
        .zip(rows)
        .map(|(parameter, row)| {
            let value = &values.data()[row];
            let replacement =
                (!empty_parameter(parameter_data(value, function)?)).then(|| value.clone());
            Ok((parameter.key, replacement))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    install(&mut network, replacements, function)?;
    network.replace_dl_property("Initialized", Value::Bool(initialized))?;
    Ok(Value::Object(network))
}

#[cfg(test)]
mod tests;
