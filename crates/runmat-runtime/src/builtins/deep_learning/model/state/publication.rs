//! Validated execution State results without mutating the input network.
use super::*;
use std::collections::HashMap;

#[derive(Clone)]
pub(in crate::builtins::deep_learning) struct StateUpdate {
    pub layer_index: usize,
    pub role: StateRole,
    pub value: Tensor,
}

/// Check every returned State row before a network execution is recorded on
/// the autodiff tape. Publication remains the only owner of the output table.
pub(in crate::builtins::deep_learning) fn admit_updates(
    network: &ObjectInstance,
    updates: &[StateUpdate],
    function: &'static str,
) -> BuiltinResult<()> {
    let rows = view(network, function)?;
    let mut supplied = HashMap::with_capacity(updates.len());
    for update in updates {
        if supplied
            .insert((update.layer_index, update.role), &update.value)
            .is_some()
        {
            return Err(deep_learning_error(
                function,
                format!("{function}: duplicate execution State update"),
            ));
        }
    }
    let mut batch = None;
    for row in rows {
        let update = supplied.remove(&(row.key.layer_index, row.key.role));
        let candidate = update.map(|tensor| Value::Tensor(tensor.clone()));
        let value = candidate.as_ref().unwrap_or(row.value);
        schema::validate_value(value, &row.key, function)?;
        if let Some(current) = schema::batch_size(value, function)? {
            if batch.is_some_and(|prior| prior != current) {
                return Err(deep_learning_error(
                    function,
                    format!("{function}: State rows have inconsistent batch dimensions"),
                ));
            }
            batch = Some(current);
        }
    }
    let layers = super::super::layer_collection::stored_layers(network, function)?;
    for key in schema::statistic_keys(layers, function)? {
        if let Some(tensor) = supplied.remove(&(key.layer_index, key.role)) {
            schema::validate_value(&Value::Tensor(tensor.clone()), &key, function)?;
        }
    }
    if !supplied.is_empty() {
        return Err(deep_learning_error(
            function,
            format!("{function}: execution State update has no canonical row"),
        ));
    }
    Ok(())
}

/// Publish one canonical table only after every supplied row is admitted.
/// Unchanged values share their existing storage; updates move their payloads.
pub(in crate::builtins::deep_learning) fn publish_updates(
    network: &ObjectInstance,
    updates: Vec<StateUpdate>,
    function: &'static str,
) -> BuiltinResult<Value> {
    let rows = view(network, function)?;
    let mut supplied = HashMap::with_capacity(updates.len());
    for update in updates {
        if supplied
            .insert(
                (update.layer_index, update.role),
                Value::Tensor(update.value),
            )
            .is_some()
        {
            return Err(deep_learning_error(
                function,
                format!("{function}: duplicate execution State update"),
            ));
        }
    }
    let layers = super::super::layer_collection::stored_layers(network, function)?;
    // Stored recurrent rows and the statistic rows the layers own, in layer order.
    let mut current: Vec<(StateKey, Option<&Value>)> = rows
        .into_iter()
        .map(|row| (row.key, Some(row.value)))
        .collect();
    for key in schema::statistic_keys(layers, function)? {
        let Value::Object(layer) = &layers[key.layer_index] else {
            unreachable!("statistic keys name layer objects")
        };
        let value = layer.properties().get(key.role.name());
        current.push((key, value));
    }
    current.sort_by_key(|(key, _)| key.layer_index);
    let mut keys = Vec::with_capacity(current.len());
    let mut values = Vec::with_capacity(current.len());
    for (key, stored) in current {
        let value = supplied.remove(&(key.layer_index, key.role));
        if let Some(value) = &value {
            schema::validate_value(value, &key, function)?;
        }
        values.push(super::super::parameters::public_value(
            value.as_ref().or(stored),
        )?);
        keys.push(key);
    }
    if !supplied.is_empty() {
        return Err(deep_learning_error(
            function,
            format!("{function}: execution State update has no canonical row"),
        ));
    }
    let result = table::table(&keys, values, function)?;
    table::validate_public(layers, &result, function)?;
    Ok(result)
}

#[cfg(test)]
mod tests;
