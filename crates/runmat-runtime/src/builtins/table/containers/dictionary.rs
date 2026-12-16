use super::*;
use crate::builtins::common::integer_conversion::IntegerClassExt;
use runmat_value::NumericScalar;

mod allocation;
mod lookup;
mod owned;
mod stream;
pub(in crate::builtins::table) use allocation::dictionary_protocol_ingress;
use stream::{element_at, element_count, element_shape, Element, Query};

/// The constructor's selected binding retains its explicit Unbounded metadata
/// frontier. Borrow native elements through normalization and duplicate
/// resolution; only surviving entries are materialized into the Cell storage.
pub(in crate::builtins::table) fn dictionary_from_args(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    if !args.len().is_multiple_of(2) {
        return Err(invalid_argument(
            "dictionary: expected keys and values, or key/value pairs",
        ));
    }
    let mut keys = Vec::new();
    let mut values = Vec::new();
    let mut keys_are_cells = args.len() > 2;
    let mut values_are_cells = args.len() > 2;
    for pair in 0..args.len() / 2 {
        let key_arg = &args[pair * 2];
        let value_arg = &args[pair * 2 + 1];
        if args.len() == 2 {
            keys_are_cells = matches!(key_arg, Value::Cell(_));
            values_are_cells = matches!(value_arg, Value::Cell(_));
        } else {
            keys_are_cells &= matches!(key_arg, Value::Cell(_));
            values_are_cells &= matches!(value_arg, Value::Cell(_));
        }
        let count = element_count(key_arg);
        let rhs_count = element_count(value_arg);
        if !(rhs_count == 1 && count != 1)
            && (count != rhs_count
                || element_shape(key_arg).as_slice() != element_shape(value_arg).as_slice())
        {
            return Err(invalid_argument(
                "dictionary: keys and values must have the same size unless values is scalar",
            ));
        }
        for index in 0..count {
            keys.push(element_at(key_arg, index)?);
            values.push(element_at(
                value_arg,
                if rhs_count == 1 { 0 } else { index },
            )?);
        }
    }
    if !keys_are_cells {
        let prototype = keys.first().copied();
        for value in &mut keys {
            *value = value.normalize(prototype)?;
        }
    }
    if !values_are_cells {
        let prototype = values.first().copied();
        for value in &mut values {
            *value = value.normalize(prototype)?;
        }
    }
    let mut unique_keys: Vec<Element<'_>> = Vec::new();
    let mut unique_values = Vec::new();
    for (key, value) in keys.into_iter().zip(values) {
        let mut duplicate = None;
        for (index, existing) in unique_keys.iter().enumerate() {
            if existing.equal(key)? {
                duplicate = Some(index);
                break;
            }
        }
        if let Some(index) = duplicate {
            unique_values[index] = value;
        } else {
            unique_keys.push(key);
            unique_values.push(value);
        }
    }
    let keys = unique_keys
        .into_iter()
        .map(|value| value.materialize(None, None))
        .collect::<BuiltinResult<Vec<_>>>()?;
    let values = unique_values
        .into_iter()
        .map(|value| value.materialize(None, None))
        .collect::<BuiltinResult<Vec<_>>>()?;
    let count = keys.len();
    let mut object =
        runmat_value::UnboundedObjectBuilder::with_property_capacity(DICTIONARY_CLASS, 2);
    object.insert(
        "Keys".to_string(),
        Value::Cell(CellArray::new(keys, 1, count).map_err(invalid_variable)?),
    );
    object.insert(
        "Values".to_string(),
        Value::Cell(CellArray::new(values, 1, count).map_err(invalid_variable)?),
    );
    Ok(Value::Object(object.finish()))
}

/// A dictionary from string to cell: `values` are 1x1 cells.
pub(crate) fn string_cell_dictionary(
    keys: Vec<String>,
    values: Vec<Value>,
) -> BuiltinResult<Value> {
    let count = keys.len();
    let keys = runmat_value::StringArray::new(keys, vec![1, count]).map_err(invalid_variable)?;
    let values = CellArray::new(values, 1, count).map_err(invalid_variable)?;
    dictionary_from_args(crate::call::FunctionArgumentView::from_slice(&[
        Value::StringArray(keys),
        Value::Cell(values),
    ]))
}

/// Keys and values of a dictionary, each value unwrapped from its 1x1 cell.
pub(crate) fn dictionary_entries(value: &Value) -> Option<(Vec<Value>, Vec<Value>)> {
    let Value::Object(object) = value else {
        return None;
    };
    if !object.is_class(DICTIONARY_CLASS) {
        return None;
    }
    let keys = dictionary_cells(object, "Keys").ok()?.data().to_vec();
    let values = dictionary_cells(object, "Values")
        .ok()?
        .data()
        .iter()
        .map(|value| match value {
            Value::Cell(cell) if cell.data().len() == 1 => cell.data()[0].clone(),
            other => other.clone(),
        })
        .collect();
    Some((keys, values))
}

pub(in crate::builtins::table) fn into_dictionary_object(
    value: Value,
    context: &str,
) -> BuiltinResult<ObjectInstance> {
    match value {
        Value::Object(object) if object.is_class(DICTIONARY_CLASS) => Ok(object),
        other => Err(invalid_argument(format!(
            "{context}: expected dictionary, got {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
    }
}

pub(in crate::builtins::table) fn dictionary_cells<'a>(
    object: &'a ObjectInstance,
    field: &str,
) -> BuiltinResult<&'a CellArray> {
    match object.properties().get(field) {
        Some(Value::Cell(cell)) => Ok(cell),
        Some(other) => Err(invalid_variable(format!(
            "dictionary: {field} storage must be a cell array, got {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
        None => Err(invalid_variable(format!(
            "dictionary: missing {field} storage"
        ))),
    }
}

pub(in crate::builtins::table) fn dictionary_lookup_selector_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &ObjectInstance,
    selector: &crate::object::indexing::ObjectIndexSelector,
) -> BuiltinResult<crate::execution::RootedValue> {
    lookup::lookup(runtime, object, Query::Typed(selector))
}

pub(in crate::builtins::table) fn dictionary_assign_selector_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    object: ObjectInstance,
    selector: &crate::object::indexing::ObjectIndexSelector,
    rhs: Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    owned::assign(runtime, object, Query::Typed(selector), rhs)
}

pub(in crate::builtins::table) fn dictionary_contains_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &ObjectInstance,
    keys: &Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    lookup::contains(runtime, object, Query::Payload(keys))
}

pub(in crate::builtins::table) fn dictionary_keys_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &ObjectInstance,
    as_cell: bool,
) -> BuiltinResult<crate::execution::RootedValue> {
    lookup::key_column(runtime, object, as_cell)
}

pub(in crate::builtins::table) fn dictionary_entry_count(
    object: &ObjectInstance,
) -> BuiltinResult<usize> {
    Ok(dictionary_cells(object, "Keys")?.data().len())
}

#[cfg(test)]
pub(in crate::builtins::table) fn dictionary_lookup(
    object: &ObjectInstance,
    payload: &Value,
) -> BuiltinResult<Value> {
    lookup::lookup(None, object, Query::Payload(payload)).map(|rooted| rooted.value().clone())
}
#[cfg(test)]
pub(in crate::builtins::table) fn dictionary_assign(
    object: ObjectInstance,
    payload: &Value,
    rhs: Value,
) -> BuiltinResult<Value> {
    owned::assign(None, object, Query::Payload(payload), rhs).map(|rooted| rooted.value().clone())
}
#[cfg(test)]
pub(in crate::builtins::table) fn dictionary_keys_equal(left: &Value, right: &Value) -> bool {
    Element::Borrowed(left)
        .equal(Element::Borrowed(right))
        .unwrap()
}
#[cfg(test)]
fn value_elements(value: &Value) -> BuiltinResult<Vec<Value>> {
    (0..element_count(value))
        .map(|index| element_at(value, index)?.materialize(None, None))
        .collect()
}
#[cfg(test)]
fn dictionary_lookup_output(values: Vec<Value>, shape: Vec<usize>) -> BuiltinResult<Value> {
    if values.len() == 1 {
        return Ok(values[0].clone());
    }
    lookup::output(
        None,
        values.len(),
        &shape,
        |index| &values[index],
        || Ok(()),
    )
}

#[cfg(test)]
mod tests;
