//! Scatter directly into one admitted final object-array generation.
use crate::execution::object_array::{
    indices::Indices, is_current_builtin_layer_class, Class, ObjectArrayConstruction,
};
use crate::indexing::{plan::IndexPlan, shape::column_major_strides_in_context};
use crate::{runtime_error::semantic_error, RuntimeError};
use runmat_value::{ObjectArray, Value};

pub(super) fn assign(
    runtime: Option<&crate::context::RuntimeContext>,
    array: &ObjectArray,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    let source = Value::ObjectArray(array.clone());
    let _roots = match runtime {
        Some(runtime) => crate::execution::RootedValueLease::for_values_iterator_in_context(
            [&source, rhs].into_iter(),
            runtime,
        )?,
        None => crate::execution::RootedValueLease::for_values([&source, rhs].into_iter())
            .map_err(|e| e.into_runtime_error())?,
    };
    let source_shape =
        crate::indexing::plan::effective_index_shape_in_context(runtime, array.shape(), plan.dims)?;
    let target_shape = crate::indexing::plan::effective_index_shape_in_context(
        runtime,
        &plan.base_shape,
        plan.dims,
    )?;
    if source_shape
        .iter()
        .enumerate()
        .any(|(d, &n)| target_shape.get(d).copied().unwrap_or(1) < n)
    {
        return Err(semantic_error(
            "InvalidIndexSelectorPlan",
            "Object-array assignment cannot shrink an existing dimension",
        ));
    }
    let target_len = plan
        .base_shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(invalid_index)?;
    let old_strides = column_major_strides_in_context(runtime, &source_shape)?;
    let target_strides = column_major_strides_in_context(runtime, &target_shape)?;
    let mut positions = Indices::new(runtime, target_len)?;
    for start in (0..target_len).step_by(4096) {
        positions.checkpoint()?;
        let end = start.saturating_add(4096).min(target_len);
        positions.values_mut()[start..end].fill(usize::MAX);
    }
    positions.checkpoint()?;
    for index in 0..array.len() {
        if index % 4096 == 0 {
            positions.checkpoint()?;
        }
        let destination =
            source_shape
                .iter()
                .enumerate()
                .try_fold(0usize, |offset, (d, &extent)| {
                    let coordinate = (index / old_strides[d]) % extent;
                    coordinate
                        .checked_mul(*target_strides.get(d).ok_or_else(invalid_index)?)
                        .and_then(|n| offset.checked_add(n))
                        .ok_or_else(invalid_index)
                })?;
        *positions
            .values_mut()
            .get_mut(destination)
            .ok_or_else(invalid_index)? = index;
    }
    let builtin_layers = is_current_builtin_layer_class(runtime, array.class_name())
        && array.selected_provenance().is_empty()
        && array
            .data()
            .iter()
            .all(|value| ObjectArray::builtin_layer_leaf(value).is_some());
    let valid_rhs_class = |class: &runmat_types::ClassIdentity| {
        if builtin_layers {
            is_current_builtin_layer_class(runtime, class)
        } else {
            class == array.class_name()
        }
    };
    let rhs_array = match rhs {
        Value::ObjectArray(rhs)
            if rhs.len() == plan.indices.len()
                && valid_rhs_class(rhs.class_name())
                && (!builtin_layers
                    || rhs.selected_provenance().is_empty()
                        && rhs
                            .data()
                            .iter()
                            .all(|value| ObjectArray::builtin_layer_leaf(value).is_some())) =>
        {
            Some(rhs)
        }
        _ => None,
    };
    let scalar = match (rhs_array, builtin_layers) {
        (Some(_), _) => None,
        (None, false) => Some(super::assignment_scalar(rhs, array.class_name())?),
        (None, true) => {
            let value = match rhs {
                Value::ObjectArray(array) if array.len() == 1 => &array.data()[0],
                value => value,
            };
            match value {
                Value::Object(layer)
                    if ObjectArray::builtin_layer_leaf(value).is_some()
                        && valid_rhs_class(layer.class_name()) =>
                {
                    Some(value)
                }
                _ => return Err(invalid_layer_assignment()),
            }
        }
    };
    for (ordinal, &index) in plan.indices.iter().enumerate() {
        if ordinal % 4096 == 0 {
            positions.checkpoint()?;
        }
        let encoded = array
            .len()
            .checked_add(ordinal)
            .filter(|&n| n != usize::MAX)
            .ok_or_else(invalid_index)?;
        *positions
            .values_mut()
            .get_mut(index as usize)
            .ok_or_else(invalid_index)? = encoded;
    }
    let selected = |position| {
        if position == usize::MAX {
            return None;
        }
        if position < array.len() {
            array.data().get(position)
        } else if let Some(rhs) = rhs_array {
            rhs.data().get(position - array.len())
        } else {
            scalar
        }
    };
    let class = if builtin_layers {
        for chunk in positions.values().chunks(4096) {
            positions.checkpoint()?;
            if chunk.contains(&usize::MAX) {
                return Err(default_required());
            }
        }
        let common = if target_len == 0 {
            runmat_types::standard::layer_array_leaf(array.class_name())
                .unwrap_or(runmat_types::standard::LAYER_CLASS)
        } else {
            ObjectArray::common_builtin_layer_class(
                positions.values().iter().copied().map(selected),
            )
            .ok_or_else(invalid_layer_assignment)?
        };
        Class::BuiltinFamily(runmat_value::BuiltinObjectArrayFamily::Layer, common)
    } else {
        Class::Owner(array.class_name_owner())
    };
    let mut output = ObjectArrayConstruction::new(
        runtime,
        class,
        target_len,
        &plan.base_shape,
        array.selected_provenance().iter(),
        array.has_unselected_provenance(),
    )?;
    for (index, &position) in positions.values().iter().enumerate() {
        if index % 4096 == 0 {
            positions.checkpoint()?;
        }
        let child = selected(position).ok_or_else(|| {
            if position == usize::MAX {
                default_required()
            } else {
                invalid_index()
            }
        })?;
        output.push(child.clone())?;
    }
    let result = output.finish()?;
    positions.checkpoint()?;
    Ok(result.with_owned(|value| match value {
        Value::ObjectArray(array) if array.len() == 1 && array.shape() == [1, 1] => {
            array.data()[0].clone()
        }
        value => value,
    }))
}
fn invalid_layer_assignment() -> RuntimeError {
    semantic_error(
        "ObjectArrayClassMismatch",
        "Layer-array assignment requires a builtin Layer scalar or a conforming Layer array",
    )
}
fn default_required() -> RuntimeError {
    semantic_error(
        "ObjectArrayDefaultConstructionRequired",
        "Object-array growth with unassigned slots requires a default constructor",
    )
}
fn invalid_index() -> RuntimeError {
    semantic_error("IndexOutOfBounds", "Object array index is out of bounds")
}
#[cfg(test)]
mod tests;
