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
    default: Option<&Value>,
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
    let graphics_family = runmat_value::BuiltinObjectArrayFamily::GraphicsHandle;
    let graphics = array.builtin_family_for_projection() == Some(graphics_family);
    let rhs_class = crate::object::indexing::class_name_from_base(rhs);
    let common =
        if !builtin_layers && !graphics && rhs_class.is_some_and(|name| name != array.class_name())
        {
            crate::execution::object_array::require_array_class(rhs)?;
            crate::execution::object_array::common_authored_class([&source, rhs].into_iter())?
        } else {
            None
        };
    let valid_rhs_class = |class: &runmat_types::ClassIdentity| {
        if graphics {
            class.is(graphics_family.root()) || graphics_family.leaf_class(class).is_some()
        } else if builtin_layers {
            is_current_builtin_layer_class(runtime, class)
        } else {
            class == array.class_name() || common.is_some()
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
        (None, false) => {
            let expected = rhs_class
                .filter(|class| valid_rhs_class(class))
                .unwrap_or_else(|| array.class_name());
            Some(super::assignment_scalar(rhs, expected)?)
        }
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
    let placeholder = graphics.then(|| {
        Value::Object(runmat_value::ObjectInstance::new(
            runmat_types::standard::GRAPHICS_PLACEHOLDER,
        ))
    });
    let selected = |position| {
        if position == usize::MAX {
            return placeholder.as_ref();
        }
        if position < array.len() {
            array.data().get(position)
        } else if let Some(rhs) = rhs_array {
            rhs.data().get(position - array.len())
        } else {
            scalar
        }
    };
    let class = if graphics {
        let common = graphics_family
            .common_class(positions.values().iter().copied().map(selected))
            .ok_or_else(|| {
                semantic_error(
                    "ObjectArrayClassMismatch",
                    "Graphics arrays require graphics handles or placeholders",
                )
            })?;
        Class::BuiltinFamily(graphics_family, common)
    } else if builtin_layers {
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
    } else if let Some(ancestor) = &common {
        Class::Name(ancestor.display_name())
    } else {
        Class::Owner(array.class_name_owner())
    };
    // MATLAB fills every unassigned slot from one default-constructed object.
    let fills = match default {
        Some(default) if !builtin_layers && !graphics => {
            let mut gaps = 0usize;
            for chunk in positions.values().chunks(4096) {
                positions.checkpoint()?;
                gaps += chunk
                    .iter()
                    .filter(|&&position| position == usize::MAX)
                    .count();
            }
            gap_fills(array.class_name(), default, gaps)?
        }
        _ => None,
    };
    let mut next_fill = 0usize;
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
        let child = if position == usize::MAX && !graphics {
            let fill = fills
                .as_ref()
                .and_then(|fills| fills.get(next_fill))
                .ok_or_else(default_required)?;
            next_fill += 1;
            fill
        } else {
            selected(position).ok_or_else(invalid_index)?
        };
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
/// The values for `count` unassigned slots, all made from one default object.
/// Value classes copy the object. Handle classes get a distinct handle for
/// each slot, each holding a copy of the default object's property values.
fn gap_fills(
    class: &runmat_types::ClassIdentity,
    default: &Value,
    count: usize,
) -> Result<Option<crate::execution::RootedValues>, RuntimeError> {
    if count == 0 {
        return Ok(None);
    }
    let default = match default {
        Value::ObjectArray(array) if array.len() == 1 => &array.data()[0],
        value => value,
    };
    if !matches!(default, Value::Object(_) | Value::HandleObject(_))
        || crate::object::indexing::class_name_from_base(default) != Some(class)
    {
        return Err(semantic_error(
            "ObjectArrayClassMismatch",
            format!(
                "The default constructor of class '{class}' must return a scalar '{class}' object"
            ),
        ));
    }
    let mut values = crate::execution::RootedValuesBuilder::with_capacity(count);
    values
        .push(default.clone())
        .map_err(|error| error.into_runtime_error())?;
    for _ in 1..count {
        let value = match default {
            Value::HandleObject(handle) => {
                let state = runmat_gc::gc_clone_value(&handle.target).map_err(|error| {
                    semantic_error("ObjectArrayConstruction", format!("handle copy: {error}"))
                })?;
                let target = runmat_gc::gc_allocate(state).map_err(|error| {
                    semantic_error("ObjectArrayConstruction", format!("handle copy: {error}"))
                })?;
                Value::HandleObject(runmat_value::HandleRef {
                    class_name: handle.class_name.clone(),
                    target,
                    valid: true,
                })
            }
            value => value.clone(),
        };
        values
            .push(value)
            .map_err(|error| error.into_runtime_error())?;
    }
    values
        .finish()
        .map(Some)
        .map_err(|error| error.into_runtime_error())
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
