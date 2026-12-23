//! `[t1 t2]` of `matlab.buildtool.Task` values (R2026a: a Task array may hold
//! tasks of several Task classes, as in `TaskGroup([Task(...) Task(...)])`),
//! and `[fc1 fc2]` of `matlab.buildtool.io.FileCollection` values (File and
//! Glob elements; a mixed array has class FileCollection).
//! Graphics handles use the same family projection for mixed chart arrays.
use super::*;
use runmat_value::BuiltinObjectArrayFamily;

const FAMILIES: [BuiltinObjectArrayFamily; 3] = [
    BuiltinObjectArrayFamily::GraphicsHandle,
    BuiltinObjectArrayFamily::BuildTask,
    BuiltinObjectArrayFamily::BuildFileCollection,
];

fn member_of(family: BuiltinObjectArrayFamily, value: &Value) -> bool {
    match value {
        Value::Object(_) | Value::HandleObject(_) => family.leaf(value).is_some(),
        Value::ObjectArray(array) => {
            array.selected_provenance().is_empty()
                && (family.leaf_class(array.class_name()).is_some()
                    || array.class_name().is(family.root()))
        }
        _ => false,
    }
}

fn family_of(value: &Value) -> Option<BuiltinObjectArrayFamily> {
    FAMILIES
        .into_iter()
        .find(|family| member_of(*family, value))
}

pub(in crate::builtins::array::shape::cat) fn is_family_value(value: &Value) -> bool {
    family_of(value).is_some()
}

fn family_values(value: &Value) -> &[Value] {
    match value {
        Value::ObjectArray(array) => array.data(),
        Value::Object(_) | Value::HandleObject(_) => std::slice::from_ref(value),
        _ => &[], // admission allowed only neutral []
    }
}

pub(in crate::builtins::array::shape::cat) fn concatenate_family(
    runtime: Option<&RuntimeContext>,
    dim_zero: usize,
    values: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let family = values
        .iter()
        .find_map(family_of)
        .unwrap_or(BuiltinObjectArrayFamily::BuildTask);
    let class_error = || {
        cat_err(format!(
            "cat: all operands must be {} values",
            family.root().display_name()
        ))
    };
    let mut empty_class = None;
    for value in values {
        if matches!(value, Value::Tensor(tensor)
            if tensor.shape() == [0, 0] && tensor.numeric_dtype() == NumericDType::F64)
        {
            continue;
        }
        if !member_of(family, value) {
            return Err(class_error());
        }
        if let Value::ObjectArray(array) = value {
            if array.is_empty() {
                let class = family
                    .leaf_class(array.class_name())
                    .unwrap_or(family.root());
                empty_class = Some(match empty_class {
                    Some(other) if other != class => family.root(),
                    _ => class,
                });
            }
        }
    }
    let geometry = inspect_geometry(dim_zero, values)?;
    let class = if geometry.len == 0 {
        empty_class.unwrap_or(family.root())
    } else {
        family
            .common_class(values.iter().flat_map(family_values).map(Some))
            .ok_or_else(class_error)?
    };
    concatenate_objects(
        runtime,
        dim_zero,
        values,
        &geometry,
        Class::BuiltinFamily(family, class),
        object_element,
    )
}
