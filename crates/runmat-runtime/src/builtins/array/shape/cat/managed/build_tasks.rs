//! `[t1 t2]` of `matlab.buildtool.Task` values (R2026a: a Task array may hold
//! tasks of several Task classes, as in `TaskGroup([Task(...) Task(...)])`).
use super::*;
use runmat_value::BuiltinObjectArrayFamily;

const FAMILY: BuiltinObjectArrayFamily = BuiltinObjectArrayFamily::BuildTask;

fn task_class(value: &Value) -> bool {
    match value {
        Value::Object(_) => FAMILY.leaf(value).is_some(),
        Value::ObjectArray(array) => {
            array.selected_provenance().is_empty()
                && FAMILY.leaf_class(array.class_name()).is_some()
        }
        _ => false,
    }
}

pub(in crate::builtins::array::shape::cat) fn is_build_task_value(value: &Value) -> bool {
    task_class(value)
}

fn task_values(value: &Value) -> &[Value] {
    match value {
        Value::ObjectArray(array) => array.data(),
        Value::Object(_) => std::slice::from_ref(value),
        _ => &[], // admission allowed only neutral []
    }
}

pub(in crate::builtins::array::shape::cat) fn build_tasks(
    runtime: Option<&RuntimeContext>,
    dim_zero: usize,
    values: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let class_error = || cat_err("cat: all operands must be matlab.buildtool.Task values");
    let mut empty_class = None;
    for value in values {
        if matches!(value, Value::Tensor(tensor)
            if tensor.shape() == [0, 0] && tensor.numeric_dtype() == NumericDType::F64)
        {
            continue;
        }
        if !task_class(value) {
            return Err(class_error());
        }
        if let Value::ObjectArray(array) = value {
            if array.is_empty() {
                let class = FAMILY
                    .leaf_class(array.class_name())
                    .unwrap_or(FAMILY.root());
                empty_class = Some(match empty_class {
                    Some(other) if other != class => FAMILY.root(),
                    _ => class,
                });
            }
        }
    }
    let geometry = inspect_geometry(dim_zero, values)?;
    let class = if geometry.len == 0 {
        empty_class.unwrap_or(FAMILY.root())
    } else {
        FAMILY
            .common_class(values.iter().flat_map(task_values).map(Some))
            .ok_or_else(class_error)?
    };
    concatenate_objects(
        runtime,
        dim_zero,
        values,
        &geometry,
        Class::BuiltinFamily(FAMILY, class),
        object_element,
    )
}
