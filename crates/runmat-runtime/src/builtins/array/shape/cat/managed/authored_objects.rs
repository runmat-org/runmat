//! Concatenation of objects of one authored class into an object array.
//!
//! A class that defines no `horzcat`, `vertcat` or `cat` method concatenates
//! its instances into an object array of that class, in column-major order.
//! Class methods are selected before this builtin runs, so reaching here means
//! the class has none. Empty `[]` operands are skipped. Operands of another
//! class require a shared authored Heterogeneous ancestor.
use super::*;
use runmat_types::ClassIdentity;

fn object_class(value: &Value) -> Option<&ClassIdentity> {
    match value {
        Value::Object(object) if !object.is_class(runmat_types::standard::MISSING) => {
            Some(object.class_name())
        }
        Value::HandleObject(handle) => Some(handle.class_name.as_identity()),
        Value::ObjectArray(array) if array.builtin_family_for_projection().is_none() => {
            Some(array.class_name())
        }
        _ => None,
    }
}

fn owner(value: &Value) -> Option<&runmat_value::SharedClassIdentity> {
    match value {
        Value::Object(object) => Some(object.class_name_owner()),
        Value::HandleObject(handle) => Some(&handle.class_name),
        Value::ObjectArray(array) => Some(array.class_name_owner()),
        _ => None,
    }
}

fn is_empty_double(value: &Value) -> bool {
    matches!(value, Value::Tensor(tensor)
        if tensor.shape() == [0, 0] && tensor.numeric_dtype() == NumericDType::F64)
}

/// The authored class of the first object operand, when every operand is an
/// object of that class or an empty `[]`. Registered builtin classes keep
/// their own concatenation owners.
pub(in crate::builtins::array::shape::cat) fn authored_object_class(
    values: FunctionArgumentView<'_>,
) -> Option<ClassIdentity> {
    let class = values.iter().find_map(object_class)?;
    if crate::class_registry::is_registered_builtin_class(class) {
        return None;
    }
    Some(class.clone())
}

pub(in crate::builtins::array::shape::cat) fn authored_objects(
    runtime: Option<&RuntimeContext>,
    dim_zero: usize,
    values: FunctionArgumentView<'_>,
    class: &ClassIdentity,
) -> BuiltinResult<Value> {
    let class_error = || {
        cat_err(format!(
            "cat: cannot concatenate objects of class '{class}' with values of another class"
        ))
    };
    let mut class_owner = None;
    for value in values {
        if is_empty_double(value) {
            continue;
        }
        crate::execution::object_array::require_array_class(value)?;
        match object_class(value) {
            Some(other) if other == class => {
                if class_owner.is_none() {
                    class_owner = owner(value);
                }
            }
            Some(_) => {
                let ancestor = crate::execution::object_array::common_authored_class(
                    values.into_iter().filter(|v| !is_empty_double(v)),
                )?
                .ok_or_else(class_error)?;
                let geometry = inspect_geometry(dim_zero, values)?;
                return concatenate_objects(
                    runtime,
                    dim_zero,
                    values,
                    &geometry,
                    Class::Name(ancestor.display_name()),
                    object_element,
                );
            }
            None => return Err(class_error()),
        }
    }
    let class_owner = class_owner.ok_or_else(class_error)?;
    let geometry = inspect_geometry(dim_zero, values)?;
    concatenate_objects(
        runtime,
        dim_zero,
        values,
        &geometry,
        Class::Owner(class_owner),
        object_element,
    )
}
