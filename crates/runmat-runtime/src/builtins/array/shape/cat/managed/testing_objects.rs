//! Homogeneous test selections and Figure diagnostic handles retain their
//! existing element identity through the ordinary column-major cat owner.
use super::*;
use runmat_types::{standard::UNIT_TEST_FIGURE_DIAGNOSTIC, ClassIdentity, StaticClassIdentity};

use crate::testing::TEST_SUITE_CLASS;

fn testing_class(value: &Value) -> Option<StaticClassIdentity> {
    let class = match value {
        Value::Object(object) => object.class_name(),
        Value::HandleObject(handle) => handle.class_name.as_identity(),
        Value::ObjectArray(array) => array.class_name(),
        _ => return None,
    };
    [TEST_SUITE_CLASS, UNIT_TEST_FIGURE_DIAGNOSTIC]
        .into_iter()
        .find(|candidate| class.is(*candidate))
}

pub(in crate::builtins::array::shape::cat) fn is_testing_object(value: &Value) -> bool {
    testing_class(value).is_some()
}

fn is_framework_member(value: &Value, class: StaticClassIdentity) -> bool {
    match value {
        Value::Object(object) if class == TEST_SUITE_CLASS => {
            object.is_class(class)
                && object.selected_class().is_none()
                && matches!(
                    object.property("__runmat_test_selection"),
                    Some(Value::String(_))
                )
        }
        Value::HandleObject(handle) if class == UNIT_TEST_FIGURE_DIAGNOSTIC => {
            handle.class_name.as_identity().is(class)
                && handle.valid
                && runmat_gc::gc_with_value(&handle.target, |target| {
                    matches!(target, Value::Object(object)
                        if object.is_class(class)
                            && object.selected_class().is_none()
                            && object.property("Figure").is_some())
                })
                .unwrap_or(false)
        }
        _ => false,
    }
}

pub(in crate::builtins::array::shape::cat) fn testing_objects(
    runtime: Option<&RuntimeContext>,
    dim_zero: usize,
    values: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let class_error = || cat_err("cat: expected test framework operands of one concrete class");
    let class = values
        .iter()
        .find_map(testing_class)
        .ok_or_else(class_error)?;
    let identity: ClassIdentity = class.into();
    if runtime.is_some_and(|runtime| {
        runtime
            .selected_class_projection()
            .is_some_and(|selected| selected.receiver_declarations(&identity).is_ok())
    }) {
        return Err(class_error());
    }
    for value in values {
        match value {
            Value::Tensor(tensor)
                if tensor.shape() == [0, 0] && tensor.numeric_dtype() == NumericDType::F64 => {}
            Value::ObjectArray(array)
                if array.class_name().is(class) && array.selected_provenance().is_empty() => {}
            other if is_framework_member(other, class) => {}
            _ => return Err(class_error()),
        }
    }
    if values.len() == 1 {
        let operand = values.iter().next().expect("one argument");
        if let Value::ObjectArray(array) = operand {
            if !array
                .data()
                .iter()
                .all(|value| is_framework_member(value, class))
            {
                return Err(class_error());
            }
        }
        return Ok(operand.clone());
    }
    let geometry = inspect_geometry(dim_zero, values)?;
    concatenate_objects(
        runtime,
        dim_zero,
        values,
        &geometry,
        Class::Name(class.display_name()),
        |source, index| {
            let member = object_element(source, index)?;
            is_framework_member(member, class)
                .then_some(member)
                .ok_or_else(class_error)
        },
    )
}
