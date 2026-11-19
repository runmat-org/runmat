//! Class admission and exact typed slot publication for Layer concatenation.
use super::*;
use crate::execution::object_array::{
    is_current_builtin_layer_class, Class, ObjectArrayConstruction,
};
use runmat_types::{standard, ClassIdentity};
use runmat_value::ObjectArray;

fn layer_class(value: &Value) -> Option<&ClassIdentity> {
    let class = match value {
        Value::Object(layer) => layer.class_name(),
        Value::ObjectArray(array) => array.class_name(),
        _ => return None,
    };
    standard::is_layer_array_class(class).then_some(class)
}

pub(in crate::builtins::array::shape::cat) fn is_layer_value(value: &Value) -> bool {
    layer_class(value).is_some()
}

fn layer_values(value: &Value) -> &[Value] {
    match value {
        Value::ObjectArray(array) => array.data(),
        Value::Object(_) => std::slice::from_ref(value),
        _ => &[], // preflight admitted only neutral []
    }
}

pub(in crate::builtins::array::shape::cat) fn layers(
    runtime: Option<&RuntimeContext>,
    dim_zero: usize,
    values: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let class_error =
        || cat_err("cat: all layer operands must be builtin members of the Layer family");
    let mut empty_class = None;
    for value in values {
        let Some(class) = layer_class(value) else {
            if matches!(value, Value::Tensor(tensor)
                if tensor.shape() == [0, 0] && tensor.numeric_dtype() == NumericDType::F64)
            {
                continue;
            }
            return Err(class_error());
        };
        if !is_current_builtin_layer_class(runtime, class) {
            return Err(class_error());
        }
        if let Value::ObjectArray(array) = value {
            if array.is_empty() {
                if !array.selected_provenance().is_empty() {
                    return Err(class_error());
                }
                let class = standard::layer_array_leaf(class).unwrap_or(standard::LAYER_CLASS);
                empty_class = Some(match empty_class {
                    Some(other) if other != class => standard::LAYER_CLASS,
                    _ => class,
                });
            }
        }
    }
    let geometry = inspect_geometry(dim_zero, values)?;
    let class = if geometry.len == 0 {
        empty_class.unwrap_or(standard::LAYER_CLASS)
    } else {
        ObjectArray::common_builtin_layer_class(values.iter().flat_map(layer_values).map(Some))
            .ok_or_else(class_error)?
    };

    let allocation = |cause| match runtime {
        Some(context) => admission_error(context, cause),
        None => cat_err(format!("cat: host allocation: {cause}")),
    };
    let scratch = HostTypedWorkspace::<usize>::quoted_bytes(geometry.rank).map_err(allocation)?;
    let receipt = HostAllocationReceipt::admit(
        runtime,
        HostAllocationPlan::new(scratch, 0).map_err(allocation)?,
    )
    .map_err(allocation)?;
    let assemble = |shape: &mut [usize]| -> BuiltinResult<Value> {
        for (axis, extent) in shape.iter_mut().enumerate() {
            *extent = output_extent(values, axis, dim_zero, geometry.has_nonempty)?;
        }
        let mut output = ObjectArrayConstruction::new(
            runtime,
            Class::BuiltinFamily(runmat_value::BuiltinObjectArrayFamily::Layer, class),
            geometry.len,
            &shape[..geometry.output_rank],
            std::iter::empty(),
            false,
        )?;
        fill_elements(
            || Ok(()), // Each destination push checks the exact owner.
            dim_zero,
            values,
            shape,
            &geometry,
            |_, source, index| {
                let layer = layer_values(source).get(index).ok_or_else(class_error)?;
                output.push(layer.clone())
            },
        )?;
        output.finish_value()
    };
    match receipt {
        Some(receipt) => {
            let context = runtime.expect("managed concatenation context");
            let mut scratch = receipt
                .temporary_typed::<usize>(context, geometry.rank)
                .map_err(allocation)?;
            assemble(scratch.as_mut_slice())
        }
        None => assemble(&mut vec![0; geometry.rank]),
    }
}
