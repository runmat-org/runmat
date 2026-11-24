//! Transpose object-backed value arrays (datetime, duration, calendarDuration,
//! categorical, nominal) by permuting every element payload property the same
//! way. The class's metadata (Format, TimeZone, categories) is unchanged.
use crate::builtins::array::shape::permute::permute_tensor;
use crate::BuiltinResult;
use runmat_types::standard;
use runmat_value::{ObjectInstance, Value};

/// The payload properties of a value-array object this module transposes, or
/// `None` when the class is not one of them (user classes dispatch to their
/// own methods instead).
fn payload_planes(object: &ObjectInstance) -> BuiltinResult<Option<Vec<String>>> {
    if object.selected_class().is_some() || object.has_native_payload() {
        return Ok(None);
    }
    if object.is_class(standard::CATEGORICAL) {
        return Ok(object
            .property("Codes")
            .is_some()
            .then(|| vec!["Codes".to_string()]));
    }
    if !(object.is_class(standard::DATETIME)
        || object.is_class(standard::DURATION)
        || object.is_class(standard::CALENDAR_DURATION)
        || object.is_class(standard::NOMINAL))
    {
        return Ok(None);
    }
    let Some(declaration) = runmat_builtins::standard_class_array_shape(object.class_name()) else {
        return Ok(None);
    };
    Ok(Some(
        crate::builtins::common::shape::payload_properties(object, declaration)?
            .into_iter()
            .map(|name| name.0.clone())
            .collect(),
    ))
}

/// Swap the first two dimensions of every payload plane. Returns `None` when
/// `object` is not an object-backed value array.
pub(super) fn transpose_value_array(
    builtin: &'static str,
    object: &ObjectInstance,
    invalid: impl Fn(String) -> crate::RuntimeError,
) -> Option<BuiltinResult<Value>> {
    let planes = match payload_planes(object) {
        Ok(Some(planes)) => planes,
        Ok(None) => return None,
        Err(error) => return Some(Err(error)),
    };
    Some(transpose_planes(builtin, object, &planes, invalid))
}

fn transpose_planes(
    builtin: &'static str,
    object: &ObjectInstance,
    planes: &[String],
    invalid: impl Fn(String) -> crate::RuntimeError,
) -> BuiltinResult<Value> {
    let mut updates = Vec::with_capacity(planes.len());
    for name in planes {
        let plane = object
            .property(name)
            .ok_or_else(|| invalid(format!("{builtin}: array payload {name} is missing")))?;
        let transposed = match plane {
            Value::Tensor(tensor) => {
                if !super::is_vector_or_matrix_shape(tensor.shape()) {
                    return Err(invalid(format!(
                            "{builtin}: N-D arrays are not supported; use permute to reorder N-D dimensions"
                        )));
                }
                let rank = tensor.shape().len().max(2);
                let mut order: Vec<usize> = (1..=rank).collect();
                order.swap(0, 1);
                Value::Tensor(permute_tensor(builtin, tensor.clone(), &order)?)
            }
            // Scalar storage forms are their own transpose.
            scalar @ (Value::Num(_) | Value::Int(_) | Value::Bool(_)) => scalar.clone(),
            _ => {
                return Err(invalid(format!(
                    "{builtin}: array payload {name} has invalid storage"
                )))
            }
        };
        updates.push((name.as_str(), transposed));
    }
    let runtime = crate::context::legacy::active();
    let mut output = object.clone();
    crate::execution::object::replacement::replace_properties(
        runtime.as_ref(),
        &mut output,
        updates.iter().map(|(name, value)| (*name, value)),
        |message, cause| {
            crate::context::host_allocation::host_allocation_runtime_error(
                runtime.as_ref(),
                "RunMat:transpose:AllocationFailed",
                message,
                cause,
            )
        },
        &invalid,
    )?;
    Ok(Value::Object(output))
}
