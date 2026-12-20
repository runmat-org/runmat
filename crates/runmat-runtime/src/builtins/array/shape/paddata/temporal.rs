//! Reuse numeric padding for canonical temporal components and replace metadata once.
use super::*;
use crate::execution::RootedValue;
use runmat_types::standard;

fn component<'a>(object: &'a runmat_value::ObjectInstance, name: &str) -> BuiltinResult<&'a Value> {
    match object.property(name) {
        Some(value @ Value::Num(_)) => Ok(value),
        Some(value @ Value::Tensor(tensor)) if tensor.integer_storage().is_none() => Ok(value),
        _ => Err(invalid(
            "temporal padding requires real floating host component storage",
        )),
    }
}
fn shape(value: &Value) -> &[usize] {
    match value {
        Value::Tensor(value) => value.shape(),
        _ => &[1, 1],
    }
}
fn scalar(value: &Value) -> bool {
    match value {
        Value::Num(_) => true,
        Value::Tensor(value) => value.len() == 1,
        _ => false,
    }
}
pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    target: &Value,
    options: controls::Options<'_>,
    missing: bool,
) -> BuiltinResult<RootedValue> {
    let owner = HostAllocationReceipt::capture_owner(runtime)
        .map_err(|cause| allocation(runtime, cause))?;
    let authority = || match &owner {
        Some(owner) => owner
            .check(runtime.expect("owner has runtime"))
            .map_err(|cause| allocation(runtime, cause)),
        None => check(runtime, None),
    };
    authority()?;
    let source = RootedValue::in_optional_context(value.clone(), runtime)?;
    let fill = options
        .fill
        .map(|value| RootedValue::in_optional_context(value.clone(), runtime))
        .transpose()?;
    let Value::Object(object) = source.value() else {
        unreachable!("temporal dispatcher")
    };
    let datetime = object.is_class(standard::DATETIME);
    let calendar = object.is_class(standard::CALENDAR_DURATION);
    let fields: &[&str] = if datetime {
        &[runmat_builtins::DATETIME_SERIAL_PROPERTY]
    } else if calendar
        && object
            .property(runmat_builtins::CALENDAR_SECONDS_PROPERTY)
            .is_some()
    {
        &[
            runmat_builtins::CALENDAR_MONTHS_PROPERTY,
            runmat_builtins::CALENDAR_DAYS_PROPERTY,
            runmat_builtins::CALENDAR_SECONDS_PROPERTY,
        ]
    } else if calendar {
        &[
            runmat_builtins::CALENDAR_MONTHS_PROPERTY,
            runmat_builtins::CALENDAR_DAYS_PROPERTY,
        ]
    } else {
        &[runmat_builtins::DURATION_DAYS_PROPERTY]
    };
    let custom = match fill.as_ref().map(RootedValue::value) {
        None => None,
        Some(Value::Tensor(value)) if value.is_empty() => None,
        Some(Value::Object(fill))
            if (datetime && fill.is_class(standard::DATETIME))
                || (calendar && fill.is_class(standard::CALENDAR_DURATION))
                || (!datetime && !calendar && fill.is_class(standard::DURATION)) =>
        {
            Some(fill)
        }
        _ => {
            return Err(invalid(
                "temporal FillValue must be a scalar of the input class, or []",
            ))
        }
    };
    if let Some(fill) = custom {
        if calendar
            && fields.len() == 2
            && fill
                .property(runmat_builtins::CALENDAR_SECONDS_PROPERTY)
                .is_some()
        {
            return Err(invalid("elapsed FillValue requires an elapsed component"));
        }
    }
    let first = component(object, fields[0])?;
    for &name in fields {
        if shape(component(object, name)?) != shape(first) {
            return Err(invalid("temporal components must have matching shapes"));
        }
        if let Some(fill) = custom {
            if name == runmat_builtins::CALENDAR_SECONDS_PROPERTY && fill.property(name).is_none() {
                continue;
            }
            if !scalar(component(fill, name)?) {
                return Err(invalid("temporal FillValue must be scalar"));
            }
        }
    }
    let default = Value::Num(if datetime || missing { f64::NAN } else { 0.0 });
    // The fixed component set needs no dynamically allocated replacement list.
    let mut results: [Option<RootedValue>; 3] = [None, None, None];
    for (index, &name) in fields.iter().enumerate() {
        let fill = custom
            .filter(|v| {
                name != runmat_builtins::CALENDAR_SECONDS_PROPERTY || v.property(name).is_some()
            })
            .map(|fill| component(fill, name))
            .transpose()?
            .unwrap_or(&default);
        let result = numeric::evaluate(
            runtime,
            component(object, name)?,
            target,
            controls::Options {
                fill: Some(fill),
                ..options
            },
        )
        .await?;
        results[index] = Some(RootedValue::in_optional_context(result, runtime)?);
        authority()?;
    }
    let mut destination = object.clone();
    crate::execution::object::replacement::replace_properties(
        runtime,
        &mut destination,
        fields.iter().enumerate().map(|(index, &name)| {
            (
                name,
                results[index]
                    .as_ref()
                    .expect("component initialized")
                    .value(),
            )
        }),
        |_, cause| allocation(runtime, cause),
        invalid,
    )?;
    authority()?;
    RootedValue::in_optional_context(Value::Object(destination), runtime)
}
