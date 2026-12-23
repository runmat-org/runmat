use super::*;
use crate::execution::RootedValue;

pub(super) async fn datetime_assign(
    runtime: Option<&crate::context::RuntimeContext>,
    obj: Value,
    step: crate::object::indexing::ObjectSubscript,
    rhs: Value,
) -> BuiltinResult<RootedValue> {
    use runmat_value::zoned_datetime::ZonedArray;
    let Value::Object(object) = obj else {
        return Err(datetime_error("Expected a datetime array"));
    };
    let format = format_for_object(&object)?;
    let replacement = match &rhs {
        Value::Tensor(t) if tensor::tensor_element_len(t) == 0 => None,
        Value::Object(o) if o.is_class(super::capabilities::DATETIME_CLASS) => Some(o),
        _ => return Err(datetime_error("Expected a datetime value or []")),
    };
    let src = replacement
        .map(ZonedArray::from_object)
        .transpose()
        .map_err(datetime_error)?
        .flatten();
    let result = if let Some(base) = ZonedArray::from_object(&object).map_err(datetime_error)? {
        let missing = if src.is_none() {
            replacement.map(serial_tensor_for_object).transpose()?
        } else {
            None
        };
        if missing
            .as_ref()
            .is_some_and(|t| tensor::tensor_values_f64_cow(t).iter().any(|v| !v.is_nan()))
        {
            return Err(datetime_error(
                "Cannot combine zoned and unzoned datetime values",
            ));
        }
        let shape = src
            .map(|z| z.shape())
            .or_else(|| missing.as_ref().map(|t| t.shape()));
        let positions =
            tensor::temporal_assignment_positions(runtime, step, base.shape(), shape).await?;
        let mut instants =
            tensor::allocate_values(tensor::tensor_element_len(&positions), |_| None)?;
        for (i, instant) in instants.iter_mut().enumerate() {
            let pos = tensor::tensor_value_f64(&positions, i);
            if pos > 0. {
                *instant = base.at(pos as usize - 1).map_err(datetime_error)?;
            } else if pos < 0. {
                if let Some(z) = src {
                    *instant = z.at((-pos) as usize - 1).map_err(datetime_error)?;
                }
            }
        }
        datetime_object_from_zoned_instants_shaped(
            runtime,
            base.zone(),
            positions.shape(),
            &format,
            &instants,
        )
        .await?
    } else {
        if src.is_some() {
            return Err(datetime_error(
                "Cannot combine zoned and unzoned datetime values",
            ));
        }
        let base = serial_tensor_for_object(&object)?;
        let values = replacement.map(serial_tensor_for_object).transpose()?;
        let serials = tensor::assign_temporal_values(runtime, step, &base, values.as_ref()).await?;
        datetime_object_from_serial_tensor(runtime, serials, format)?
    };
    RootedValue::new(result).map_err(|e| e.into_runtime_error())
}

pub(crate) async fn datetime_indexing(
    runtime: Option<&crate::context::RuntimeContext>,
    obj: Value,
    step: crate::object::indexing::ObjectSubscript,
) -> BuiltinResult<RootedValue> {
    let Value::Object(object) = obj else {
        return Err(datetime_error(
            "datetime.subsref: receiver must be a datetime object",
        ));
    };
    let format = format_for_object(&object)?;
    let zoned =
        runmat_value::zoned_datetime::ZonedArray::from_object(&object).map_err(datetime_error)?;
    // A zoned array indexes the element positions, then gathers the instants.
    let serials = match zoned {
        Some(zoned) => Tensor::new(
            (0..zoned.len()).map(|index| index as f64).collect(),
            zoned.shape().to_vec(),
        )
        .map_err(|err| datetime_error(format!("datetime.subsref: {err}")))?,
        None => serial_tensor_for_object(&object)?,
    };
    let crate::object::indexing::ObjectIndexSelector::IndexValues { components } = step.selector()
    else {
        return Err(datetime_error("datetime.subsref: invalid index selector"));
    };
    if components.is_empty() {
        return RootedValue::new(Value::Object(object.clone()))
            .map_err(|error| error.into_runtime_error());
    }
    // One index plan, as for numeric arrays: `t(1:0)` is 1x0, `t([3 1])`
    // keeps the selector's shape and `t(2,:)` selects a row.
    let index_error =
        |err: crate::RuntimeError| datetime_error(format!("datetime.subsref: {}", err.message()));
    let selectors =
        crate::indexing::selectors::build_component_selectors(components, serials.shape(), false)
            .await
            .map_err(index_error)?;
    let plan =
        crate::indexing::plan::build_index_plan(&selectors, components.len(), serials.shape())
            .map_err(index_error)?;
    let indexed = crate::indexing::value::read_with_plan(Value::Tensor(serials), &plan)
        .map_err(index_error)?;
    let indexed_serials = match indexed {
        Value::Num(value) => Tensor::new(vec![value], vec![1, 1])
            .map_err(|err| datetime_error(format!("datetime.subsref: {err}")))?,
        Value::Tensor(tensor) => tensor,
        other => {
            return Err(datetime_error(format!(
                "datetime.subsref: unexpected indexing result {__vt_other}",
                __vt_other = crate::value_text!(other)
            )))
        }
    };
    if let Some(zoned) = zoned {
        let instants = tensor::tensor_values_f64(&indexed_serials)
            .into_iter()
            .map(|position| zoned.at(position as usize).map_err(datetime_error))
            .collect::<BuiltinResult<Vec<_>>>()?;
        let value = datetime_object_from_zoned_instants_shaped(
            runtime,
            zoned.zone(),
            indexed_serials.shape(),
            &format,
            &instants,
        )
        .await?;
        return RootedValue::new(value).map_err(|error| error.into_runtime_error());
    }
    RootedValue::new(datetime_object_from_serial_tensor(
        runtime,
        indexed_serials,
        format,
    )?)
    .map_err(|error| error.into_runtime_error())
}

/// `c(idx)` on a calendarDuration array: one index plan selects the month and
/// day components together, so the result keeps the selected shape.
pub(super) async fn calendar_duration_indexing(
    runtime: Option<&crate::context::RuntimeContext>,
    obj: Value,
    step: crate::object::indexing::ObjectSubscript,
) -> BuiltinResult<RootedValue> {
    let interval = Interval::read(&obj).map_err(|_| {
        datetime_error("calendarDuration.subsref: receiver must be a calendarDuration object")
    })?;
    let Interval {
        months,
        days,
        seconds,
        method,
    } = interval;
    let crate::object::indexing::ObjectIndexSelector::IndexValues { components } = step.selector()
    else {
        return Err(datetime_error(
            "calendarDuration.subsref: invalid index selector",
        ));
    };
    if components.is_empty() {
        return RootedValue::new(obj).map_err(|error| error.into_runtime_error());
    }
    let index_error = |err: crate::RuntimeError| {
        datetime_error(format!("calendarDuration.subsref: {}", err.message()))
    };
    let selectors =
        crate::indexing::selectors::build_component_selectors(components, months.shape(), false)
            .await
            .map_err(index_error)?;
    let plan =
        crate::indexing::plan::build_index_plan(&selectors, components.len(), months.shape())
            .map_err(index_error)?;
    let read = |values: Tensor| -> BuiltinResult<Tensor> {
        let indexed = crate::indexing::value::read_with_plan(Value::Tensor(values), &plan)
            .map_err(index_error)?;
        tensor::value_into_tensor_for("calendarDuration index", indexed)
            .map_err(|message| datetime_error(format!("calendarDuration.subsref: {message}")))
    };
    let months = read(months)?;
    let days = read(days)?;
    RootedValue::new(
        Interval {
            months,
            days,
            seconds: seconds.map(read).transpose()?,
            method,
        }
        .publish(runtime)?,
    )
    .map_err(|error| error.into_runtime_error())
}
