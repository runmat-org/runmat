use super::*;
use crate::execution::RootedValue;

pub(super) async fn datetime_indexing(
    runtime: Option<&crate::context::RuntimeContext>,
    obj: Value,
    payload: Value,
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

    let Value::Cell(cell) = payload else {
        return Err(datetime_error(
            "datetime.subsref: indexing payload must be a cell array",
        ));
    };
    if cell.data().is_empty() {
        if zoned.is_some() {
            return RootedValue::new(Value::Object(object.clone()))
                .map_err(|error| error.into_runtime_error());
        }
        return RootedValue::new(datetime_object_from_serial_tensor(
            runtime, serials, format,
        )?)
        .map_err(|error| error.into_runtime_error());
    }
    if cell.data().len() != 1 {
        return Err(datetime_error(
            "datetime.subsref: only linear datetime indexing is currently supported",
        ));
    }
    let selector = cell.data()[0].clone();
    let selector = match selector {
        Value::Tensor(tensor) => tensor,
        Value::Num(value) => Tensor::new(vec![value], vec![1, 1])
            .map_err(|err| datetime_error(format!("datetime.subsref: {err}")))?,
        Value::Int(value) => {
            Tensor::new_integer(runmat_value::IntegerStorage::from_scalar(value), vec![1, 1])
                .map_err(|err| datetime_error(format!("datetime.subsref: {err}")))?
        }
        Value::LogicalArray(logical) => tensor::logical_to_tensor(&logical)
            .map_err(|err| datetime_error(format!("datetime.subsref: {err}")))?,
        other => {
            return Err(datetime_error(format!(
                "datetime.subsref: unsupported index value {__vt_other}",
                __vt_other = crate::value_text!(other)
            )))
        }
    };
    let indexed = crate::perform_indexing(
        &Value::Tensor(serials),
        &tensor::tensor_values_f64(&selector),
    )
    .await
    .map_err(|err| datetime_error(format!("datetime.subsref: {}", err.message())))?;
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
    let (months, days) = calendar_duration_tensors_from_value(&obj).map_err(|_| {
        datetime_error("calendarDuration.subsref: receiver must be a calendarDuration object")
    })?;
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
    RootedValue::new(calendar_duration_object_from_tensors(
        runtime, months, days,
    )?)
    .map_err(|error| error.into_runtime_error())
}
