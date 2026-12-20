use super::*;

pub fn is_duration_object(value: &Value) -> bool {
    matches!(value, Value::Object(obj) if obj.is_class(DURATION_CLASS))
}

/// Borrow canonical host storage without copying a tensor or promoting a legacy
/// scalar. The caller keeps the original object rooted while using this view.
pub(crate) fn duration_host_component(value: &Value) -> BuiltinResult<&Value> {
    validate_duration_operand(value, false)?;
    let Value::Object(object) = value else {
        return Err(duration_error(
            DurationErrorKind::InvalidArgument,
            "duration: expected a duration value",
        ));
    };
    match object.property(DAYS_FIELD) {
        Some(component @ Value::Num(_)) => Ok(component),
        Some(component @ Value::Tensor(tensor)) if tensor.integer_storage().is_none() => {
            Ok(component)
        }
        _ => Err(duration_error(
            DurationErrorKind::InvalidObject,
            "duration: summary requires canonical host day storage",
        )),
    }
}

/// Replace only the linear component of an unpublished copy. The original
/// class, Format and other metadata remain owned by the object transaction.
pub(crate) fn duration_with_host_component(
    runtime: Option<&crate::context::RuntimeContext>,
    source: &Value,
    component: &Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "duration",
        "duration summary component replacement requires an unrestricted workspace",
    )?;
    duration_host_component(source)?;
    if !matches!(component, Value::Num(_))
        && !matches!(component, Value::Tensor(tensor) if tensor.integer_storage().is_none())
    {
        return Err(duration_error(
            DurationErrorKind::InvalidObject,
            "duration: replacement requires real host day storage",
        ));
    }
    let source = crate::execution::RootedValue::in_optional_context(source.clone(), runtime)?;
    let component = crate::execution::RootedValue::in_optional_context(component.clone(), runtime)?;
    let Value::Object(object) = source.value() else {
        unreachable!("validated duration")
    };
    let mut object = object.clone();
    crate::execution::object::replacement::replace_properties(
        runtime,
        &mut object,
        std::iter::once((DAYS_FIELD, component.value())),
        |_, cause| {
            let mut error = crate::context::host_allocation::host_allocation_runtime_error(
                runtime,
                "RunMat:duration:HostAllocation",
                "duration component replacement authority failed",
                cause,
            );
            error.gpu_gather_retry = crate::GpuGatherRetry::Never;
            error
        },
        |message| duration_error(DurationErrorKind::InvalidObject, message),
    )?;
    crate::execution::RootedValue::in_optional_context(Value::Object(object), runtime)
}

pub(super) fn validate_duration_operand(value: &Value, numeric_allowed: bool) -> BuiltinResult<()> {
    match value {
        Value::Object(object) if object.is_class(DURATION_CLASS) => {
            match object.properties().get(DAYS_FIELD) {
                Some(Value::Num(_) | Value::Tensor(_)) => Ok(()),
                Some(Value::GpuTensor(handle))
                    if handle.physical().storage()
                        == runmat_accelerate_api::GpuTensorStorage::Real =>
                {
                    Ok(())
                }
                Some(_) => Err(duration_error(
                    DurationErrorKind::InvalidObject,
                    "duration: invalid internal day storage",
                )),
                None => Err(duration_error(
                    DurationErrorKind::InvalidObject,
                    "duration: missing internal day storage",
                )),
            }
        }
        Value::Num(_)
        | Value::Int(_)
        | Value::Bool(_)
        | Value::Tensor(_)
        | Value::LogicalArray(_)
            if numeric_allowed =>
        {
            Ok(())
        }
        Value::GpuTensor(handle)
            if numeric_allowed
                && handle.physical().storage() == runmat_accelerate_api::GpuTensorStorage::Real =>
        {
            Ok(())
        }
        _ => Err(duration_error(
            DurationErrorKind::InvalidArgument,
            "duration: expected a duration or real numeric value",
        )),
    }
}

fn operand_shape(value: &Value) -> BuiltinResult<Vec<usize>> {
    match value {
        Value::Object(object) if object.is_class(DURATION_CLASS) => {
            match object.properties().get(DAYS_FIELD) {
                Some(Value::Tensor(tensor)) => Ok(tensor.shape().to_vec()),
                Some(Value::Num(_)) => Ok(vec![1, 1]),
                Some(Value::GpuTensor(handle)) => Ok(handle.shape().to_vec()),
                _ => Err(duration_error(
                    DurationErrorKind::InvalidObject,
                    "duration: invalid internal day storage",
                )),
            }
        }
        Value::Tensor(tensor) => Ok(tensor.shape().to_vec()),
        Value::LogicalArray(array) => Ok(array.shape.to_vec()),
        Value::GpuTensor(handle) => Ok(handle.shape().to_vec()),
        _ => Ok(vec![1, 1]),
    }
}

pub(super) fn preflight_operand_shapes(lhs: &Value, rhs: &Value, op: &str) -> BuiltinResult<()> {
    let left = operand_shape(lhs)?;
    let right = if crate::builtins::datetime::is_datetime_object(rhs) {
        crate::builtins::datetime::serials_from_datetime_value(rhs)?
            .shape()
            .to_vec()
    } else {
        operand_shape(rhs)?
    };
    crate::builtins::common::broadcast::BroadcastPlan::new(&left, &right).map_err(|err| {
        duration_error(
            DurationErrorKind::ShapeMismatch,
            format!("duration.{op}: {err}"),
        )
    })?;
    Ok(())
}

pub(super) async fn duration_days_operand(
    value: &Value,
    numeric_allowed: bool,
) -> BuiltinResult<Tensor> {
    validate_duration_operand(value, numeric_allowed)?;
    match value {
        Value::Object(object) if object.is_class(DURATION_CLASS) => {
            let days = object
                .properties()
                .get(DAYS_FIELD)
                .expect("validated duration day storage");
            if matches!(days, Value::GpuTensor(_)) {
                crate::compatibility::ensure_builtin_extension_enabled(
                    &DURATION_GPU_INPUT_EXTENSION,
                    BUILTIN_NAME,
                )?;
                let gathered = gather_if_needed_async(days).await?;
                match gathered {
                    Value::Tensor(tensor) => Ok(tensor),
                    _ => Err(duration_error(
                        DurationErrorKind::InvalidObject,
                        "duration: invalid gathered day storage",
                    )),
                }
            } else {
                duration_tensor_from_duration_value(value)
            }
        }
        Value::GpuTensor(_) => {
            crate::compatibility::ensure_builtin_extension_enabled(
                &DURATION_GPU_INPUT_EXTENSION,
                BUILTIN_NAME,
            )?;
            let gathered = gather_if_needed_async(value).await?;
            component_tensor(gathered, "numeric day count")
        }
        _ => component_tensor(value.clone(), "numeric day count"),
    }
}

pub(super) fn broadcast_duration_days(
    lhs: &Tensor,
    rhs: &Tensor,
) -> BuiltinResult<(Vec<f64>, Vec<f64>, Vec<usize>)> {
    let plan = crate::builtins::common::broadcast::BroadcastPlan::new(lhs.shape(), rhs.shape())
        .map_err(|err| duration_error(DurationErrorKind::ShapeMismatch, err))?;
    let lhs_values = tensor::tensor_values_f64_cow(lhs);
    let rhs_values = tensor::tensor_values_f64_cow(rhs);
    let mut left = Vec::with_capacity(plan.len());
    let mut right = Vec::with_capacity(plan.len());
    for (_, lhs_index, rhs_index) in plan.iter() {
        left.push(lhs_values[lhs_index]);
        right.push(rhs_values[rhs_index]);
    }
    Ok((left, right, plan.output_shape().to_vec()))
}

pub(super) fn scalar_text(value: &Value, context: &str) -> BuiltinResult<String> {
    match value {
        Value::String(text) => {
            Ok(
                duration_nonmissing_text(text, context, DurationErrorKind::InvalidArgument)?
                    .to_owned(),
            )
        }
        Value::StringArray(array) if array.data().len() == 1 => Ok(duration_nonmissing_text(
            &array.data()[0],
            context,
            DurationErrorKind::InvalidArgument,
        )?
        .to_owned()),
        Value::CharArray(array) if array.rows == 1 => Ok(runmat_value::decode_utf16_code_units(
            array.data(),
        )
        .map_err(|source| {
            let mut error = duration_error(DurationErrorKind::InvalidArgument, source.to_string());
            error.source = Some(Box::new(source));
            error
        })?),
        _ => Err(duration_error(
            DurationErrorKind::InvalidArgument,
            format!("duration: {context} must be a string scalar or character vector"),
        )),
    }
}

pub(crate) fn validate_duration_format(format: &str) -> BuiltinResult<()> {
    if matches!(
        format,
        "hh:mm:ss" | "hh:mm" | "mm:ss" | "s" | "ss" | "y" | "d" | "h" | "m" | "ms"
    ) {
        Ok(())
    } else {
        Err(duration_error(
            DurationErrorKind::InvalidFormat,
            format!("duration: unsupported Format value '{format}'"),
        ))
    }
}

pub(super) fn parse_trailing_format(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<(usize, Option<String>)> {
    let mut positional_end = args.len();
    let mut format = None;

    while positional_end >= 2 {
        let name = match scalar_text(&args[positional_end - 2], "option name") {
            Ok(text) => text,
            Err(_) => break,
        };
        if !name.trim().eq_ignore_ascii_case("format") {
            break;
        }
        let value = scalar_text(&args[positional_end - 1], "Format option")?;
        validate_duration_format(&value)?;
        format = Some(value);
        positional_end -= 2;
    }

    Ok((positional_end, format))
}

pub(super) fn tensor_from_numeric(value: Value, context: &str) -> BuiltinResult<Tensor> {
    tensor::value_into_tensor_for(context, value).map_err(|message| {
        duration_error(
            DurationErrorKind::InvalidArgument,
            format!("duration: {message}"),
        )
    })
}

pub(super) fn component_tensor(value: Value, context: &str) -> BuiltinResult<Tensor> {
    let tensor = tensor_from_numeric(value, context)?;
    let shape = if tensor.shape().is_empty() {
        vec![1, 1]
    } else {
        tensor.shape().to_vec()
    };
    let values = tensor::tensor_into_values_f64(tensor);
    Tensor::new(values, shape)
        .map_err(|err| duration_error(DurationErrorKind::Internal, format!("duration: {err}")))
}

pub(super) fn format_for_object(obj: &ObjectInstance) -> BuiltinResult<String> {
    Ok(match obj.properties().get(FORMAT_FIELD) {
        Some(Value::String(text)) => {
            duration_nonmissing_text(text, "Format", DurationErrorKind::InvalidFormat)?.to_owned()
        }
        Some(Value::StringArray(array)) if array.data().len() == 1 => {
            duration_nonmissing_text(&array.data()[0], "Format", DurationErrorKind::InvalidFormat)?
                .to_owned()
        }
        Some(Value::CharArray(array)) if array.rows == 1 => {
            runmat_value::decode_utf16_code_units(array.data()).map_err(|source| {
                let mut error =
                    duration_error(DurationErrorKind::InvalidFormat, source.to_string());
                error.source = Some(Box::new(source));
                error
            })?
        }
        _ => DEFAULT_DURATION_FORMAT.to_string(),
    })
}

pub(crate) fn duration_tensor_from_duration_value(value: &Value) -> BuiltinResult<Tensor> {
    match value {
        Value::Object(obj) if obj.is_class(DURATION_CLASS) => {
            match obj.properties().get(DAYS_FIELD) {
                Some(Value::Tensor(tensor)) => Ok(tensor.clone()),
                Some(Value::Num(value)) => Tensor::new(vec![*value], vec![1, 1]).map_err(|err| {
                    duration_error(DurationErrorKind::Internal, format!("duration: {err}"))
                }),
                Some(other) => Err(duration_error(
                    DurationErrorKind::InvalidObject,
                    format!(
                        "duration: invalid internal day storage {__vt_other}",
                        __vt_other = crate::value_text!(other)
                    ),
                )),
                None => Err(duration_error(
                    DurationErrorKind::InvalidObject,
                    "duration: missing internal day storage",
                )),
            }
        }
        _ => Err(duration_error(
            DurationErrorKind::InvalidArgument,
            "duration: expected a duration value",
        )),
    }
}

pub(crate) fn duration_format_from_value(value: &Value) -> BuiltinResult<String> {
    match value {
        Value::Object(obj) if obj.is_class(DURATION_CLASS) => format_for_object(obj),
        _ => Ok(DEFAULT_DURATION_FORMAT.to_string()),
    }
}

pub(crate) fn duration_object_from_days_tensor(
    runtime: Option<&crate::context::RuntimeContext>,
    days: Tensor,
    format: impl Into<String>,
) -> BuiltinResult<Value> {
    let fields = [
        (DAYS_FIELD, Value::Tensor(days)),
        (FORMAT_FIELD, Value::string(format.into())),
    ];
    let object = crate::execution::object::construct_object_from_borrowed_fields(
        runtime,
        DURATION_CLASS.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
    )?;
    Ok(object.into_value_and_lease().0)
}

/// Publish an already admitted day column and its scalar Format on the same
/// original owner. Preserve the start or step format. Sample rates generate seconds.
pub(crate) fn duration_object_from_captured_days(
    runtime: &crate::context::RuntimeContext,
    captured: &crate::context::host_allocation::CapturedHostAllocation,
    days: Tensor,
    start: Option<&Value>,
) -> BuiltinResult<crate::execution::RootedValue> {
    let format = match start {
        Some(Value::Object(start)) if start.is_class(DURATION_CLASS) => {
            start.property(FORMAT_FIELD)
        }
        _ => None,
    };
    let format = match format {
        Some(format @ Value::String(_)) => {
            crate::call::argument_text::convert_staged_captured(format, runtime, captured)?
        }
        Some(format @ Value::StringArray(array)) if array.data().len() == 1 => {
            crate::call::argument_text::convert_staged_captured(format, runtime, captured)?
        }
        Some(Value::CharArray(array)) if array.rows == 1 => {
            crate::call::argument_text::copy_chars_captured(array.data(), runtime, captured)?
        }
        _ => crate::call::argument_text::copy_parts_captured(&["s"], runtime, captured)?,
    };
    let fields = [
        (DAYS_FIELD, Value::Tensor(days)),
        (FORMAT_FIELD, Value::String(format.into())),
    ];
    crate::execution::object::construct_object_with_metadata_in_captured_context(
        runtime,
        captured,
        DURATION_CLASS.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
        None,
        None,
    )
}

pub(super) fn duration_object_from_days(
    runtime: Option<&crate::context::RuntimeContext>,
    days: Vec<f64>,
    shape: Vec<usize>,
    format: impl Into<String>,
) -> BuiltinResult<Value> {
    let tensor = Tensor::new(days, shape)
        .map_err(|err| duration_error(DurationErrorKind::Internal, format!("duration: {err}")))?;
    duration_object_from_days_tensor(runtime, tensor, format)
}

pub(super) async fn duration_unit_value(
    value: Value,
    unit_name: &str,
    days_per_unit: f64,
) -> BuiltinResult<Value> {
    // Divide by the exact integer scale when storing sub-day units. Multiplying
    // by a rounded fraction of a day can move whole hours by one ulp.
    let units_per_day = (days_per_unit < 1.0).then(|| days_per_unit.recip());
    if is_duration_object(&value) {
        let days = duration_days_operand(&value, false).await?;
        let day_values = tensor::tensor_values_f64_cow(&days);
        let data = day_values
            .iter()
            .map(|day| match units_per_day {
                Some(scale) => day * scale,
                None => day / days_per_unit,
            })
            .collect::<Vec<_>>();
        return if days.shape().iter().product::<usize>() == 1 {
            Ok(Value::Num(data[0]))
        } else {
            Ok(Value::Tensor(
                Tensor::new(data, days.shape().to_vec()).map_err(|err| {
                    duration_error(DurationErrorKind::Internal, format!("{unit_name}: {err}"))
                })?,
            ))
        };
    }
    let numeric = duration_days_operand(&value, true).await?;
    let shape = numeric.shape().to_vec();
    let values = tensor::tensor_into_values_f64(numeric);
    let days = values
        .iter()
        .map(|value| {
            let days = match units_per_day {
                Some(scale) => value / scale,
                None => value * days_per_unit,
            };
            if value.is_finite() && !days.is_finite() {
                Err(duration_error(
                    DurationErrorKind::OutOfRange,
                    format!("{unit_name}: resulting duration is outside supported range"),
                ))
            } else {
                Ok(days)
            }
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let format = match unit_name {
        "years" => "y",
        "days" => "d",
        "hours" => "h",
        "minutes" => "m",
        "seconds" => "s",
        "milliseconds" => "ms",
        _ => DEFAULT_DURATION_FORMAT,
    };
    duration_object_from_days(None, days, shape, format)
}

pub(super) fn broadcast_component_data(
    arrays: &[Tensor],
    labels: &[&str],
) -> BuiltinResult<(Vec<Vec<f64>>, Vec<usize>)> {
    let mut target_shape = None;

    for array in arrays {
        let len = array.len();
        if len != 1 {
            let shape = array.shape().to_vec();
            if let Some(existing) = &target_shape {
                if existing != &shape {
                    return Err(duration_error(
                        DurationErrorKind::ShapeMismatch,
                        "duration: non-scalar component inputs must have matching sizes",
                    ));
                }
            } else {
                target_shape = Some(shape);
            }
        }
    }

    let target_shape = target_shape.unwrap_or_else(|| vec![1, 1]);
    let target_len = target_shape.iter().product::<usize>();
    let mut broadcasted = Vec::with_capacity(arrays.len());
    for (idx, array) in arrays.iter().enumerate() {
        let values = array
            .as_f64_slice()
            .expect("duration components are normalized to double storage");
        if values.len() == 1 {
            broadcasted.push(vec![values[0]; target_len]);
        } else if values.len() == target_len && array.shape() == target_shape {
            broadcasted.push(values.to_vec());
        } else {
            return Err(duration_error(
                DurationErrorKind::ShapeMismatch,
                format!(
                    "duration: {} input size does not match the other components",
                    labels[idx]
                ),
            ));
        }
    }

    Ok((broadcasted, target_shape))
}

pub(super) fn build_from_components(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
    format: Option<String>,
) -> BuiltinResult<Value> {
    let labels = ["hours", "minutes", "seconds", "milliseconds"];
    let mut arrays = Vec::with_capacity(args.len());
    for (idx, arg) in args.into_iter().enumerate() {
        arrays.push(component_tensor(arg, labels[idx])?);
    }
    while arrays.len() < 4 {
        arrays.push(Tensor::new(vec![0.0], vec![1, 1]).unwrap());
    }

    let (broadcasted, shape) = broadcast_component_data(&arrays, &labels)?;
    let len = broadcasted[0].len();
    let mut days = Vec::with_capacity(len);
    for idx in 0..len {
        let total_seconds = broadcasted[0][idx] * 3600.0
            + broadcasted[1][idx] * 60.0
            + broadcasted[2][idx]
            + broadcasted[3][idx] / 1000.0;
        days.push(total_seconds / SECONDS_PER_DAY);
    }

    duration_object_from_days(
        runtime,
        days,
        shape,
        format.unwrap_or_else(|| DEFAULT_DURATION_FORMAT.to_string()),
    )
}

pub(super) fn is_public_duration_matrix(value: &Value) -> bool {
    match value {
        Value::Tensor(tensor) => tensor.shape().len() <= 2 && tensor.cols() == 3,
        Value::LogicalArray(array) => {
            array.shape.len() <= 2 && array.shape.get(1).copied().unwrap_or(1) == 3
        }
        Value::GpuTensor(handle) => {
            handle.shape().len() <= 2 && handle.shape().get(1).copied().unwrap_or(1) == 3
        }
        _ => false,
    }
}

pub(super) fn is_numeric_duration_input(value: &Value) -> bool {
    matches!(
        value,
        Value::Num(_) | Value::Int(_) | Value::Bool(_) | Value::Tensor(_) | Value::LogicalArray(_)
    ) || matches!(value, Value::GpuTensor(handle) if handle.physical().storage() == runmat_accelerate_api::GpuTensorStorage::Real)
}

pub(super) fn build_from_matrix(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
    format: Option<String>,
) -> BuiltinResult<Value> {
    let matrix = component_tensor(value, "X")?;
    if matrix.shape().len() > 2 || matrix.cols() != 3 {
        return Err(duration_error(
            DurationErrorKind::InvalidArgument,
            "duration: X must be a numeric matrix with exactly three columns",
        ));
    }
    let rows = matrix.rows();
    let values = matrix
        .as_f64_slice()
        .expect("duration matrix is normalized to double storage");
    let mut days = Vec::with_capacity(rows);
    for row in 0..rows {
        let total_seconds =
            values[row] * 3600.0 + values[row + rows] * 60.0 + values[row + 2 * rows];
        days.push(total_seconds / SECONDS_PER_DAY);
    }
    duration_object_from_days(
        runtime,
        days,
        vec![rows, 1],
        format.unwrap_or_else(|| DEFAULT_DURATION_FORMAT.to_string()),
    )
}
pub(super) async fn gather_retained_args(
    args: crate::call::BuiltinArguments,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<crate::call::BuiltinArguments> {
    args.try_map_preserving_roots_async(args.len(), runtime, async |index| {
        let gather = gather_if_needed_async(&args[index]);
        match runtime {
            Some(runtime) => runtime.scope(gather).await,
            None => gather.await,
        }
        .map_err(|err| duration_error_from(DurationErrorKind::InvalidArgument, "duration: ", err))
    })
    .await
}

pub(super) fn duration_nonmissing_text<'a>(
    text: &'a runmat_value::StringElement,
    context: &str,
    kind: DurationErrorKind,
) -> BuiltinResult<&'a str> {
    text.as_str()
        .ok_or_else(|| duration_error(kind, format!("duration: {context} must not be missing")))
}

pub(crate) async fn scale_duration(
    runtime: Option<&crate::context::RuntimeContext>,
    lhs: &Value,
    rhs: &Value,
    divide: bool,
) -> BuiltinResult<Value> {
    let left = is_duration_object(lhs);
    let right = is_duration_object(rhs);
    if (divide && !left) || (!divide && left && right) {
        return Err(duration_error(
            DurationErrorKind::InvalidArgument,
            "expected a duration scaled by a real number or a ratio of durations",
        ));
    }
    validate_duration_operand(lhs, true)?;
    validate_duration_operand(rhs, true)?;
    preflight_operand_shapes(lhs, rhs, if divide { "rdivide" } else { "times" })?;
    let a = duration_days_operand(lhs, true).await?;
    let b = duration_days_operand(rhs, true).await?;
    let (a, b, shape) = broadcast_duration_days(&a, &b)?;
    let data = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| if divide { x / y } else { x * y })
        .collect::<Vec<_>>();
    if left && right {
        return Tensor::new(data, shape)
            .map(Value::Tensor)
            .map_err(|err| duration_error(DurationErrorKind::Internal, err));
    }
    duration_object_from_days(
        runtime,
        data,
        shape,
        duration_format_from_value(if left { lhs } else { rhs })?,
    )
}
