use super::capabilities::{BUILTIN_NAME, FORMAT_FIELD};
use super::*;
use crate::execution::RootedValue;

#[runmat_macros::runtime_builtin(
    name = "datetick",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn datetick_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    remaining::tick(runtime.as_ref(), args).await
}

#[runmat_macros::runtime_builtin(
    name = "datetime.subsref",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn datetime_subsref(
    runtime: Option<crate::context::RuntimeContext>,
    obj: Value,
    subscript: Value,
) -> crate::BuiltinResult<RootedValue> {
    let path = crate::object::indexing::parse_standard_substruct(&subscript)?;
    crate::object::protocol::execute_owned_subsref_with_context(
        runtime.as_ref(),
        obj,
        path,
        |obj, step| datetime_read_step(runtime.as_ref(), obj, step),
        None,
    )
    .await
}

pub(super) async fn datetime_read_step(
    runtime: Option<&crate::context::RuntimeContext>,
    obj: Value,
    step: crate::object::indexing::ObjectSubscript,
) -> crate::BuiltinResult<RootedValue> {
    match step.kind() {
        crate::object::indexing::ObjectIndexKind::Paren => {
            datetime_indexing(runtime, obj, step).await
        }
        crate::object::indexing::ObjectIndexKind::Member => {
            let Value::Object(object) = obj else {
                return Err(datetime_error(
                    "datetime.subsref: receiver must be a datetime object",
                ));
            };
            let payload = step.selector_value()?;
            let field = scalar_text(&payload, "field selector")?;
            match field.as_str() {
                FORMAT_FIELD => RootedValue::new(Value::string(format_for_object(&object)?))
                    .map_err(|error| error.into_runtime_error()),
                runmat_types::standard::DATETIME_TIME_ZONE_PROPERTY => {
                    let zoned = runmat_value::zoned_datetime::ZonedArray::from_object(&object)
                        .map_err(datetime_error)?;
                    // The TimeZone property is a character vector; an
                    // unzoned value reads back as '' (0x0 char).
                    let value = match zoned {
                        Some(zoned) => {
                            Value::CharArray(runmat_value::CharArray::new_row(zoned.zone()))
                        }
                        None => Value::CharArray(
                            runmat_value::CharArray::from_unicode_scalars(Vec::new(), 0, 0)
                                .map_err(datetime_error)?,
                        ),
                    };
                    RootedValue::in_optional_context(value, runtime)
                }
                _ => Err(datetime_error(format!(
                    "datetime.subsref: unsupported datetime property '{field}'"
                ))),
            }
        }
        crate::object::indexing::ObjectIndexKind::Brace => Err(datetime_error(
            "datetime.subsref: brace indexing is not supported",
        )),
    }
}

#[runmat_macros::runtime_builtin(
    name = "datetime.subsasgn",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn datetime_subsasgn(
    runtime: Option<crate::context::RuntimeContext>,
    obj: Value,
    subscript: Value,
    rhs: Value,
) -> crate::BuiltinResult<RootedValue> {
    let path = crate::object::indexing::parse_standard_substruct(&subscript)?;
    let runtime_ref = runtime.as_ref();
    crate::object::protocol::execute_owned_subsasgn_with_context(
        runtime_ref,
        obj,
        path,
        vec![rhs],
        |obj, step| datetime_read_step(runtime_ref, obj, step),
        |obj, step, mut values| {
            let runtime = runtime_ref;
            async move {
                let rhs = values.pop().ok_or_else(|| {
                    datetime_error("datetime.subsasgn: assignment value is missing")
                })?;
                datetime_write_step(runtime, obj, step, rhs).await
            }
        },
        None,
    )
    .await
}

pub(super) async fn datetime_write_step(
    runtime: Option<&crate::context::RuntimeContext>,
    obj: Value,
    step: crate::object::indexing::ObjectSubscript,
    rhs: Value,
) -> crate::BuiltinResult<RootedValue> {
    if step.kind() == crate::object::indexing::ObjectIndexKind::Paren {
        return datetime_assign(runtime, obj, step, rhs).await;
    }
    let payload = step.selector_value()?;
    let Value::Object(mut object) = obj else {
        return Err(datetime_error(
            "datetime.subsasgn: receiver must be a datetime object",
        ));
    };
    let value = match step.kind() {
        crate::object::indexing::ObjectIndexKind::Member => {
            let field = scalar_text(&payload, "field selector")?;
            match field.as_str() {
                runmat_types::standard::DATETIME_TIME_ZONE_PROPERTY => {
                    // Apply the constructor's zone rules to the complete array. A
                    // new zone preserves instants, clearing it preserves clocks.
                    let inputs = [Value::Object(object), Value::from("TimeZone"), rhs];
                    let arguments = crate::call::BuiltinArguments::from_borrowed(&inputs, runtime)?;
                    super::constructor_builtin::datetime_builtin(runtime.cloned(), arguments).await
                }
                FORMAT_FIELD => {
                    let text = scalar_text(&rhs, "Format value")?;
                    let text = crate::call::argument_text::copy_str(&text, runtime)?;
                    crate::execution::object::replacement::replace_property(
                        runtime,
                        &mut object,
                        FORMAT_FIELD,
                        Value::String(text.into()),
                        |message, source| {
                            crate::context::host_allocation::host_allocation_runtime_error(
                                runtime,
                                "RunMat:datetime:PropertyAllocation",
                                message,
                                source,
                            )
                        },
                        datetime_error,
                    )?;
                    Ok(Value::Object(object))
                }
                _ => Err(datetime_error(format!(
                    "datetime.subsasgn: unsupported datetime property '{field}'"
                ))),
            }
        }
        _ => Err(datetime_error(
            "datetime.subsasgn: brace assignment is not supported",
        )),
    }?;
    RootedValue::in_optional_context(value, runtime)
}

#[path = "operators/binary.rs"]
mod binary;
#[path = "operators/zoned_arithmetic.rs"]
mod zoned_arithmetic;
pub(crate) use zoned_arithmetic::try_values as zoned_datetime_arithmetic;

// Shared stored-component comparison: exact infinities compare equal, NaN
// never does, and finite components retain the existing calendar tolerance.
fn calendar_component_equal(left: f64, right: f64) -> bool {
    left == right || (left - right).abs() <= 1e-12
}
#[runmat_macros::runtime_builtin(
    name = "datetime.eq",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn datetime_eq(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    binary::execute(
        runtime.as_ref(),
        args.view(),
        runmat_builtins::DatetimeBinaryOperation::Eq,
    )
}

#[runmat_macros::runtime_builtin(
    name = "datetime.ne",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn datetime_ne(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    binary::execute(
        runtime.as_ref(),
        args.view(),
        runmat_builtins::DatetimeBinaryOperation::Ne,
    )
}

#[runmat_macros::runtime_builtin(
    name = "datetime.lt",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn datetime_lt(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    binary::execute(
        runtime.as_ref(),
        args.view(),
        runmat_builtins::DatetimeBinaryOperation::Lt,
    )
}

#[runmat_macros::runtime_builtin(
    name = "datetime.le",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn datetime_le(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    binary::execute(
        runtime.as_ref(),
        args.view(),
        runmat_builtins::DatetimeBinaryOperation::Le,
    )
}

#[runmat_macros::runtime_builtin(
    name = "datetime.gt",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn datetime_gt(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    binary::execute(
        runtime.as_ref(),
        args.view(),
        runmat_builtins::DatetimeBinaryOperation::Gt,
    )
}

#[runmat_macros::runtime_builtin(
    name = "datetime.ge",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn datetime_ge(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    binary::execute(
        runtime.as_ref(),
        args.view(),
        runmat_builtins::DatetimeBinaryOperation::Ge,
    )
}

#[runmat_macros::runtime_builtin(
    name = "datetime.plus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn datetime_plus(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let operation = runmat_builtins::DatetimeBinaryOperation::Plus;
    if let Some(output) = zoned_arithmetic::try_execute(runtime.as_ref(), args.view(), operation)
        .await
        .map_err(|error| binary::terminal(error, operation))?
    {
        return Ok(output);
    }
    binary::execute(runtime.as_ref(), args.view(), operation)
}

#[runmat_macros::runtime_builtin(
    name = "datetime.minus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn datetime_minus(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let operation = runmat_builtins::DatetimeBinaryOperation::Minus;
    if let Some(output) = zoned_arithmetic::try_execute(runtime.as_ref(), args.view(), operation)
        .await
        .map_err(|error| binary::terminal(error, operation))?
    {
        return Ok(output);
    }
    binary::execute(runtime.as_ref(), args.view(), operation)
}

pub(super) fn combine_calendar_durations(
    runtime: Option<&crate::context::RuntimeContext>,
    lhs: &Value,
    rhs: &Value,
    sign: f64,
    context: &str,
) -> BuiltinResult<Value> {
    let a = Interval::read(lhs)?;
    let b = Interval::read(rhs)?;
    if a.method != b.method {
        return Err(datetime_error(
            "calendarDuration: arithmetic methods must agree",
        ));
    }
    let (lhs_months, lhs_days) = (a.months.clone(), a.days.clone());
    let (rhs_months, rhs_days) = (b.months.clone(), b.days.clone());
    let (left_months, right_months, shape) =
        tensor::binary_numeric_tensors(&lhs_months, &rhs_months, context, BUILTIN_NAME)?;
    let lhs_days_shape =
        tensor::default_shape_for(lhs_days.shape(), tensor::tensor_element_len(&lhs_days));
    let rhs_days_shape =
        tensor::default_shape_for(rhs_days.shape(), tensor::tensor_element_len(&rhs_days));
    let lhs_day_tensor = Tensor::new(tensor::tensor_into_values_f64(lhs_days), lhs_days_shape)
        .map_err(|err| datetime_error(format!("{context}: {err}")))?;
    let rhs_day_tensor = Tensor::new(tensor::tensor_into_values_f64(rhs_days), rhs_days_shape)
        .map_err(|err| datetime_error(format!("{context}: {err}")))?;
    let (left_days, right_days, day_shape) =
        tensor::binary_numeric_tensors(&lhs_day_tensor, &rhs_day_tensor, context, BUILTIN_NAME)?;
    if day_shape != shape {
        return Err(datetime_error(format!(
            "{context}: calendarDuration operands must have matching component sizes"
        )));
    }
    let months = left_months
        .iter()
        .zip(right_months.iter())
        .map(|(left, right)| left + sign * right)
        .collect::<Vec<_>>();
    let days = left_days
        .iter()
        .zip(right_days.iter())
        .map(|(left, right)| left + sign * right)
        .collect::<Vec<_>>();
    let seconds = (0..left_months.len())
        .map(|i| {
            a.elapsed(if a.months.len() == 1 { 0 } else { i })
                + sign * b.elapsed(if b.months.len() == 1 { 0 } else { i })
        })
        .collect();
    Interval::from_parts(months, days, seconds, shape, a.method)?.publish(runtime)
}

#[path = "operators/remaining.rs"]
pub(super) mod remaining;

#[runmat_macros::runtime_builtin(
    name = "calendarDuration.plus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn calendar_duration_plus(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    // calendarDuration + zoned datetime moves the clock in the datetime's zone.
    let view = args.view();
    if view.len() == 2 {
        if let Some(output) = zoned_arithmetic::try_values(
            runtime.as_ref(),
            &view[0],
            &view[1],
            runmat_builtins::DatetimeBinaryOperation::Plus,
        )
        .await?
        {
            return crate::execution::RootedValue::in_optional_context(output, runtime.as_ref());
        }
    }
    remaining::calendar(
        runtime.as_ref(),
        args.view(),
        runmat_builtins::CalendarResidualOperation::Plus,
    )
}

#[runmat_macros::runtime_builtin(
    name = "calendarDuration.minus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn calendar_duration_minus(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    remaining::calendar(
        runtime.as_ref(),
        args.view(),
        runmat_builtins::CalendarResidualOperation::Minus,
    )
}

#[runmat_macros::runtime_builtin(
    name = "calendarDuration.eq",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn calendar_duration_eq(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    remaining::calendar(
        runtime.as_ref(),
        args.view(),
        runmat_builtins::CalendarResidualOperation::Eq,
    )
}

#[runmat_macros::runtime_builtin(
    name = "calendarDuration.ne",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn calendar_duration_ne(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    remaining::calendar(
        runtime.as_ref(),
        args.view(),
        runmat_builtins::CalendarResidualOperation::Ne,
    )
}

#[runmat_macros::runtime_builtin(
    name = "calendarDuration.subsref",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn calendar_duration_subsref(
    runtime: Option<crate::context::RuntimeContext>,
    obj: Value,
    subscript: Value,
) -> crate::BuiltinResult<RootedValue> {
    let path = crate::object::indexing::parse_standard_substruct(&subscript)?;
    crate::object::protocol::execute_owned_subsref_with_context(
        runtime.as_ref(),
        obj,
        path,
        |obj, step| calendar_duration_read_step(runtime.as_ref(), obj, step),
        None,
    )
    .await
}

async fn calendar_duration_read_step(
    runtime: Option<&crate::context::RuntimeContext>,
    obj: Value,
    step: crate::object::indexing::ObjectSubscript,
) -> crate::BuiltinResult<RootedValue> {
    match step.kind() {
        crate::object::indexing::ObjectIndexKind::Paren => {
            calendar_duration_indexing(runtime, obj, step).await
        }
        crate::object::indexing::ObjectIndexKind::Member => {
            let field = scalar_text(&step.selector_value()?, "field selector")?;
            if field != runmat_builtins::CALENDAR_METHOD_PROPERTY {
                return Err(datetime_error("calendarDuration: unknown property"));
            }
            RootedValue::new(Value::string(Interval::read(&obj)?.method.name()))
                .map_err(|e| e.into_runtime_error())
        }
        crate::object::indexing::ObjectIndexKind::Brace => Err(datetime_error(
            "calendarDuration.subsref: brace indexing is not supported",
        )),
    }
}
