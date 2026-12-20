use super::capabilities::{
    BUILTIN_NAME, DATETIME_CLASS, DATETIME_GPU_INPUT_EXTENSION,
    DATETIME_LEGACY_COMPONENT_ARITY_EXTENSION, DATETIME_LOGICAL_INPUT_EXTENSION,
    DATETIME_RAW_DATENUM_EXTENSION, DEFAULT_DATETIME_FORMAT, FORMAT_FIELD,
};
use super::*;
use runmat_builtins::DatetimeEncoding;

#[path = "constructor_builtin/not_a_time.rs"]
mod not_a_time;
#[cfg(target_arch = "wasm32")]
pub(crate) use not_a_time::__runmat_wasm_register_builtin_nat_builtin;
#[path = "constructor_builtin/zoned.rs"]
pub(super) mod zoned;
pub(crate) use zoned::{
    datetime_clock_in_zone, datetime_object_from_zoned_instants,
    datetime_object_from_zoned_instants_shaped,
};

#[derive(Default)]
struct DatetimeOptions<'a> {
    format: Option<zoned::OptionText<'a>>,
    convert_from: Option<zoned::OptionText<'a>>,
    input_format: Option<zoned::OptionText<'a>>,
    epoch: Option<&'a Value>,
    ticks: Option<f64>,
    time_zone: Option<zoned::OptionText<'a>>,
}

fn option_preview(text: &str) -> &str {
    let mut end = text.len().min(64);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

fn parse_trailing_options<'a>(
    args: crate::call::FunctionArgumentView<'a>,
    work: &zoned::ZonedWork<'_>,
) -> BuiltinResult<(usize, DatetimeOptions<'a>)> {
    let mut positional_end = args.len();
    let mut options = DatetimeOptions::default();
    while positional_end >= 2 {
        let Some(name) = work.option_text(args.get(positional_end - 2).expect("option name"))?
        else {
            break;
        };
        let name = name.trim();
        let value = args.get(positional_end - 1).expect("option value");
        if name.eq_ignore_ascii_case("epoch") {
            if options.epoch.replace(value).is_some() {
                return Err(datetime_argument_error("datetime: duplicate Epoch"));
            }
            positional_end -= 2;
            continue;
        }
        if name.eq_ignore_ascii_case("tickspersecond") {
            if options.ticks.is_some() {
                return Err(datetime_argument_error(
                    "datetime: duplicate TicksPerSecond",
                ));
            }
            let ticks = serial_tensor_from_value(value.clone(), "datetime")?;
            if ticks.len() != 1
                || !matches!(value, Value::Num(_) | Value::Int(_) | Value::Tensor(_))
            {
                return Err(datetime_argument_error(
                    "datetime: TicksPerSecond requires a numeric scalar",
                ));
            }
            let rate = ticks.materialize_f64()[0];
            if !rate.is_finite() || rate <= 0.0 || rate >= i64::MAX as f64 || rate.fract() != 0.0 {
                return Err(datetime_argument_error(
                    "datetime: TicksPerSecond must be a positive integer",
                ));
            }
            options.ticks = Some(rate);
            positional_end -= 2;
            continue;
        }
        let slot = if name.eq_ignore_ascii_case("format") {
            &mut options.format
        } else if name.eq_ignore_ascii_case("convertfrom") {
            &mut options.convert_from
        } else if name.eq_ignore_ascii_case("inputformat") {
            &mut options.input_format
        } else if name.eq_ignore_ascii_case("timezone") {
            &mut options.time_zone
        } else {
            let name = option_preview(name);
            return Err(datetime_argument_error(format!(
                "datetime: unsupported option '{name}'"
            )));
        };
        if slot.is_some() {
            return Err(datetime_argument_error(format!(
                "datetime: option '{name}' cannot be specified more than once"
            )));
        }
        *slot = Some(
            work.option_text(args.get(positional_end - 1).expect("option value"))?
                .ok_or_else(|| {
                    datetime_argument_error(format!(
                        "datetime: {name} option must be a string scalar or character vector"
                    ))
                })?,
        );
        positional_end -= 2;
    }
    if (options.epoch.is_some() || options.ticks.is_some())
        && !options
            .convert_from
            .as_deref()
            .is_some_and(|kind| kind.eq_ignore_ascii_case("epochtime"))
    {
        return Err(datetime_argument_error(
            "datetime: Epoch and TicksPerSecond require ConvertFrom='epochtime'",
        ));
    }
    Ok((positional_end, options))
}

#[runmat_macros::runtime_builtin(
    name = "datetime",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn datetime_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    ensure_datetime_class_registered();
    let mut work = zoned::ZonedWork::capture(runtime.as_ref())?;
    let view = args.view();
    let (positional_end, mut options) = parse_trailing_options(view, &work)?;
    if options
        .time_zone
        .as_deref()
        .is_some_and(|label| label.eq_ignore_ascii_case("local"))
    {
        let runtime = runtime
            .as_ref()
            .ok_or_else(|| datetime_error("datetime: local time requires a runtime context"))?;
        let label = runtime
            .service_ports()
            .timing()?
            .local_zone_label()
            .ok_or_else(|| {
                datetime_argument_error("datetime: local time-zone rules are unavailable")
            })?;
        options.time_zone = Some(zoned::OptionText::Decoded(label.into()));
    }
    let positional_inputs = view.range(..positional_end)?;
    // A zoned input keeps its instants: datetime(t) copies it, a TimeZone
    // displays the same instants in another zone, and an empty TimeZone keeps
    // the clock times without a zone.
    if let (1, Some(Value::Object(object))) = (positional_inputs.len(), positional_inputs.get(0)) {
        if options.convert_from.is_none()
            && options.input_format.is_none()
            && runmat_value::zoned_datetime::ZonedArray::from_object(object)
                .map_err(datetime_error)?
                .is_some()
        {
            if options.time_zone.as_deref().is_some_and(str::is_empty) {
                let serials = local_serial_tensor_for_object(object)?;
                let format = match options.format.as_deref() {
                    Some(format) => format.to_string(),
                    None => datetime_format_from_value(&positional_inputs[0])?,
                };
                return datetime_object_from_serial_tensor(runtime.as_ref(), serials, format);
            }
            return zoned::rezone(&mut work, &positional_inputs[0], &options).await;
        }
    }
    let encoding = options
        .convert_from
        .as_deref()
        .map(|name| {
            DatetimeEncoding::parse(name).ok_or_else(|| {
                datetime_argument_error(format!(
                    "datetime: unsupported ConvertFrom value '{}'",
                    option_preview(name)
                ))
            })
        })
        .transpose()?;
    let scale = encoding
        .filter(|kind| kind.uses_instant())
        .map(|kind| zoned::Epoch::resolve(kind, &options, &work))
        .transpose()?;
    if let Some(epoch) = scale.filter(|_| {
        options
            .time_zone
            .as_deref()
            .is_some_and(|zone| !zone.is_empty())
    }) {
        if options.input_format.is_some() || positional_inputs.len() != 1 {
            return Err(datetime_argument_error(
                "datetime: zoned instant conversion expects one numeric input and no InputFormat",
            ));
        }
        return zoned::from_epoch(epoch, &mut work, &positional_inputs[0], &options)
            .await
            .map_err(|mut error| {
                error.gpu_gather_retry = crate::GpuGatherRetry::Never;
                error
            });
    }
    if options
        .time_zone
        .as_deref()
        .is_some_and(|zone| !zone.is_empty())
    {
        let fixed_zone = options
            .time_zone
            .as_deref()
            .and_then(runmat_value::zoned_datetime::DatetimeZone::parse)
            .is_some_and(|zone| zone.fixed_offset().is_some());
        let scalar_components = positional_inputs.iter().all(|value| match value {
            Value::Num(_) | Value::Int(_) => true,
            Value::Tensor(tensor) => tensor.len() == 1,
            _ => false,
        });
        if options.convert_from.is_none()
            && matches!(positional_inputs.len(), 3 | 6 | 7)
            && fixed_zone
            && scalar_components
        {
            if options.input_format.is_some() {
                return Err(datetime_argument_error(
                    "datetime: InputFormat requires text input, not civil components",
                ));
            }
            return zoned::from_fixed_civil_scalar(&mut work, positional_inputs, &options)
                .await
                .map_err(|mut error| {
                    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
                    error
                });
        }
        if options.convert_from.is_none()
            && positional_inputs.len() == 1
            && zoned::is_now(&positional_inputs[0])
        {
            if options.input_format.is_some() {
                return Err(datetime_argument_error(
                    "datetime: zoned 'now' accepts TimeZone and optional Format, without InputFormat",
                ));
            }
            return zoned::from_now(&mut work, &options)
                .await
                .map_err(|mut error| {
                    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
                    error
                });
        }
        // Every other form: construct the clock times as for an unzoned
        // datetime, then read them in the zone. Resident operands are refused
        // here, before any provider access.
        if positional_inputs
            .iter()
            .any(|value| matches!(value, Value::GpuTensor(_)))
        {
            return Err(datetime_argument_error(
                "datetime: TimeZone construction does not accept gpuArray inputs; gather them first",
            ));
        }
        let mut civil_args: Vec<Value> = positional_inputs.iter().cloned().collect();
        let mut index = positional_end;
        while index + 1 < view.len() {
            let name = work
                .option_text(view.get(index).expect("option name"))?
                .is_some_and(|name| name.trim().eq_ignore_ascii_case("timezone"));
            if !name {
                civil_args.push(view.get(index).expect("option name").clone());
                civil_args.push(view.get(index + 1).expect("option value").clone());
            }
            index += 2;
        }
        let civil_arguments =
            crate::call::BuiltinArguments::from_borrowed(&civil_args, runtime.as_ref())?;
        let civil = Box::pin(datetime_builtin(runtime.clone(), civil_arguments)).await?;
        return zoned::from_civil_datetime(&mut work, &civil, &options).await;
    }
    let mut budget = runtime
        .as_ref()
        .map(crate::context::RuntimeContext::cpu_cooperation);

    if let Some(input) = positional_inputs
        .first()
        .filter(|_| positional_inputs.len() == 1)
    {
        validate_cell_text_input(input, budget.as_mut(), runtime.as_ref()).await?;
    }

    // Reject malformed call structure and host-only options before a resident
    // operand can trigger provider lookup or an upload/gather failure.
    if encoding.is_some() {
        if positional_inputs.len() != 1 {
            return Err(datetime_argument_error(
                "datetime: ConvertFrom expects exactly one numeric input",
            ));
        }
    } else if !matches!(positional_inputs.len(), 0 | 1 | 3..=7) {
        return Err(datetime_argument_error(
            "datetime: unsupported argument pattern; use text, serial dates, or Y/M/D component inputs",
        ));
    }
    if options.input_format.is_some()
        && (options.convert_from.is_some()
            || !(positional_inputs.len() == 1
                && matches!(
                    positional_inputs.first(),
                    Some(
                        Value::String(_)
                            | Value::StringArray(_)
                            | Value::CharArray(_)
                            | Value::Cell(_)
                    )
                )))
    {
        return Err(datetime_argument_error(
            "datetime: InputFormat requires exactly one text input",
        ));
    }
    if options.convert_from.is_none() && matches!(positional_inputs.len(), 4 | 5) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &DATETIME_LEGACY_COMPONENT_ARITY_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if positional_inputs
        .iter()
        .any(|value| matches!(value, Value::GpuTensor(_)))
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &DATETIME_GPU_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if positional_inputs
        .iter()
        .any(|value| matches!(value, Value::Bool(_) | Value::LogicalArray(_)))
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &DATETIME_LOGICAL_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if let Some(budget) = budget.as_mut() {
        budget
            .checkpoint(0)
            .await
            .map_err(|source| datetime_execution_error(runtime.as_ref(), source))?;
    }
    let has_convert_from = options.convert_from.is_some();
    let format = options
        .format
        .as_ref()
        .map(|text| {
            work.retain_option(text)
                .map(|text| Value::String(text.into()))
        })
        .transpose()?;
    let input_format = options
        .input_format
        .as_ref()
        .map(|text| work.retain_option(text))
        .transpose()?;
    drop(options);
    let positional_inputs = args.into_range(..positional_end)?;
    let positional = positional_inputs
        .try_map_preserving_roots_async(positional_inputs.len(), runtime.as_ref(), async |index| {
            crate::dispatcher::gather_if_needed_owned_async(
                positional_inputs[index].clone(),
                budget.as_mut(),
            )
            .await
            .map_err(|err| datetime_gather_error(runtime.as_ref(), err))
        })
        .await?;

    if let Some(kind) = encoding.filter(|kind| *kind != DatetimeEncoding::Datenum) {
        let input = &positional[0];
        let (shape, count) = match input {
            Value::Tensor(t) => (
                if t.shape().is_empty() {
                    vec![1, 1]
                } else {
                    t.shape().to_vec()
                },
                t.len(),
            ),
            Value::Num(_) | Value::Int(_) => (vec![1, 1], 1),
            _ => {
                return Err(datetime_argument_error(
                    "datetime: conversion requires real numeric input",
                ))
            }
        };
        if shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d)) != Some(count) {
            return Err(datetime_argument_error(
                "datetime: input shape and payload disagree",
            ));
        }
        let mut dates = Vec::new();
        dates
            .try_reserve_exact(count)
            .map_err(|_| datetime_error("datetime: cannot allocate date array"))?;
        for index in 0..count {
            let number = match input {
                Value::Tensor(t) => t
                    .numeric_value_at(index)
                    .ok_or_else(|| datetime_error("datetime: invalid numeric backing"))?,
                Value::Num(n) => runmat_value::NumericScalar::F64(*n),
                Value::Int(n) => n.clone().into(),
                _ => unreachable!(),
            };
            let date = if let Some(epoch) = scale {
                epoch.instant(number)?.map_or(f64::NAN, |instant| {
                    let (sec, ns) = instant.parts();
                    capabilities::UNIX_DATENUM
                        + (sec as f64 + f64::from(ns) / 1e9) / capabilities::SECONDS_PER_DAY
                })
            } else {
                civil_serial(kind, number.materialize_f64())?
            };
            dates.push(date);
            if (index + 1) % 256 == 0 || index + 1 == count {
                work.cooperate((index % 256 + 1) as u64).await?;
            }
        }
        return datetime_object_from_serials_with_format_value(
            runtime.as_ref(),
            dates,
            shape,
            format.unwrap_or_else(|| Value::from(DEFAULT_DATETIME_FORMAT)),
        );
    }
    if has_convert_from {
        return numeric_value_to_datetime(runtime.as_ref(), positional[0].clone(), format);
    }

    match positional.len() {
        0 => {
            let now = current_naive_local(runtime.as_ref())?;
            datetime_object_from_serials_with_format_value(
                runtime.as_ref(),
                vec![datenum_from_naive(now)],
                vec![1, 1],
                format.unwrap_or_else(|| Value::from(DEFAULT_DATETIME_FORMAT)),
            )
        }
        1 => match &positional[0] {
            Value::Object(obj) if obj.is_class(DATETIME_CLASS) => {
                let serials = serials_from_datetime_value(&positional[0])?;
                let format = match format {
                    Some(format) => format,
                    None => match obj.property(FORMAT_FIELD) {
                        Some(value) => match work.option_text(value)? {
                            Some(text) => Value::String(work.retain_option(&text)?.into()),
                            None if matches!(value, Value::String(_)) => {
                                return Err(datetime_error("datetime: Format must not be missing"));
                            }
                            None => Value::from(DEFAULT_DATETIME_FORMAT),
                        },
                        None => Value::from(DEFAULT_DATETIME_FORMAT),
                    },
                };
                datetime_object_from_owned_parts(runtime.as_ref(), serials, format)
            }
            Value::Cell(_) => {
                let (serials, shape, inferred_format) = parse_cell_text_input(
                    &positional[0],
                    input_format.as_deref(),
                    budget.as_mut(),
                    runtime.as_ref(),
                )
                .await?;
                if let Some(budget) = budget.as_mut() {
                    budget
                        .checkpoint(0)
                        .await
                        .map_err(|source| datetime_execution_error(runtime.as_ref(), source))?;
                }
                datetime_object_from_serials_with_format_value(
                    runtime.as_ref(),
                    serials,
                    shape,
                    format.unwrap_or_else(|| Value::string(inferred_format)),
                )
            }
            Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
                let (serials, shape, inferred_format) = parse_text_input_with_runtime(
                    &positional[0],
                    input_format.as_deref(),
                    runtime.as_ref(),
                )?;
                datetime_object_from_serials_with_format_value(
                    runtime.as_ref(),
                    serials,
                    shape,
                    format.unwrap_or_else(|| Value::string(inferred_format)),
                )
            }
            _ => {
                let numeric = tensor_from_numeric(positional[0].clone(), "date vector")?;
                if numeric.shape().len() == 2 && matches!(numeric.shape()[1], 3 | 6) {
                    build_from_date_vectors(runtime.as_ref(), positional[0].clone(), format)
                } else {
                    crate::compatibility::ensure_builtin_extension_enabled(
                        &DATETIME_RAW_DATENUM_EXTENSION,
                        BUILTIN_NAME,
                    )?;
                    numeric_value_to_datetime(runtime.as_ref(), positional[0].clone(), format)
                }
            }
        },
        3 | 6 | 7 => build_from_components(runtime.as_ref(), positional, format),
        4 | 5 => build_from_components(runtime.as_ref(), positional, format),
        _ => unreachable!("constructor arity validated before resident access"),
    }
}
#[cfg(test)]
pub(crate) async fn datetime_builtin_source(
    runtime: Option<crate::context::RuntimeContext>,
    args: Vec<Value>,
) -> crate::BuiltinResult<Value> {
    let retained = crate::call::BuiltinArguments::from_borrowed(&args, runtime.as_ref())?;
    datetime_builtin(runtime, retained).await
}

fn civil_serial(kind: DatetimeEncoding, value: f64) -> BuiltinResult<f64> {
    if value.is_nan() {
        return Ok(f64::NAN);
    }
    if !value.is_finite() {
        return Err(datetime_argument_error("datetime: expected a finite date"));
    }
    match kind {
        DatetimeEncoding::Excel | DatetimeEncoding::Excel1904 => {
            // The 1900 system counts a fictitious leap day before March 1.
            let unix_day = if kind == DatetimeEncoding::Excel1904 {
                24107.0
            } else if value < 60.0 {
                25568.0
            } else {
                25569.0
            };
            let micros = capabilities::SECONDS_PER_DAY * 1e6;
            Ok(capabilities::UNIX_DATENUM
                + (value.trunc() - unix_day)
                + (value.fract() * micros).round() / micros)
        }
        DatetimeEncoding::Ymd => {
            let invalid = || datetime_argument_error("datetime: invalid yyyymmdd date");
            if value.fract() != 0.0 || !(0.0..=99991231.0).contains(&value) {
                return Err(invalid());
            }
            let packed = value as u32;
            let date = NaiveDate::from_ymd_opt(
                (packed / 10000) as i32,
                (packed / 100) % 100,
                packed % 100,
            )
            .ok_or_else(invalid)?;
            Ok(datenum_from_naive(
                date.and_hms_opt(0, 0, 0).ok_or_else(invalid)?,
            ))
        }
        _ => Err(datetime_argument_error(
            "datetime: expected a civil date encoding",
        )),
    }
}
