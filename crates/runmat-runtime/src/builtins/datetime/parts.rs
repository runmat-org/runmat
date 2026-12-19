use super::*;
use crate::builtins::duration::{duration_host_component, duration_object_from_days_tensor};
use crate::context::{RuntimeContext, ZonedCivilCalendar};
use runmat_builtins::CalendarWeek;
use runmat_value::zoned_datetime::{PosixInstant, ZonedArray};

type Context<'a> = Option<&'a RuntimeContext>;

fn preflight(ctx: Context<'_>, name: &'static str, max: usize) -> BuiltinResult<usize> {
    let count = crate::output_count::current_output_count().unwrap_or(1);
    if count > max {
        return Err(datetime_argument_error(format!(
            "{name}: expected at most {max} outputs"
        )));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        ctx,
        name,
        "calendar extraction requires host workspace",
    )?;
    Ok(count.max(1))
}

struct Dates<'a> {
    clocks: Vec<Option<NaiveDateTime>>,
    shape: Vec<usize>,
    zoned: Option<ZonedArray<'a>>,
}
impl<'a> Dates<'a> {
    fn read(v: &'a Value) -> BuiltinResult<Self> {
        let Value::Object(o) = v else {
            return Err(datetime_argument_error("expected a datetime array"));
        };
        if !is_datetime_object(v) {
            return Err(datetime_argument_error("expected a datetime array"));
        }
        if let Some((clocks, shape)) = local_clocks_for_zoned_object(o)? {
            return Ok(Self {
                clocks,
                shape,
                zoned: ZonedArray::from_object(o).map_err(datetime_error)?,
            });
        }
        let t = serial_tensor_for_object(o)?;
        let clocks = t
            .as_f64_slice()
            .ok_or_else(|| datetime_error("expected double serial dates"))?
            .iter()
            .map(|&s| {
                if s.is_nan() {
                    Ok(None)
                } else {
                    clock_from_serial(s).map(Some)
                }
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        Ok(Self {
            clocks,
            shape: t.shape().to_vec(),
            zoned: None,
        })
    }
    fn numbers(&self, count: usize, f: impl Fn(NaiveDateTime) -> [f64; 3]) -> BuiltinResult<Value> {
        columns(
            &self.shape,
            count,
            self.clocks.iter().map(|c| c.map_or([f64::NAN; 3], &f)),
        )
    }
}
fn columns(
    shape: &[usize],
    count: usize,
    rows: impl Iterator<Item = [f64; 3]>,
) -> BuiltinResult<Value> {
    let mut data = vec![Vec::new(); count];
    for row in rows {
        for (dst, val) in data.iter_mut().zip(row) {
            dst.push(val)
        }
    }
    let mut outputs = data
        .into_iter()
        .map(|v| {
            Tensor::new(v, shape.to_vec())
                .map(tensor::tensor_into_value)
                .map_err(datetime_error)
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    Ok(if count == 1 {
        outputs.remove(0)
    } else {
        Value::output_list(outputs)
    })
}

fn week_number(d: NaiveDateTime, kind: CalendarWeek) -> BuiltinResult<f64> {
    let number = match kind {
        CalendarWeek::IsoYear => d.iso_week().week(),
        CalendarWeek::IsoMonth => {
            // Thursday determines which month owns a Monday-to-Sunday week.
            let thursday = d
                .checked_add_signed(Duration::days(
                    3 - i64::from(d.weekday().num_days_from_monday()),
                ))
                .ok_or_else(|| datetime_error("week: calendar overflow"))?;
            1 + thursday.day0() / 7
        }
        CalendarWeek::Year | CalendarWeek::Month => {
            let index = if matches!(kind, CalendarWeek::Year) {
                d.ordinal0()
            } else {
                d.day0()
            };
            1 + (index + 6 - d.weekday().num_days_from_sunday()) / 7
        }
    };
    Ok(f64::from(number))
}
fn logical(values: Vec<u8>, shape: Vec<usize>) -> BuiltinResult<Value> {
    if values.len() == 1 {
        return Ok(Value::Bool(values[0] != 0));
    }
    runmat_value::LogicalArray::new(values, shape)
        .map(Value::LogicalArray)
        .map_err(datetime_error)
}
fn elapsed(a: PosixInstant, b: PosixInstant) -> f64 {
    let (s, n) = a.parts();
    let (t, m) = b.parts();
    (s - t) as f64 + (n as f64 - m as f64) * 1e-9
}

#[runmat_macros::runtime_builtin(
    name = "ymd",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn ymd_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
) -> BuiltinResult<Value> {
    let ctx = runtime.as_ref();
    let count = preflight(ctx, "ymd", 3)?;
    Dates::read(&value)?.numbers(count, |c| {
        [c.year() as f64, c.month() as f64, c.day() as f64]
    })
}

#[runmat_macros::runtime_builtin(
    name = "hms",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn hms_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
) -> BuiltinResult<Value> {
    let ctx = runtime.as_ref();
    let count = preflight(ctx, "hms", 3)?;
    if is_datetime_object(&value) {
        return Dates::read(&value)?.numbers(count, |c| {
            [
                c.hour() as f64,
                c.minute() as f64,
                c.second() as f64 + c.nanosecond() as f64 * 1e-9,
            ]
        });
    }
    let component = duration_host_component(&value)?;
    let (data, shape): (&[f64], &[usize]) = match component {
        Value::Num(n) => (std::slice::from_ref(n), &[1, 1]),
        Value::Tensor(t) => (
            t.as_f64_slice()
                .ok_or_else(|| datetime_error("expected double durations"))?,
            t.shape(),
        ),
        _ => return Err(datetime_argument_error("hms: expected host duration data")),
    };
    columns(
        shape,
        count,
        data.iter().map(|days| {
            let seconds = days * 86400.;
            let whole = seconds.round();
            let s = if (seconds - whole).abs() <= seconds.abs() * f64::EPSILON {
                whole
            } else {
                seconds
            };
            [(s / 3600.).trunc(), ((s % 3600.) / 60.).trunc(), s % 60.]
        }),
    )
}

#[runmat_macros::runtime_builtin(
    name = "quarter",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn quarter_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
) -> BuiltinResult<Value> {
    let ctx = runtime.as_ref();
    preflight(ctx, "quarter", 1)?;
    Dates::read(&value)?.numbers(1, |c| [(1 + c.month0() / 3) as f64, 0., 0.])
}

#[runmat_macros::runtime_builtin(
    name = "week",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn week_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let ctx = runtime.as_ref();
    preflight(ctx, "week", 1)?;
    let kind = match rest.len() {
        0 => CalendarWeek::Year,
        1 => CalendarWeek::parse(&scalar_text(&rest[0], "week")?)
            .ok_or_else(|| datetime_argument_error("week: unknown week type"))?,
        _ => return Err(datetime_argument_error("week: expected one or two inputs")),
    };
    let dates = Dates::read(&value)?;
    let weeks = dates
        .clocks
        .into_iter()
        .map(|c| c.map_or(Ok(f64::NAN), |d| week_number(d, kind)))
        .collect::<BuiltinResult<Vec<_>>>()?;
    Tensor::new(weeks, dates.shape)
        .map(tensor::tensor_into_value)
        .map_err(datetime_error)
}

#[runmat_macros::runtime_builtin(
    name = "isweekend",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn isweekend_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
) -> BuiltinResult<Value> {
    let ctx = runtime.as_ref();
    let count = preflight(ctx, "isweekend", 1)?;
    let dates = Dates::read(&value)?;
    logical(
        dates
            .clocks
            .iter()
            .map(|c| c.is_some_and(|c| matches!(c.weekday(), Weekday::Sat | Weekday::Sun)) as u8)
            .collect(),
        dates.shape,
    )
}

#[runmat_macros::runtime_builtin(
    name = "posixtime",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn posixtime_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
) -> BuiltinResult<Value> {
    let ctx = runtime.as_ref();
    preflight(ctx, "posixtime", 1)?;
    let dates = Dates::read(&value)?;
    if let Some(z) = dates.zoned {
        let mut times = Vec::with_capacity(z.len());
        for i in 0..z.len() {
            times.push(
                z.at(i)
                    .map_err(datetime_error)?
                    .map_or(f64::NAN, |instant| {
                        let (s, n) = instant.parts();
                        s as f64 + n as f64 * 1e-9
                    }),
            )
        }
        return Tensor::new(times, dates.shape)
            .map(tensor::tensor_into_value)
            .map_err(datetime_error);
    }
    dates.numbers(1, |d| {
        [
            d.and_utc().timestamp() as f64 + d.nanosecond() as f64 * 1e-9,
            0.,
            0.,
        ]
    })
}

#[runmat_macros::runtime_builtin(
    name = "timeofday",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn timeofday_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
) -> BuiltinResult<Value> {
    let ctx = runtime.as_ref();
    let count = preflight(ctx, "timeofday", 2)?;
    let dates = Dates::read(&value)?;
    let mut days = Vec::with_capacity(dates.clocks.len());
    let mut results = Vec::new();
    if let Some(z) = dates.zoned {
        let calendar = ZonedCivilCalendar::capture(z.time_zone(), ctx)?;
        let mut starts = Vec::new();
        for (i, d) in dates.clocks.iter().enumerate() {
            let start = d
                .map(|c| {
                    calendar
                        .date_boundary(c.date())
                        .ok_or_else(|| datetime_error("timeofday: missing local day boundary"))
                })
                .transpose()?;
            days.push(match (z.at(i).map_err(datetime_error)?, start) {
                (Some(a), Some(b)) => elapsed(a, b) / 86400.,
                _ => f64::NAN,
            });
            if count == 2 {
                starts.push(start)
            }
        }
        if count == 2 {
            results.push(
                datetime_object_from_zoned_instants_shaped(
                    ctx,
                    z.zone(),
                    &dates.shape,
                    &datetime_format_from_value(&value)?,
                    &starts,
                )
                .await?,
            )
        }
    } else {
        let mut starts = Vec::new();
        for d in dates.clocks {
            days.push(d.map_or(f64::NAN, |c| {
                (c.num_seconds_from_midnight() as f64 + c.nanosecond() as f64 * 1e-9) / 86400.
            }));
            if count == 2 {
                starts.push(d.map_or(f64::NAN, |c| {
                    datenum_from_naive(c.date().and_time(chrono::NaiveTime::MIN))
                }))
            }
        }
        if count == 2 {
            results.push(datetime_object_from_serial_tensor(
                ctx,
                Tensor::new(starts, dates.shape.clone()).map_err(datetime_error)?,
                datetime_format_from_value(&value)?,
            )?)
        }
    }
    let duration = duration_object_from_days_tensor(
        ctx,
        Tensor::new(days, dates.shape).map_err(datetime_error)?,
        "hh:mm:ss",
    )?;
    if count == 1 {
        return Ok(duration);
    }
    results.insert(0, duration);
    Ok(Value::output_list(results))
}

// Read the offset at the stored instant. A local clock alone cannot
// distinguish the two occurrences of a repeated hour in autumn.
fn zone_info(
    zone: runmat_value::zoned_datetime::DatetimeZone<'_>,
    instant: PosixInstant,
    need_shift: bool,
) -> BuiltinResult<(i32, bool, i32)> {
    if let Some(offset) = zone.fixed_offset() {
        return Ok((offset, false, 0));
    }
    let rules = zone
        .iana()
        .ok_or_else(|| datetime_error("unknown time zone"))?
        .rules();
    let (s, n) = instant.parts();
    let ts = jiff::Timestamp::new(s, n as i32).map_err(|e| datetime_error(e.to_string()))?;
    let info = rules.to_offset_info(ts);
    let offset = info.offset().seconds();
    let active = info.dst().is_dst();
    if !need_shift || !active {
        return Ok((offset, active, 0));
    }
    // TZif identifies daylight time but omits the base offset. Consult the
    // adjacent standard period, including half-hour and negative changes.
    let previous = rules.preceding(ts).find_map(|t| {
        let before = jiff::Timestamp::new(t.timestamp().as_second().checked_sub(1)?, 0).ok()?;
        let prior = rules.to_offset_info(before);
        (!prior.dst().is_dst()).then(|| prior.offset().seconds())
    });
    let base = previous
        .or_else(|| {
            rules
                .following(ts)
                .find(|t| !t.dst().is_dst())
                .map(|t| t.offset().seconds())
        })
        .ok_or_else(|| datetime_error("tzoffset: no standard time period available"))?;
    Ok((offset, true, offset - base))
}

fn zoned_input(value: &Value) -> BuiltinResult<(Option<ZonedArray<'_>>, Vec<usize>, usize)> {
    if let Value::Object(o) = value {
        if is_datetime_object(value) {
            if let Some(z) = ZonedArray::from_object(o).map_err(datetime_error)? {
                return Ok((Some(z), z.shape().to_vec(), z.len()));
            }
            let t = serial_tensor_for_object(o)?;
            return Ok((None, t.shape().to_vec(), t.shape().iter().product()));
        }
    }
    Err(datetime_argument_error("expected a datetime array"))
}

#[runmat_macros::runtime_builtin(
    name = "isdst",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn isdst_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
) -> BuiltinResult<Value> {
    preflight(runtime.as_ref(), "isdst", 1)?;
    let (zone, shape, len) = zoned_input(&value)?;
    let mut flags = vec![0; len];
    if let Some(z) = zone {
        for (i, flag) in flags.iter_mut().enumerate() {
            if let Some(t) = z.at(i).map_err(datetime_error)? {
                *flag = zone_info(z.time_zone(), t, false)?.1 as u8
            }
        }
    }
    logical(flags, shape)
}

#[runmat_macros::runtime_builtin(
    name = "tzoffset",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn tzoffset_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
) -> BuiltinResult<Value> {
    let ctx = runtime.as_ref();
    let count = preflight(ctx, "tzoffset", 2)?;
    let (zone, shape, len) = zoned_input(&value)?;
    let mut out = vec![vec![f64::NAN; len]; count];
    if let Some(z) = zone {
        for i in 0..len {
            if let Some(t) = z.at(i).map_err(datetime_error)? {
                let (offset, _, shift) = zone_info(z.time_zone(), t, count == 2)?;
                out[0][i] = offset as f64 / 86400.;
                if count == 2 {
                    out[1][i] = shift as f64 / 86400.
                }
            }
        }
    }
    let mut values = out
        .into_iter()
        .map(|v| {
            duration_object_from_days_tensor(
                ctx,
                Tensor::new(v, shape.clone()).map_err(datetime_error)?,
                "hh:mm:ss",
            )
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    Ok(if count == 1 {
        values.remove(0)
    } else {
        Value::output_list(values)
    })
}

#[runmat_macros::runtime_builtin(
    name = "timezones",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn timezones_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    use crate::builtins::table;
    use runmat_time::IanaTimeZone;
    let ctx = runtime.as_ref();
    let count = preflight(ctx, "timezones", 2)?;
    let area = match args.len() {
        0 => "All".to_owned(),
        1 => scalar_text(&args[0], "timezones")?,
        _ => {
            return Err(datetime_argument_error(
                "timezones: expected at most one area",
            ))
        }
    };
    if !runmat_builtins::is_calendar_area(&area) {
        return Err(datetime_argument_error(
            "timezones: unknown geographic area",
        ));
    }
    let year = current_naive_local(ctx)?.year();
    let jan = |y| {
        NaiveDate::from_ymd_opt(y, 1, 1)
            .and_then(|d| {
                jiff::Timestamp::from_second(
                    d.and_time(chrono::NaiveTime::MIN).and_utc().timestamp(),
                )
                .ok()
            })
            .ok_or_else(|| datetime_error("timezones: year out of range"))
    };
    let (first, next) = (jan(year)?, jan(year + 1)?);
    let mut names = Vec::new();
    let mut areas = Vec::new();
    let mut standard = Vec::new();
    let mut dst = Vec::new();
    for zone in IanaTimeZone::available() {
        let region = zone
            .name()
            .split_once('/')
            .map(|(r, _)| r)
            .filter(|s| runmat_builtins::is_calendar_area(s))
            .unwrap_or("Etc");
        if !area.eq_ignore_ascii_case("All") && !area.eq_ignore_ascii_case(region) {
            continue;
        }
        let rules = zone.rules();
        let initial = rules.to_offset_info(first);
        let mut regular = None;
        let mut summer = None;
        for (active, seconds) in
            std::iter::once((initial.dst().is_dst(), initial.offset().seconds())).chain(
                rules
                    .following(first)
                    .take_while(|t| t.timestamp() < next)
                    .map(|t| (t.dst().is_dst(), t.offset().seconds())),
            )
        {
            if active {
                summer = Some(seconds)
            } else {
                regular = Some(seconds)
            }
        }
        let base = regular.unwrap_or_else(|| initial.offset().seconds());
        names.push(Value::CharArray(CharArray::new_row(zone.name())));
        areas.push(region.to_owned());
        standard.push(base as f64 / 3600.);
        dst.push((summer.unwrap_or(base) - base) as f64 / 3600.);
    }
    let n = names.len();
    let labels = Value::StringArray(StringArray::new_2d(areas, n, 1).map_err(datetime_error)?);
    let region = crate::call::BuiltinArguments::from_borrowed(&[labels], ctx)?;
    table::ensure_table_class_registered();
    let result = table::table_from_columns_with_properties(
        ["Name", "Area", "UTCOffset", "DSTOffset"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
        vec![
            Value::Cell(runmat_value::CellArray::new(names, n, 1).map_err(datetime_error)?),
            table::categorical_from_args(region.view())?,
            Value::Tensor(Tensor::new_2d(standard, n, 1).map_err(datetime_error)?),
            Value::Tensor(Tensor::new_2d(dst, n, 1).map_err(datetime_error)?),
        ],
        None,
    )?;
    if count == 1 {
        return Ok(result);
    }
    Ok(Value::output_list(vec![
        result,
        Value::CharArray(CharArray::new_row(IanaTimeZone::VERSION)),
    ]))
}

mod difference;

async fn endpoint(runtime: Option<RuntimeContext>, value: Value) -> BuiltinResult<Value> {
    if is_datetime_object(&value) {
        return Ok(value);
    }
    if !matches!(
        value,
        Value::CharArray(_) | Value::String(_) | Value::StringArray(_) | Value::Cell(_)
    ) {
        return Err(datetime_argument_error(
            "between: expected datetime or date text",
        ));
    }
    let args = crate::call::BuiltinArguments::from_borrowed(&[value], runtime.as_ref())?;
    super::constructor_builtin::datetime_builtin(runtime, args).await
}

#[runmat_macros::runtime_builtin(
    name = "between",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn between_builtin(
    runtime: Option<RuntimeContext>,
    start: Value,
    end: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    preflight(runtime.as_ref(), "between", 1)?;
    if !is_datetime_object(&start) && !is_datetime_object(&end) {
        return Err(datetime_argument_error(
            "between: at least one endpoint must be a datetime",
        ));
    }
    let start = endpoint(runtime.clone(), start).await?;
    let end = endpoint(runtime.clone(), end).await?;
    difference::compute(
        runtime.as_ref(),
        &Dates::read(&start)?,
        Some(&Dates::read(&end)?),
        &rest,
    )
}

#[runmat_macros::runtime_builtin(
    name = "caldiff",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn caldiff_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    preflight(runtime.as_ref(), "caldiff", 1)?;
    difference::compute(runtime.as_ref(), &Dates::read(&value)?, None, &rest)
}
