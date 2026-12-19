//! Reduce the interval in civil months, then civil days, then elapsed seconds.
use super::*;
use crate::call::BuiltinArguments;

#[derive(Default)]
struct Units {
    month_stride: i64,
    day_stride: i64,
    time: bool,
    method: Arithmetic,
}

fn components(value: &Value) -> BuiltinResult<Vec<String>> {
    match value {
        Value::Cell(c) => c
            .data()
            .iter()
            .map(|text| scalar_text(text, "components"))
            .collect(),
        Value::StringArray(a) => a
            .data()
            .iter()
            .map(|s| {
                s.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| datetime_argument_error("missing interval component"))
            })
            .collect(),
        _ => Ok(vec![scalar_text(value, "components")?]),
    }
}

fn options(args: &BuiltinArguments, successive: bool) -> BuiltinResult<(Units, Option<usize>)> {
    let mut end = args.len();
    let mut units = Units::default();
    if end >= 2
        && scalar_text(&args[end - 2], "option")
            .is_ok_and(|s| s.eq_ignore_ascii_case("ArithmeticMethod"))
    {
        units.method = Arithmetic::parse(&scalar_text(&args[end - 1], "ArithmeticMethod")?)?;
        end -= 2;
    }
    let dim = if successive && end == 2 {
        end -= 1;
        let dim = tensor_from_numeric(args[1].clone(), "caldiff")?;
        if dim.len() != 1 {
            return Err(datetime_argument_error(
                "caldiff: expected a scalar dimension",
            ));
        }
        let d = tensor::tensor_value_f64(&dim, 0);
        if d.fract() != 0. || d < 1. || d > usize::MAX as f64 {
            return Err(datetime_argument_error(
                "caldiff: expected a positive integer dimension",
            ));
        }
        Some(d as usize - 1)
    } else {
        None
    };
    match end {
        0 => {
            units.month_stride = 1;
            units.day_stride = 1;
            units.time = true;
        }
        1 => {
            let mut seen = HashSet::new();
            for component in components(&args[0])? {
                let key = component.to_ascii_lowercase();
                match key.as_str() {
                    "years" | "quarters" | "months" => {
                        let stride = match key.as_str() {
                            "years" => 12,
                            "quarters" => 3,
                            _ => 1,
                        };
                        if units.month_stride == 0 || stride < units.month_stride {
                            units.month_stride = stride;
                        }
                    }
                    "weeks" | "days" => {
                        if units.day_stride == 0 || key == "days" {
                            units.day_stride = if key == "days" { 1 } else { 7 }
                        }
                    }
                    "time" => units.time = true,
                    _ => {
                        return Err(datetime_argument_error(
                            "unknown calendar interval component",
                        ))
                    }
                }
                if !seen.insert(key) {
                    return Err(datetime_argument_error(
                        "duplicate calendar interval component",
                    ));
                }
            }
            if seen.is_empty() {
                return Err(datetime_argument_error(
                    "expected calendar interval components",
                ));
            }
            if (units.method == Arithmetic::EndMonth
                && (seen.len() != 1 || !seen.contains("months")))
                || (units.method == Arithmetic::EndQuarter
                    && (seen.len() != 1 || !seen.contains("quarters")))
            {
                return Err(datetime_argument_error(
                    "ArithmeticMethod requires its matching single component",
                ));
            }
        }
        _ => {
            return Err(datetime_argument_error(
                "unexpected calendar interval arguments",
            ))
        }
    }
    if end == 0 && units.method != Arithmetic::Default {
        return Err(datetime_argument_error(
            "specify months or quarters with ArithmeticMethod",
        ));
    }
    Ok((units, dim))
}

fn range() -> RuntimeError {
    datetime_error("calendar difference outside supported range")
}

#[derive(Clone, Copy)]
struct Point {
    clock: NaiveDateTime,
    tick: i128,
}

fn tick(instant: PosixInstant) -> i128 {
    let (s, n) = instant.parts();
    i128::from(s) * 1_000_000_000 + i128::from(n)
}

fn local_tick(clock: NaiveDateTime) -> i128 {
    let t = clock.and_utc();
    i128::from(t.timestamp()) * 1_000_000_000 + i128::from(t.timestamp_subsec_nanos())
}

fn point(
    dates: &Dates<'_>,
    i: usize,
    zone: Option<&ZonedCivilCalendar>,
) -> BuiltinResult<Option<Point>> {
    let Some(mut clock) = dates.clocks[i] else {
        return Ok(None);
    };
    let tick = if let (Some(z), Some(calendar)) = (dates.zoned, zone) {
        let instant = z.at(i).map_err(datetime_error)?.ok_or_else(range)?;
        clock = calendar.at(instant).ok_or_else(range)?.naive_local();
        tick(instant)
    } else {
        local_tick(clock)
    };
    Ok(Some(Point { clock, tick }))
}

impl Units {
    fn difference(
        &self,
        start: Point,
        end: Point,
        zone: Option<&ZonedCivilCalendar>,
    ) -> BuiltinResult<(f64, f64, f64)> {
        let direction = (end.tick - start.tick).signum() as i64;
        let overshoots = |t: i128| (t - end.tick) * i128::from(direction) > 0;
        let at = |months, days| -> BuiltinResult<Point> {
            if months == 0 && days == 0 {
                return Ok(start);
            }
            let clock = self
                .method
                .shift(start.clock, months)?
                .checked_add_signed(Duration::try_days(days).ok_or_else(range)?)
                .ok_or_else(range)?;
            let tick = match zone {
                Some(z) => tick(z.resolve_local(clock).ok_or_else(range)?),
                None => local_tick(clock),
            };
            Ok(Point { clock, tick })
        };
        let truncate = |delta: i64, stride: i64| {
            if stride == 0 || delta.signum() != direction {
                0
            } else {
                delta / stride * stride
            }
        };
        let mut months = truncate(
            (i64::from(end.clock.year()) - i64::from(start.clock.year())) * 12
                + i64::from(end.clock.month())
                - i64::from(start.clock.month()),
            self.month_stride,
        );
        let mut anchor = at(months, 0)?;
        if months != 0 && overshoots(anchor.tick) {
            months -= direction * self.month_stride;
            anchor = at(months, 0)?;
        }
        let mut days = truncate(
            (end.clock.date() - anchor.clock.date()).num_days(),
            self.day_stride,
        );
        let mut result = at(months, days)?;
        if days != 0 && overshoots(result.tick) {
            days -= direction * self.day_stride;
            result = at(months, days)?;
        }
        let seconds = if self.time {
            (end.tick - result.tick) as f64 / 1e9
        } else {
            0.
        };
        Ok((months as f64, days as f64, seconds))
    }
}

pub(super) fn compute(
    ctx: Context<'_>,
    a: &Dates<'_>,
    b: Option<&Dates<'_>>,
    args: &BuiltinArguments,
) -> BuiltinResult<Value> {
    let (units, dim) = options(args, b.is_none())?;
    let mut shape = a.shape.clone();
    let mut stride = 1;
    let mut width = 1;
    if let Some(other) = b {
        if a.clocks.len() == 1 {
            shape = other.shape.clone();
        } else if other.clocks.len() != 1 && shape != other.shape {
            return Err(datetime_argument_error(
                "between: arrays must have matching sizes or a scalar endpoint",
            ));
        }
        if a.zoned.is_some() != other.zoned.is_some() {
            return Err(datetime_argument_error(
                "between: cannot mix zoned and unzoned datetimes",
            ));
        }
    } else {
        let axis = dim.unwrap_or_else(|| shape.iter().position(|n| *n != 1).unwrap_or(0));
        if axis >= shape.len() {
            shape = vec![0, 0];
        } else {
            shape[axis] = shape[axis].saturating_sub(1);
            if !shape.contains(&0) {
                stride = shape[..axis].iter().product();
                width = shape[axis] * stride;
            }
        }
    }
    let count = if shape.contains(&0) {
        0
    } else {
        shape.iter().product()
    };
    let zone = a
        .zoned
        .map(|z| ZonedCivilCalendar::capture(z.time_zone(), ctx))
        .transpose()?;
    let mut months = Vec::with_capacity(count);
    let mut days = Vec::with_capacity(count);
    let mut seconds = Vec::with_capacity(count);
    for i in 0..count {
        let (l, r) = if let Some(other) = b {
            (
                if a.clocks.len() == 1 { 0 } else { i },
                if other.clocks.len() == 1 { 0 } else { i },
            )
        } else {
            let pos = i + (i / width) * stride;
            (pos, pos + stride)
        };
        let (m, d, s) = match (
            point(a, l, zone.as_ref())?,
            point(b.unwrap_or(a), r, zone.as_ref())?,
        ) {
            (Some(start), Some(end)) => units.difference(start, end, zone.as_ref())?,
            _ => (f64::NAN, f64::NAN, 0.),
        };
        months.push(m);
        days.push(d);
        seconds.push(s);
    }
    Interval::from_parts(months, days, seconds, shape, units.method)?.publish(ctx)
}
