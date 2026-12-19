use super::*;
use crate::builtins::common::tensor::tensor_value_f64;
use crate::builtins::{datetime, duration};
use chrono::{Datelike, Months, NaiveDate};
use runmat_value::zoned_datetime::{PosixInstant, ZonedArray};

pub(super) type Tick = i128;
const SECOND: Tick = 1_000_000_000;
const DAY: Tick = 86400 * SECOND;
#[derive(PartialEq, Eq, Clone, Copy)]
enum Kind {
    Elapsed,
    Civil,
    Instant,
}

pub(super) struct Times {
    kind: Kind,
    pub ticks: Vec<Tick>,
}
fn from_days(days: f64) -> BuiltinResult<Tick> {
    if !days.is_finite() || days.abs() > 1e14 {
        return Err(invalid_argument("expected finite row times in range"));
    }
    Ok(days.trunc() as Tick * DAY + (days.fract() * DAY as f64).round() as Tick)
}
fn days(t: Tick) -> f64 {
    (t / DAY) as f64 + (t % DAY) as f64 / DAY as f64
}
fn tensor_ticks(t: &Tensor) -> BuiltinResult<Vec<Tick>> {
    if t.shape().iter().filter(|&&n| n != 1).count() > 1 {
        return Err(invalid_argument("expected a vector of times"));
    }
    (0..t.len())
        .map(|i| from_days(tensor_value_f64(t, i)))
        .collect()
}
impl Times {
    pub fn read(v: &Value) -> BuiltinResult<Self> {
        if datetime::is_datetime_object(v) {
            if let Value::Object(o) = v {
                if let Some(a) = ZonedArray::from_object(o).map_err(invalid_argument)? {
                    if a.shape().iter().filter(|&&n| n != 1).count() > 1 {
                        return Err(invalid_argument("expected a time vector"));
                    }
                    let mut ticks = Vec::with_capacity(a.len());
                    for i in 0..a.len() {
                        let (s, n) = a
                            .at(i)
                            .map_err(invalid_argument)?
                            .ok_or_else(|| invalid_argument("missing row time"))?
                            .parts();
                        ticks.push(s as Tick * SECOND + n as Tick);
                    }
                    return Ok(Self {
                        kind: Kind::Instant,
                        ticks,
                    });
                }
            }
            return Ok(Self {
                kind: Kind::Civil,
                ticks: tensor_ticks(&datetime::serials_from_datetime_value(v)?)?,
            });
        }
        let ticks = match duration::duration_host_component(v)? {
            Value::Tensor(t) => tensor_ticks(t)?,
            Value::Num(n) => vec![from_days(*n)?],
            _ => return Err(invalid_argument("expected duration or datetime row times")),
        };
        Ok(Self {
            kind: Kind::Elapsed,
            ticks,
        })
    }
    pub async fn publish(
        &self,
        ctx: Option<&RuntimeContext>,
        source: &Value,
    ) -> BuiltinResult<Value> {
        let shape = vec![self.ticks.len(), 1];
        if self.kind == Kind::Instant {
            let Value::Object(o) = source else {
                return Err(invalid_argument("expected a zoned time"));
            };
            let zone = ZonedArray::from_object(o)
                .map_err(invalid_argument)?
                .ok_or_else(|| invalid_argument("missing time zone"))?;
            let values = self
                .ticks
                .iter()
                .map(|t| {
                    let secs = i64::try_from(t.div_euclid(SECOND))
                        .map_err(|_| invalid_argument("time overflow"))?;
                    Ok(Some(
                        PosixInstant::new(secs, t.rem_euclid(SECOND) as u32)
                            .ok_or_else(|| invalid_argument("invalid instant"))?,
                    ))
                })
                .collect::<BuiltinResult<Vec<_>>>()?;
            return datetime::datetime_object_from_zoned_instants_shaped(
                ctx,
                zone.zone(),
                &shape,
                &datetime::datetime_format_from_value(source)?,
                &values,
            )
            .await;
        }
        let tensor = Tensor::new(self.ticks.iter().copied().map(days).collect(), shape)
            .map_err(invalid_argument)?;
        if self.kind == Kind::Elapsed {
            duration::duration_object_from_days_tensor(
                ctx,
                tensor,
                duration::duration_format_from_value(source)?,
            )
        } else {
            datetime::datetime_object_from_serial_tensor(
                ctx,
                tensor,
                datetime::datetime_format_from_value(source)?,
            )
        }
    }
}

fn fixed(start: Tick, stop: Tick, step: Tick) -> BuiltinResult<Vec<Tick>> {
    if step <= 0 {
        return Err(invalid_argument("time step must be positive"));
    }
    let n = usize::try_from((stop - start) / step + 1)
        .map_err(|_| invalid_argument("time grid overflow"))?;
    let mut ticks = Vec::new();
    ticks
        .try_reserve_exact(n)
        .map_err(|_| invalid_argument("time grid too large"))?;
    ticks.extend((0..n).map(|i| start + i as Tick * step));
    Ok(ticks)
}
fn calendar(lo: Tick, hi: Tick, months: u32) -> BuiltinResult<Vec<Tick>> {
    let d = datetime::naive_from_datenum(days(lo))?;
    let mut date = NaiveDate::from_ymd_opt(d.year(), d.month0() / months * months + 1, 1)
        .ok_or_else(|| invalid_argument("invalid month"))?;
    let mut ticks = vec![];
    loop {
        let time = from_days(datetime::datenum_from_naive(
            date.and_hms_opt(0, 0, 0).unwrap(),
        ))?;
        if time > hi {
            break;
        }
        ticks.push(time);
        date = date
            .checked_add_months(Months::new(months))
            .ok_or_else(|| invalid_argument("month overflow"))?;
    }
    Ok(ticks)
}

pub(super) fn grid(
    inputs: &[Times],
    basis: Option<&Value>,
    step: Option<&Value>,
    rate: Option<&Value>,
    sync: bool,
) -> BuiltinResult<Times> {
    let kind = inputs[0].kind;
    if inputs.iter().any(|v| v.kind != kind) {
        return Err(invalid_argument(
            "row time classes or time zone awareness differ",
        ));
    }
    let key = match basis {
        Some(v) if matches!(v, Value::Object(_)) => {
            if step.is_some() || rate.is_some() {
                return Err(invalid_argument("time vector cannot specify a step"));
            }
            let explicit = Times::read(v)?;
            if explicit.kind != kind || explicit.ticks.windows(2).any(|w| w[0] >= w[1]) {
                return Err(invalid_argument(
                    "new times must match the input class and increase strictly",
                ));
            }
            return Ok(explicit);
        }
        Some(v) => scalar_text(v, "time basis")?.to_ascii_lowercase(),
        None => "union".into(),
    };
    if (key == "regular") != (step.is_some() || rate.is_some()) {
        return Err(invalid_argument(
            "regular grids require TimeStep or SampleRate",
        ));
    }
    let times = inputs
        .iter()
        .map(|v| {
            v.ticks
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>()
        })
        .collect::<Vec<_>>();
    let all = times
        .iter()
        .flatten()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    let (lo, hi) = (
        all.first().copied().unwrap_or(0),
        all.last().copied().unwrap_or(0),
    );
    let ticks = match key.as_str() {
        "union" if sync => all.into_iter().collect(),
        "first" if sync => times[0].iter().copied().collect(),
        "last" if sync => times.last().unwrap().iter().copied().collect(),
        "intersection" if sync => all
            .into_iter()
            .filter(|t| times.iter().all(|a| a.contains(t)))
            .collect(),
        "commonrange" if sync => all
            .into_iter()
            .filter(|t| {
                times
                    .iter()
                    .all(|a| a.first().is_some_and(|x| x <= t) && a.last().is_some_and(|x| x >= t))
            })
            .collect(),
        "regular" => {
            let dt = if let Some(v) = step {
                let a = Times::read(v)?;
                if a.kind != Kind::Elapsed || a.ticks.len() != 1 {
                    return Err(invalid_argument("expected a scalar duration step"));
                }
                a.ticks[0]
            } else {
                let hz = match rate {
                    Some(Value::Num(n)) => *n,
                    Some(Value::Tensor(t)) if t.len() == 1 => tensor_value_f64(t, 0),
                    _ => return Err(invalid_argument("expected scalar SampleRate")),
                };
                if !hz.is_finite() || hz <= 0. {
                    return Err(invalid_argument("expected positive SampleRate"));
                }
                (SECOND as f64 / hz).round() as Tick
            };
            fixed(lo, hi, dt)?
        }
        "yearly" | "quarterly" | "monthly" if kind == Kind::Civil => calendar(
            lo,
            hi,
            match key.as_str() {
                "yearly" => 12,
                "quarterly" => 3,
                _ => 1,
            },
        )?,
        _ => {
            let unit = match key.as_str() {
                "weekly" if kind == Kind::Civil => DAY * 7,
                "daily" if kind != Kind::Instant => DAY,
                "hourly" => SECOND * 3600,
                "minutely" => SECOND * 60,
                "secondly" => SECOND,
                _ => return Err(invalid_argument("invalid time basis for these row times")),
            };
            let start = if key == "weekly" {
                let d = datetime::naive_from_datenum(days(lo))?;
                (lo.div_euclid(DAY) - Tick::from(d.weekday().num_days_from_sunday())) * DAY
            } else {
                lo.div_euclid(unit) * unit
            };
            fixed(start, hi, unit)?
        }
    };
    Ok(Times {
        kind,
        ticks: if inputs.iter().all(|a| a.ticks.is_empty()) {
            vec![]
        } else {
            ticks
        },
    })
}
