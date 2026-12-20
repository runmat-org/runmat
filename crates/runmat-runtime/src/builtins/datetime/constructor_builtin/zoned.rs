use super::super::capabilities::DEFAULT_DATE_FORMAT;
use super::*;
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan, HostAllocationPolicy, HostAllocationReceipt,
    },
    RuntimeCalendarInstant, RuntimeContext,
};
use runmat_value::{
    zoned_datetime::{DatetimeZone, PosixInstant, ZonedArrayAllocation, NANOS_PER_SECOND},
    NumericDType, NumericScalar, Utf8Text,
};

pub(super) enum OptionText<'a> {
    Borrowed(&'a Utf8Text),
    Decoded(Utf8Text),
}

impl std::ops::Deref for OptionText<'_> {
    type Target = str;

    fn deref(&self) -> &str {
        match self {
            Self::Borrowed(text) => text.as_str(),
            Self::Decoded(text) => text.as_str(),
        }
    }
}

pub(super) struct ZonedWork<'a> {
    runtime: Option<&'a RuntimeContext>,
    authority: Option<CapturedHostAllocation>,
    budget: Option<crate::execution::CpuCooperationBudget>,
}

impl<'a> ZonedWork<'a> {
    pub(super) fn capture(runtime: Option<&'a RuntimeContext>) -> BuiltinResult<Self> {
        let authority = runtime
            .map(CapturedHostAllocation::capture)
            .transpose()
            .map_err(|cause| datetime_allocation_error(runtime, cause))?;
        let budget = runtime.zip(authority.as_ref()).map(|(runtime, authority)| {
            crate::execution::CpuCooperationBudget::new(
                runtime.execution().clone(),
                authority.cancellation_token(),
            )
        });
        let work = Self {
            runtime,
            authority,
            budget,
        };
        work.check()?;
        Ok(work)
    }

    fn context(&self) -> Option<(&'a RuntimeContext, &CapturedHostAllocation)> {
        self.runtime.zip(self.authority.as_ref())
    }

    fn check(&self) -> BuiltinResult<()> {
        match self.context() {
            Some((runtime, authority)) => authority.check(runtime),
            None => HostAllocationReceipt::policy(None).and_then(|policy| {
                if policy == HostAllocationPolicy::Unbounded {
                    Ok(())
                } else {
                    Err(HostAllocationError::StaleAuthority)
                }
            }),
        }
        .map_err(|cause| datetime_allocation_error(self.runtime, cause))
    }

    fn admit(&self, plan: HostAllocationPlan) -> BuiltinResult<Option<HostAllocationReceipt>> {
        self.check()?;
        self.context()
            .map(|(runtime, authority)| authority.admit(runtime, plan))
            .transpose()
            .map(Option::flatten)
            .map_err(|cause| datetime_allocation_error(self.runtime, cause))
    }

    pub(super) async fn cooperate(&mut self, amount: u64) -> BuiltinResult<()> {
        self.check()?;
        if let Some(budget) = &mut self.budget {
            budget
                .checkpoint(amount)
                .await
                .map_err(|cause| datetime_execution_error(self.runtime, cause))?;
        }
        self.check()
    }

    fn bounded_chunk(&self) -> usize {
        self.budget
            .as_ref()
            .and_then(crate::execution::CpuCooperationBudget::remaining_until_turn)
            .map_or(256, |remaining| remaining.get().min(256) as usize)
    }

    fn text(&self, text: &str) -> BuiltinResult<Value> {
        self.check()?;
        let text = match self.context() {
            Some((runtime, authority)) => {
                crate::call::argument_text::copy_parts_captured(&[text], runtime, authority)?
            }
            None => text.into(),
        };
        self.check()?;
        Ok(Value::String(text.into()))
    }

    pub(super) fn option_text<'b>(
        &self,
        value: &'b Value,
    ) -> BuiltinResult<Option<OptionText<'b>>> {
        self.check()?;
        let text = match value {
            Value::String(text) => text.text_ref().map(OptionText::Borrowed),
            Value::StringArray(array) if array.validate_layout().is_ok() => match array.data() {
                [text] => text.text_ref().map(OptionText::Borrowed),
                _ => None,
            },
            // '' (0x0 char) is empty option text, as in 'TimeZone',''.
            Value::CharArray(array)
                if (array.rows == 1 || array.data().is_empty())
                    && crate::builtins::common::shape::effective_rank(array.shape()) == 2
                    && array.validate_layout().is_ok() =>
            {
                let text = match self.context() {
                    Some((runtime, authority)) => crate::call::argument_text::copy_chars_captured(
                        array.data(),
                        runtime,
                        authority,
                    )?,
                    None => crate::call::argument_text::copy_chars(array.data(), None)?,
                };
                Some(OptionText::Decoded(text))
            }
            _ => None,
        };
        self.check()?;
        Ok(text)
    }

    fn option_value(&self, text: Option<&OptionText<'_>>, default: &str) -> BuiltinResult<Value> {
        match text {
            Some(text) => Ok(Value::String(self.retain_option(text)?.into())),
            None => self.text(default),
        }
    }

    pub(super) fn retain_option(&self, text: &OptionText<'_>) -> BuiltinResult<Utf8Text> {
        self.check()?;
        let retained = match (text, self.context()) {
            (OptionText::Borrowed(text), Some((runtime, authority))) => {
                crate::call::argument_text::retain_captured(text, runtime, authority)?
            }
            (OptionText::Borrowed(text), None) => (*text).clone(),
            (OptionText::Decoded(text), _) => text.clone(),
        };
        self.check()?;
        Ok(retained)
    }
}

fn datetime_allocation_error(
    runtime: Option<&RuntimeContext>,
    cause: HostAllocationError,
) -> RuntimeError {
    let mut error = host_allocation_runtime_error(
        runtime,
        "RunMat:datetime:AllocationFailed",
        "datetime: zoned instant allocation failed",
        cause,
    );
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}

fn explicit_zone<'a>(options: &'a DatetimeOptions<'_>) -> BuiltinResult<DatetimeZone<'a>> {
    let label = options.time_zone.as_deref().expect("explicit zone");
    DatetimeZone::parse(label).ok_or_else(|| {
        datetime_argument_error(
            "datetime: TimeZone must be UTC, a fixed ±HH:mm offset, or a bundled IANA name",
        )
    })
}

pub(super) fn is_now(input: &Value) -> bool {
    let is_now = |text: &str| text.eq_ignore_ascii_case("now");
    match input {
        Value::String(text) => text.as_str().is_some_and(is_now),
        Value::StringArray(array) if array.validate_layout().is_ok() => {
            matches!(array.data(), [text] if text.as_str().is_some_and(is_now))
        }
        Value::CharArray(array)
            if array.data().len() == 3
                && array.rows == 1
                && crate::builtins::common::shape::effective_rank(array.shape()) == 2
                && array.validate_layout().is_ok() =>
        {
            array.data().iter().zip(b"now").all(|(unit, lower)| {
                u8::try_from(unit.raw()).is_ok_and(|byte| byte.eq_ignore_ascii_case(lower))
            })
        }
        _ => false,
    }
}

pub(super) async fn from_now(
    work: &mut ZonedWork<'_>,
    options: &DatetimeOptions<'_>,
) -> BuiltinResult<Value> {
    let zone = explicit_zone(options)?;
    let runtime = work
        .runtime
        .ok_or_else(|| datetime_error("current calendar time requires a runtime context"))?;
    let timing = runtime.service_ports().timing()?;
    work.check()?;
    let sample = timing.wall_time_since_epoch();
    work.check()?;
    let instant = super::super::conversion::wall_calendar_instant(sample)?;
    let value = PosixInstant::new(instant.unix_seconds(), instant.nanosecond())
        .ok_or_else(|| datetime_error("current clock cannot be represented as a POSIX instant"))?;
    from_instants(
        work,
        zone,
        &[1, 1],
        1,
        options,
        DEFAULT_DATETIME_FORMAT,
        |_| Ok(Some(value)),
    )
    .await
}

pub(super) async fn from_fixed_civil_scalar(
    work: &mut ZonedWork<'_>,
    components: crate::call::FunctionArgumentView<'_>,
    options: &DatetimeOptions<'_>,
) -> BuiltinResult<Value> {
    let zone = explicit_zone(options)?;
    let offset = zone.fixed_offset().ok_or_else(|| datetime_argument_error(
        "datetime: scalar civil components require UTC or a fixed offset; named-zone wall-time resolution is not supported",
    ))?;
    let mut values = [0.0; 7];
    for (slot, component) in values.iter_mut().zip(components.iter()) {
        work.check()?;
        let numeric = match component {
            Value::Num(value) => Some(NumericScalar::F64(*value)),
            Value::Int(value) => Some(value.clone().into()),
            Value::Tensor(tensor) if tensor.len() == 1 && tensor.validate_shape().is_ok() => {
                tensor.numeric_value_at(0)
            }
            _ => None,
        };
        *slot = numeric
            .and_then(|value| match value {
                NumericScalar::F64(value) => Some(value),
                NumericScalar::F32(value) => Some(f64::from(value)),
                integer => integer.into_int_value()?.to_exact_f64(),
            })
            .ok_or_else(|| {
                datetime_argument_error(
                    "datetime: fixed-zone civil components must be exact real host scalars",
                )
            })?;
    }
    let [year, month, day, hour, minute, seconds, millis] = values;
    let instant = if values.iter().any(|value| value.is_nan()) {
        None
    } else {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(datetime_argument_error(
                "datetime: fixed-zone civil components must be finite or missing",
            ));
        }
        if components.len() == 7 && seconds.fract() != 0.0 {
            return Err(datetime_error(
                "datetime: second must be integral when a millisecond component is supplied",
            ));
        }
        let seconds = seconds + millis / 1000.0;
        if !seconds.is_finite() {
            return Err(datetime_error(
                "datetime: combined second is outside the supported range",
            ));
        }
        // Interpret the normalized civil clock under the requested constant
        // offset. Avoid a floating serial-date or fractional POSIX round trip.
        let civil =
            civil_from_finite_components(year, month, day, hour, minute, seconds)?.and_utc();
        let seconds = civil
            .timestamp()
            .checked_sub(i64::from(offset))
            .ok_or_else(|| datetime_error("datetime: civil time is outside the supported range"))?;
        Some(
            PosixInstant::new(seconds, civil.timestamp_subsec_nanos())
                .ok_or_else(|| datetime_error("datetime: invalid civil fractional second"))?,
        )
    };
    let default_format = if components.len() == 3 {
        DEFAULT_DATE_FORMAT
    } else {
        DEFAULT_DATETIME_FORMAT
    };
    from_instants(work, zone, &[1, 1], 1, options, default_format, |_| {
        Ok(instant)
    })
    .await
}

/// `datetime(..., 'TimeZone', tz)` for every input form without a dedicated
/// exact path: `civil` is the unzoned datetime the same inputs construct, and
/// each clock time is read in `tz`. A clock time in a gap moves forward by the
/// gap length; one in a fold takes the later instant.
pub(super) async fn from_civil_datetime(
    work: &mut ZonedWork<'_>,
    civil: &Value,
    options: &DatetimeOptions<'_>,
) -> BuiltinResult<Value> {
    let zone = explicit_zone(options)?;
    clock_in_zone(work, civil, zone, options).await
}

/// The clock times of an unzoned datetime read in `zone` (as
/// `datetime(t, 'TimeZone', zone)`), keeping its Format. Zoned calendar
/// operations (dateshift) run on the clock times and come back through here.
pub(crate) async fn datetime_clock_in_zone(
    runtime: Option<&RuntimeContext>,
    civil: &Value,
    zone: &str,
) -> BuiltinResult<Value> {
    let zone = DatetimeZone::parse(zone)
        .ok_or_else(|| datetime_argument_error("datetime: stored time zone is not supported"))?;
    let mut work = ZonedWork::capture(runtime)?;
    ensure_datetime_class_registered();
    clock_in_zone(&mut work, civil, zone, &DatetimeOptions::default()).await
}

async fn clock_in_zone(
    work: &mut ZonedWork<'_>,
    civil: &Value,
    zone: DatetimeZone<'_>,
    options: &DatetimeOptions<'_>,
) -> BuiltinResult<Value> {
    let Value::Object(object) = civil else {
        return Err(datetime_error("datetime: expected a datetime value"));
    };
    let serials = local_serial_tensor_for_object(object)?;
    let len = serials.len();
    let shape = if serials.shape().is_empty() {
        vec![1, 1]
    } else {
        serials.shape().to_vec()
    };
    let default_format = datetime_format_from_value(civil)?;
    let calendar = crate::context::ZonedCivilCalendar::capture(zone, work.runtime)?;
    from_instants(work, zone, &shape, len, options, &default_format, |index| {
        let serial = tensor::tensor_value_f64(&serials, index);
        if serial.is_nan() {
            return Ok(None);
        }
        calendar
            .resolve_local(clock_from_serial(serial)?)
            .map(Some)
            .ok_or_else(|| datetime_error("datetime: civil time is outside the supported range"))
    })
    .await
}

/// `datetime(t)` and `datetime(t, 'TimeZone', tz)` for a zoned `t`: the same
/// instants, displayed in `tz` when it is given.
pub(super) async fn rezone(
    work: &mut ZonedWork<'_>,
    source: &Value,
    options: &DatetimeOptions<'_>,
) -> BuiltinResult<Value> {
    let Value::Object(object) = source else {
        return Err(datetime_error("datetime: expected a datetime value"));
    };
    let array = runmat_value::zoned_datetime::ZonedArray::from_object(object)
        .map_err(datetime_error)?
        .ok_or_else(|| datetime_error("datetime: expected a zoned datetime value"))?;
    let zone = match options.time_zone {
        Some(_) => explicit_zone(options)?,
        None => array.time_zone(),
    };
    let default_format = datetime_format_from_value(source)?;
    let shape = array.shape().to_vec();
    from_instants(
        work,
        zone,
        &shape,
        array.len(),
        options,
        &default_format,
        |index| array.at(index).map_err(datetime_error),
    )
    .await
}

#[derive(Clone, Copy)]
pub(super) struct Epoch {
    origin: (i64, u32),
    rate: i64,
    days: Option<f64>,
}

impl Epoch {
    pub(super) fn resolve(
        encoding: DatetimeEncoding,
        options: &DatetimeOptions<'_>,
        work: &ZonedWork<'_>,
    ) -> BuiltinResult<Self> {
        let mut scale = Self {
            origin: (0, 0),
            rate: 1,
            days: None,
        };
        match encoding {
            DatetimeEncoding::Julian => scale.days = Some(2440587.5),
            DatetimeEncoding::ModifiedJulian => scale.days = Some(40587.0),
            DatetimeEncoding::Ntfs => {
                scale.origin = (-11644473600, 0);
                scale.rate = 10000000;
            }
            DatetimeEncoding::Epoch => {
                scale.rate = options.ticks.unwrap_or(1.0) as i64;
                let invalid = || {
                    datetime_argument_error(
                        "datetime: Epoch requires a valid scalar datetime or date text",
                    )
                };
                if let Some(value) = options.epoch {
                    let naive = if let Value::Object(object) = value {
                        if let Some(zoned) =
                            runmat_value::zoned_datetime::ZonedArray::from_object(object)
                                .map_err(datetime_error)?
                        {
                            if zoned.len() != 1 {
                                return Err(invalid());
                            }
                            scale.origin = zoned
                                .at(0)
                                .map_err(datetime_error)?
                                .ok_or_else(invalid)?
                                .parts();
                            return Ok(scale);
                        }
                        let dates = serials_from_datetime_value(value)?;
                        if dates.len() != 1 {
                            return Err(invalid());
                        }
                        naive_from_datenum(dates.materialize_f64()[0])?
                    } else {
                        let text = work.option_text(value)?.ok_or_else(invalid)?;
                        parse_datetime_text(&text).ok_or_else(invalid)?.0
                    };
                    let utc = naive.and_utc();
                    scale.origin = (utc.timestamp(), utc.timestamp_subsec_nanos());
                }
            }
            DatetimeEncoding::Posix => {}
            _ => {
                return Err(datetime_argument_error(
                    "datetime: expected an instant encoding",
                ))
            }
        }
        Ok(scale)
    }

    pub(super) fn instant(self, value: NumericScalar) -> BuiltinResult<Option<PosixInstant>> {
        if let Some(day) = self.days {
            return convert(NumericScalar::F64(
                (value.materialize_f64() - day) * capabilities::SECONDS_PER_DAY,
            ));
        }
        if self.rate == 1 && self.origin == (0, 0) {
            return convert(value);
        }
        let billion = i128::from(NANOS_PER_SECOND);
        let offset = if let Some(integer) = value.into_int_value() {
            // Preserve all integral ticks, including NTFS values above flintmax.
            let ticks = integer.to_i128() * billion;
            let rate = i128::from(self.rate);
            (ticks + ticks.signum() * (rate / 2)) / rate
        } else {
            let Some((sec, ns)) = float_seconds(value.materialize_f64() / self.rate as f64)? else {
                return Ok(None);
            };
            i128::from(sec) * billion + i128::from(ns)
        };
        let total = i128::from(self.origin.0) * billion + i128::from(self.origin.1) + offset;
        let seconds = i64::try_from(total.div_euclid(billion))
            .map_err(|_| datetime_argument_error("datetime: instant out of range"))?;
        Ok(PosixInstant::new(seconds, total.rem_euclid(billion) as u32))
    }
}

pub(super) async fn from_epoch(
    epoch: Epoch,
    work: &mut ZonedWork<'_>,
    input: &Value,
    options: &DatetimeOptions<'_>,
) -> BuiltinResult<Value> {
    let zone = explicit_zone(options)?;
    let (shape, len) = match input {
        Value::Tensor(tensor) => (tensor.shape(), tensor.len()),
        Value::Int(_) | Value::Num(_) => (&[1, 1][..], 1),
        _ => {
            return Err(datetime_argument_error(
                "datetime: zoned POSIX conversion requires real dense host numeric input",
            ))
        }
    };
    // Validate the same geometry before selecting any allocation route. Rank
    // zero represents one element; genuinely empty shapes retain their axes.
    let mut count = 1usize;
    for chunk in shape.chunks(256) {
        for &extent in chunk {
            count = count
                .checked_mul(extent)
                .ok_or_else(|| datetime_argument_error("datetime: POSIX input shape overflows"))?;
        }
        work.cooperate(chunk.len() as u64).await?;
    }
    if count != len {
        return Err(datetime_argument_error(
            "datetime: POSIX input shape and payload disagree",
        ));
    }
    let shape = if shape.is_empty() { &[1, 1] } else { shape };
    from_instants(
        work,
        zone,
        shape,
        len,
        options,
        DEFAULT_DATETIME_FORMAT,
        |index| {
            let numeric = match input {
                Value::Num(value) => NumericScalar::F64(*value),
                Value::Int(value) => value.clone().into(),
                Value::Tensor(tensor) => tensor
                    .numeric_value_at(index)
                    .ok_or_else(|| datetime_error("invalid numeric POSIX input storage"))?,
                _ => unreachable!("validated POSIX input"),
            };
            epoch.instant(numeric)
        },
    )
    .await
}

/// Construct a typed datetime column from exact, already decoded instants.
pub(crate) async fn datetime_object_from_zoned_instants(
    runtime: Option<&RuntimeContext>,
    zone: &str,
    instants: &[Option<PosixInstant>],
) -> BuiltinResult<Value> {
    let zone = DatetimeZone::parse(zone)
        .ok_or_else(|| datetime_argument_error("datetime: stored time zone is not supported"))?;
    let mut work = ZonedWork::capture(runtime)?;
    ensure_datetime_class_registered();
    from_instants(
        &mut work,
        zone,
        &[instants.len(), 1],
        instants.len(),
        &DatetimeOptions::default(),
        DEFAULT_DATETIME_FORMAT,
        |row| Ok(instants[row]),
    )
    .await
}

/// A zoned datetime array of `shape` with display `format`, from instants in
/// column-major order (None is NaT).
pub(crate) async fn datetime_object_from_zoned_instants_shaped(
    runtime: Option<&RuntimeContext>,
    zone: &str,
    shape: &[usize],
    format: &str,
    instants: &[Option<PosixInstant>],
) -> BuiltinResult<Value> {
    let zone = DatetimeZone::parse(zone)
        .ok_or_else(|| datetime_argument_error("datetime: stored time zone is not supported"))?;
    let mut work = ZonedWork::capture(runtime)?;
    ensure_datetime_class_registered();
    from_instants(
        &mut work,
        zone,
        shape,
        instants.len(),
        &DatetimeOptions::default(),
        format,
        |row| Ok(instants[row]),
    )
    .await
}

async fn from_instants(
    work: &mut ZonedWork<'_>,
    zone: DatetimeZone<'_>,
    shape: &[usize],
    len: usize,
    options: &DatetimeOptions<'_>,
    default_format: &str,
    mut instant_at: impl FnMut(usize) -> BuiltinResult<Option<PosixInstant>>,
) -> BuiltinResult<Value> {
    let runtime = work.runtime;
    let retained = HostAllocationPlan::retained_tensor_bytes(NumericDType::I64, shape)
        .and_then(|bytes| {
            bytes
                .checked_add(HostAllocationPlan::retained_tensor_bytes(
                    NumericDType::U32,
                    shape,
                )?)
                .ok_or(HostAllocationError::Overflow)
        })
        .map_err(|error| datetime_allocation_error(runtime, error))?;
    let plan = HostAllocationPlan::new(0, retained)
        .map_err(|error| datetime_allocation_error(runtime, error))?;
    let receipt = work.admit(plan)?;
    let mut output = match &receipt {
        Some(receipt) => {
            let runtime = runtime.expect("managed datetime runtime");
            let permit = receipt
                .output_permit(runtime)
                .map_err(|error| datetime_allocation_error(Some(runtime), error))?;
            ZonedArrayAllocation::exact(shape, &permit)
                .map_err(|error| datetime_allocation_error(Some(runtime), error.into()))?
        }
        None => ZonedArrayAllocation::new(len),
    };
    let mut begin = 0usize;
    while begin < len {
        let end = begin.saturating_add(work.bounded_chunk()).min(len);
        for index in begin..end {
            let instant = instant_at(index)?;
            if instant.is_some_and(|value| {
                RuntimeCalendarInstant::from_zoned_posix_instant(value, zone).is_none()
            }) {
                return Err(datetime_argument_error(
                    "datetime: POSIX time is outside the supported calendar range",
                ));
            }
            output.set(index, instant);
        }
        work.cooperate((end - begin) as u64).await?;
        begin = end;
    }
    work.check()?;
    let format = work.option_value(options.format.as_ref(), default_format)?;
    let zone = work.option_value(options.time_zone.as_ref(), zone.label())?;
    let fields = output.finish(shape).map_err(datetime_error)?;
    let metadata = [
        (FORMAT_FIELD, &format),
        (runmat_types::standard::DATETIME_TIME_ZONE_PROPERTY, &zone),
    ];
    let properties = fields
        .iter()
        .map(|(key, value)| (*key, value))
        .chain(metadata);
    // All four values own immutable text/numeric data and have no GC edges.
    // The canonical publisher still prepares the final root under the same
    // captured generation, including through property key/metadata growth.
    let object = match work.context() {
        Some((runtime, authority)) => {
            crate::execution::object::construct_object_with_metadata_in_captured_context(
                runtime,
                authority,
                DATETIME_CLASS.display_name(),
                properties,
                None,
                None,
            )?
        }
        None => crate::execution::object::construct_object_from_borrowed_fields(
            None,
            DATETIME_CLASS.display_name(),
            properties,
        )?,
    };
    work.check()?;
    Ok(object.into_value_and_lease().0)
}

fn convert(numeric: NumericScalar) -> BuiltinResult<Option<PosixInstant>> {
    let out_of_range =
        || datetime_argument_error("datetime: POSIX time is outside the supported calendar range");
    let (seconds, nanos) = match numeric {
        NumericScalar::F64(value) => match float_seconds(value)? {
            Some(value) => value,
            None => return Ok(None),
        },
        NumericScalar::F32(value) => match float_seconds(f64::from(value))? {
            Some(value) => value,
            None => return Ok(None),
        },
        integer => (
            integer
                .into_int_value()
                .and_then(|int| int.try_to_i64())
                .ok_or_else(out_of_range)?,
            0,
        ),
    };
    PosixInstant::new(seconds, nanos)
        .map(Some)
        .ok_or_else(out_of_range)
}

fn float_seconds(value: f64) -> BuiltinResult<Option<(i64, u32)>> {
    if value.is_nan() {
        return Ok(None);
    }
    // Split at zero before rounding to avoid cancellation for tiny negative
    // fractions, then move to the floor-seconds convention of the backing.
    if !value.is_finite() || value < i64::MIN as f64 || value >= i64::MAX as f64 {
        return Err(datetime_argument_error(
            "datetime: POSIX time is outside the supported calendar range",
        ));
    }
    let scale = i64::from(NANOS_PER_SECOND);
    let signed_nanos = (value.fract() * f64::from(NANOS_PER_SECOND)).round() as i64;
    let seconds = (value.trunc() as i64)
        .checked_add(signed_nanos.div_euclid(scale))
        .ok_or_else(|| {
            datetime_argument_error("datetime: POSIX time is outside the supported calendar range")
        })?;
    Ok(Some((seconds, signed_nanos.rem_euclid(scale) as u32)))
}
