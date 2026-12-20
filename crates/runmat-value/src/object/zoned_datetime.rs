//! Canonical borrowed storage for absolute-instant forms of `datetime`.

use crate::{
    ExactHostAllocationPermit, ExactHostNumericAllocationError, ExactHostTensorAllocation,
    IntValue, IntegerStorage, NumericDType, NumericScalar, ObjectInstance, Tensor, Value,
};
use runmat_time::IanaTimeZone;
use runmat_types::standard::{
    DATETIME, DATETIME_INSTANT_NANOS_PROPERTY as NANOS,
    DATETIME_INSTANT_SECONDS_PROPERTY as SECONDS, DATETIME_SERIAL_PROPERTY as SERIAL,
    DATETIME_TIME_ZONE_PROPERTY as ZONE,
};

pub const NANOS_PER_SECOND: u32 = 1_000_000_000;
pub const MAX_FIXED_OFFSET_SECONDS: i32 = 23 * 3600 + 59 * 60;

pub fn instant_field(name: &str) -> bool {
    matches!(name, SECONDS | NANOS)
}

const CIVIL_DAY_SECONDS: f64 = 86400.;

fn whole_seconds(x: f64) -> Option<f64> {
    let seconds = (x.fract() * CIVIL_DAY_SECONDS).round();
    (x.abs() < 1e9 && x.trunc() + seconds / CIVIL_DAY_SECONDS == x)
        .then_some(x.trunc() * CIVIL_DAY_SECONDS + seconds)
}

/// Add a whole-second offset before converting back to a serial day. Adding
/// two rounded day fractions across midnight can otherwise lose one ULP.
pub fn shift_civil_days(start: f64, days: f64) -> f64 {
    match whole_seconds(start).zip(whole_seconds(days)) {
        Some((a, b)) if (a + b).abs() < 1e9 * CIVIL_DAY_SECONDS => (a + b) / CIVIL_DAY_SECONDS,
        _ => start + days,
    }
}

/// Subtract two civil date numbers without letting cancellation at large
/// day offsets perturb whole seconds. Only use integer ticks when each
/// endpoint round-trips to exactly the same serial. Keep subsecond intervals
/// and NaT propagation on the original floating-point path.
pub fn elapsed_civil_days(end: f64, start: f64) -> f64 {
    match whole_seconds(end).zip(whole_seconds(start)) {
        Some((a, b)) => (a - b) / CIVIL_DAY_SECONDS,
        None => end - start,
    }
}

/// Reject zone labels and absolute timestamps before handing out civil serials.
pub fn civil_serial(object: &ObjectInstance) -> Result<Option<&Value>, &'static str> {
    if ZonedArray::from_object(object)?.is_some() {
        return Err("this operation does not yet support zoned datetime");
    }
    Ok(object.property(SERIAL))
}

/// Exact signed POSIX seconds with the nonnegative subsecond component.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct PosixInstant {
    seconds: i64,
    nanos: u32,
}

impl PosixInstant {
    pub fn new(seconds: i64, nanos: u32) -> Option<Self> {
        (nanos < NANOS_PER_SECOND).then_some(Self { seconds, nanos })
    }

    pub fn storage(value: Option<Self>) -> (i64, u32) {
        value.map_or((0, NANOS_PER_SECOND), |value| (value.seconds, value.nanos))
    }

    pub fn parts(self) -> (i64, u32) {
        (self.seconds, self.nanos)
    }
}

/// Parse only the zones whose offsets are independent of rules or the host.
pub fn fixed_offset_seconds(zone: &str) -> Option<i32> {
    if zone == "UTC" {
        return Some(0);
    }
    let [sign @ (b'+' | b'-'), h1, h2, b':', m1, m2] = *zone.as_bytes() else {
        return None;
    };
    if ![h1, h2, m1, m2].into_iter().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let pair = |a, b| i32::from(a - b'0') * 10 + i32::from(b - b'0');
    let (hours, minutes) = (pair(h1, h2), pair(m1, m2));
    if hours >= 24 || minutes >= 60 {
        return None;
    }
    let magnitude = hours * 3600 + minutes * 60;
    Some(if sign == b'-' { -magnitude } else { magnitude })
}

/// A time zone backed by either a checked offset or a pinned IANA identity.
#[derive(Clone, Copy)]
pub struct DatetimeZone<'a>(ZoneKind<'a>);

#[derive(Clone, Copy)]
enum ZoneKind<'a> {
    Fixed { label: &'a str, seconds: i32 },
    Iana(IanaTimeZone),
}

impl<'a> DatetimeZone<'a> {
    pub const MAX_LABEL_LEN: usize = IanaTimeZone::MAX_NAME_LEN;

    pub fn parse(zone: &'a str) -> Option<Self> {
        if let Some(seconds) = fixed_offset_seconds(zone) {
            return Some(Self(ZoneKind::Fixed {
                label: zone,
                seconds,
            }));
        }
        IanaTimeZone::find(zone).map(|zone| Self(ZoneKind::Iana(zone)))
    }

    pub fn label(self) -> &'a str {
        match self.0 {
            ZoneKind::Fixed { label, .. } => label,
            ZoneKind::Iana(zone) => zone.name(),
        }
    }

    pub fn fixed_offset(self) -> Option<i32> {
        match self.0 {
            ZoneKind::Fixed { seconds, .. } => Some(seconds),
            ZoneKind::Iana(_) => None,
        }
    }

    pub fn iana(self) -> Option<IanaTimeZone> {
        match self.0 {
            ZoneKind::Fixed { .. } => None,
            ZoneKind::Iana(zone) => Some(zone),
        }
    }
}

#[derive(Clone, Copy)]
pub struct ZonedArray<'a> {
    seconds: InstantField<'a>,
    nanos: InstantField<'a>,
    zone: DatetimeZone<'a>,
}

impl<'a> ZonedArray<'a> {
    /// Borrow the canonical pair; a zone label on a civil serial never
    /// supplies instant authority, even when both labels are identical.
    pub fn from_object(object: &'a ObjectInstance) -> Result<Option<Self>, &'static str> {
        if !object.is_class(DATETIME) {
            return Ok(None);
        }
        let (seconds, nanos) = (object.property(SECONDS), object.property(NANOS));
        let zone = object.property(ZONE);
        if seconds.is_none() && nanos.is_none() && zone.is_none_or(empty_zone) {
            return Ok(None);
        }
        let (Some(seconds), Some(nanos)) = (seconds, nanos) else {
            return Err("zoned datetime requires an absolute-instant component");
        };
        let Some(Value::String(zone)) = zone else {
            return Err("zoned datetime requires a valid TimeZone");
        };
        let zone = zone
            .as_str()
            .ok_or("zoned datetime requires a valid TimeZone")?;
        if object.property(SERIAL).is_some() {
            return Err("zoned datetime has inconsistent absolute-instant storage");
        }
        Self::from_fields(seconds, nanos, zone).map(Some)
    }

    /// Validate candidate planes before assigning a datetime class identity.
    pub fn from_fields(
        seconds: &'a Value,
        nanos: &'a Value,
        zone: &'a str,
    ) -> Result<Self, &'static str> {
        let zone = DatetimeZone::parse(zone).ok_or("zoned datetime requires a valid TimeZone")?;
        let seconds = InstantField::new(seconds, NumericDType::I64)?;
        let nanos = InstantField::new(nanos, NumericDType::U32)?;
        if seconds.shape() != nanos.shape() || seconds.len() != nanos.len() {
            return Err("zoned datetime has inconsistent absolute-instant storage");
        }
        Ok(Self {
            seconds,
            nanos,
            zone,
        })
    }

    pub fn shape(self) -> &'a [usize] {
        self.seconds.shape()
    }

    pub fn len(self) -> usize {
        self.seconds.len()
    }

    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    pub fn zone(self) -> &'a str {
        self.zone.label()
    }

    pub fn time_zone(self) -> DatetimeZone<'a> {
        self.zone
    }

    pub fn at(self, index: usize) -> Result<Option<PosixInstant>, &'static str> {
        match (self.seconds.at(index), self.nanos.at(index)) {
            (Some(NumericScalar::I64(0)), Some(NumericScalar::U32(NANOS_PER_SECOND))) => Ok(None),
            (Some(NumericScalar::I64(seconds)), Some(NumericScalar::U32(nanos))) => {
                PosixInstant::new(seconds, nanos)
                    .map(Some)
                    .ok_or("invalid datetime nanoseconds")
            }
            _ => Err("invalid datetime instant index or storage"),
        }
    }
}

#[derive(Clone, Copy)]
enum InstantField<'a> {
    Scalar(NumericScalar),
    Tensor(&'a Tensor),
}

impl<'a> InstantField<'a> {
    fn new(value: &'a Value, dtype: NumericDType) -> Result<Self, &'static str> {
        match value {
            // MAT stores rank-two integer scalars without a tensor header.
            Value::Int(value @ (IntValue::I64(_) | IntValue::U32(_))) => {
                let value = NumericScalar::from(value.clone());
                if value.numeric_dtype() == dtype {
                    Ok(Self::Scalar(value))
                } else {
                    Err("invalid datetime instant scalar class")
                }
            }
            Value::Tensor(tensor) if tensor.numeric_dtype() == dtype => Ok(Self::Tensor(tensor)),
            _ => Err("invalid datetime instant storage class"),
        }
    }

    fn shape(self) -> &'a [usize] {
        match self {
            Self::Scalar(_) => &[1, 1],
            Self::Tensor(tensor) => tensor.shape(),
        }
    }

    fn len(self) -> usize {
        match self {
            Self::Scalar(_) => 1,
            Self::Tensor(tensor) => tensor.len(),
        }
    }

    fn at(self, index: usize) -> Option<NumericScalar> {
        match self {
            Self::Scalar(value) => (index == 0).then_some(value),
            Self::Tensor(tensor) => tensor.numeric_value_at(index),
        }
    }
}

/// Validate the legacy civil representation of an explicitly empty TimeZone.
pub fn empty_zone(value: &Value) -> bool {
    match value {
        Value::String(text) => text.as_str() == Some(""),
        Value::StringArray(array) => {
            array.validate_layout().is_ok()
                && array.data().len() == 1
                && array.data()[0].as_str() == Some("")
        }
        Value::CharArray(array) => {
            array.validate_layout().is_ok()
                && array.data().is_empty()
                && array.rows <= 1
                && array.shape().iter().skip(2).all(|&extent| extent == 1)
        }
        _ => false,
    }
}

/// Builds both backing arrays together so a selected instant can never split
/// its whole and fractional parts across different values.
pub struct ZonedArrayAllocation(Fields);

enum Fields {
    Ordinary {
        seconds: Vec<i64>,
        nanos: Vec<u32>,
    },
    Exact {
        seconds: ExactHostTensorAllocation,
        nanos: ExactHostTensorAllocation,
    },
}

impl ZonedArrayAllocation {
    pub fn new(len: usize) -> Self {
        Self(Fields::Ordinary {
            seconds: vec![0; len],
            nanos: vec![0; len],
        })
    }

    pub fn exact(
        shape: &[usize],
        permit: &dyn ExactHostAllocationPermit,
    ) -> Result<Self, ExactHostNumericAllocationError> {
        Ok(Self(Fields::Exact {
            seconds: ExactHostTensorAllocation::new(NumericDType::I64, shape, permit)?,
            nanos: ExactHostTensorAllocation::new(NumericDType::U32, shape, permit)?,
        }))
    }

    pub fn set(&mut self, index: usize, instant: Option<PosixInstant>) {
        let (s, ns) = PosixInstant::storage(instant);
        match &mut self.0 {
            Fields::Ordinary { seconds, nanos } => {
                seconds[index] = s;
                nanos[index] = ns;
            }
            Fields::Exact { seconds, nanos } => {
                seconds.as_i64_slice_mut().expect("seconds dtype")[index] = s;
                nanos.as_u32_slice_mut().expect("nanoseconds dtype")[index] = ns;
            }
        }
    }

    pub fn finish(self, shape: &[usize]) -> Result<[(&'static str, Value); 2], String> {
        let (seconds, nanos) = match self.0 {
            Fields::Ordinary { seconds, nanos } => (
                Tensor::new_integer(IntegerStorage::I64(seconds), shape.to_vec())?,
                Tensor::new_integer(IntegerStorage::U32(nanos), shape.to_vec())?,
            ),
            Fields::Exact { seconds, nanos } => (
                seconds.into_tensor().map_err(|cause| cause.to_string())?,
                nanos.into_tensor().map_err(|cause| cause.to_string())?,
            ),
        };
        Ok([
            (SECONDS, Value::Tensor(seconds)),
            (NANOS, Value::Tensor(nanos)),
        ])
    }
}
