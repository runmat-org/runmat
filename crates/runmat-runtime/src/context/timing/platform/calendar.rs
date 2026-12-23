use super::super::RuntimeCalendarInstant;
use crate::context::{
    host_allocation::{host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError},
    RuntimeContext,
};
use crate::BuiltinResult;
use chrono::{DateTime, Datelike, FixedOffset, NaiveDate, NaiveDateTime, Timelike};
#[cfg(test)]
use jiff::Timestamp;
use jiff::{
    civil,
    tz::{AmbiguousOffset, TimeZone},
};
use runmat_value::zoned_datetime::{DatetimeZone, PosixInstant};
#[cfg(test)]
use std::time::Duration;

/// One immutable set of calendar rules. A timing service captures the host's
/// rules once; an explicit datetime uses its own pinned rules.
pub(crate) struct CapturedCalendar {
    zone: TimeZone,
}

/// A datetime value supplies the zone, independent of the host clock.
pub(crate) enum ZonedCivilCalendar {
    Fixed(i32),
    Named(CapturedCalendar),
}

impl ZonedCivilCalendar {
    pub(crate) fn capture(
        zone: DatetimeZone<'_>,
        runtime: Option<&RuntimeContext>,
    ) -> BuiltinResult<Self> {
        if let Some(offset) = zone.fixed_offset() {
            return Ok(Self::Fixed(offset));
        }
        let named = zone.iana().ok_or_else(|| {
            crate::build_runtime_error("datetime: missing time-zone rules")
                .with_identifier("RunMat:datetime:InvalidZoneRules")
                .build()
        })?;
        if let Some(runtime) = runtime {
            CapturedHostAllocation::capture(runtime).map_err(|cause: HostAllocationError| {
                host_allocation_runtime_error(
                    Some(runtime),
                    "RunMat:datetime:ZoneDisplayAllocation",
                    "datetime: named time-zone read lost its execution authority",
                    cause,
                )
            })?;
        }
        Ok(Self::Named(CapturedCalendar {
            zone: named.rules().clone(),
        }))
    }

    pub(crate) fn at(&self, value: PosixInstant) -> Option<DateTime<FixedOffset>> {
        let (seconds, nanos) = value.parts();
        let instant = RuntimeCalendarInstant::from_unix_timestamp(seconds, nanos)?;
        let offset = match self {
            Self::Fixed(offset) => *offset,
            Self::Named(rules) => rules.offset_at_instant(instant)?,
        };
        instant.display_at_offset(offset)
    }

    /// The first instant at the civil date boundary. If midnight falls inside
    /// a gap, the boundary is the transition itself, even for a skipped date.
    pub(crate) fn date_boundary(&self, date: NaiveDate) -> Option<PosixInstant> {
        match self {
            Self::Fixed(offset) => {
                let seconds = date.and_hms_opt(0, 0, 0)?.and_utc().timestamp();
                PosixInstant::new(seconds.checked_sub(i64::from(*offset))?, 0)
            }
            Self::Named(rules) => rules.date_boundary(date),
        }
    }

    /// The instant of a wall-clock time in this zone. A clock time inside a
    /// gap moves forward by the gap length (2:30 becomes 3:30 when clocks
    /// spring forward at 2:00); one inside a fold takes the earlier instant.
    pub(crate) fn resolve_local(&self, local: NaiveDateTime) -> Option<PosixInstant> {
        let nanos = local.nanosecond();
        if nanos >= 1_000_000_000 {
            return None;
        }
        match self {
            Self::Fixed(offset) => PosixInstant::new(
                local
                    .and_utc()
                    .timestamp()
                    .checked_sub(i64::from(*offset))?,
                nanos,
            ),
            Self::Named(rules) => {
                let civil = civil::DateTime::new(
                    i16::try_from(local.year()).ok()?,
                    i8::try_from(local.month()).ok()?,
                    i8::try_from(local.day()).ok()?,
                    i8::try_from(local.hour()).ok()?,
                    i8::try_from(local.minute()).ok()?,
                    i8::try_from(local.second()).ok()?,
                    i32::try_from(nanos).ok()?,
                )
                .ok()?;
                let timestamp = rules.zone.to_ambiguous_timestamp(civil).compatible().ok()?;
                let total = timestamp.as_nanosecond();
                PosixInstant::new(
                    i64::try_from(total.div_euclid(1_000_000_000)).ok()?,
                    u32::try_from(total.rem_euclid(1_000_000_000)).ok()?,
                )
            }
        }
    }
}

impl CapturedCalendar {
    pub(super) fn for_system() -> Option<Self> {
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        {
            let zone = runmat_time::IanaTimeZone::browser_default()?;
            Some(Self {
                zone: zone.rules().clone(),
            })
        }
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        {
            TimeZone::try_system().ok().map(|zone| Self { zone })
        }
    }

    fn date_boundary(&self, date: NaiveDate) -> Option<PosixInstant> {
        let midnight = civil::Date::new(
            date.year().try_into().ok()?,
            date.month().try_into().ok()?,
            date.day().try_into().ok()?,
        )
        .ok()?
        .at(0, 0, 0, 0);
        let boundary = self.zone.to_ambiguous_timestamp(midnight);
        let earliest = boundary.earlier().ok()?;
        let timestamp = if matches!(boundary.offset(), AmbiguousOffset::Gap { .. }) {
            let latest = boundary.later().ok()?;
            let transition = self.zone.following(earliest).next()?.timestamp();
            if transition > latest {
                return None;
            }
            transition
        } else {
            // In a fold, the first occurrence opens the new period.
            earliest
        };
        // A midnight or transition in these rules is at a whole second.
        PosixInstant::new(timestamp.as_second(), 0)
    }

    pub(super) fn local_to_instant(&self, local: NaiveDateTime) -> Option<RuntimeCalendarInstant> {
        // Resolve the offset using the ordinary second. Reapply it with
        // Chrono's leap-preserving offset operation, never Duration::new.
        let leap_nanos = local.nanosecond();
        let local = civil::DateTime::new(
            i16::try_from(local.year()).ok()?,
            i8::try_from(local.month()).ok()?,
            i8::try_from(local.day()).ok()?,
            i8::try_from(local.hour()).ok()?,
            i8::try_from(local.minute()).ok()?,
            i8::try_from(local.second()).ok()?,
            i32::try_from(leap_nanos % 1_000_000_000).ok()?,
        )
        .ok()?;
        let timestamp = self.zone.to_ambiguous_timestamp(local).unambiguous().ok()?;
        // Jiff's whole-second accessor truncates toward zero. Chrono pairs
        // floor epoch seconds with positive subsecond (or leap) nanoseconds.
        let seconds = i64::try_from(timestamp.as_nanosecond().div_euclid(1_000_000_000)).ok()?;
        RuntimeCalendarInstant::from_unix_timestamp(seconds, leap_nanos)
    }

    pub(super) fn local_at_instant(
        &self,
        instant: RuntimeCalendarInstant,
    ) -> Option<NaiveDateTime> {
        instant.at_fixed_offset(self.offset_at_instant(instant)?)
    }

    pub(crate) fn offset_at_instant(&self, instant: RuntimeCalendarInstant) -> Option<i32> {
        Some(self.zone.to_offset(instant.as_jiff_timestamp()?).seconds())
    }
}

#[cfg(test)]
mod tests;
