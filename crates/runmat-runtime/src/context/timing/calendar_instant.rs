//! Absolute calendar identity, deliberately separate from elapsed durations.
use chrono::{DateTime, FixedOffset, NaiveDateTime, Timelike, Utc};
use runmat_value::zoned_datetime::{DatetimeZone, PosixInstant};
use std::time::Duration;

/// Signed Unix seconds plus Chrono's validated leap-second representation.
/// This is a calendar instant, not a monotonic interval or a sleep duration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RuntimeCalendarInstant(DateTime<Utc>);

impl RuntimeCalendarInstant {
    pub fn from_unix_timestamp(seconds: i64, nanosecond: u32) -> Option<Self> {
        DateTime::from_timestamp(seconds, nanosecond).map(Self)
    }

    /// The fixed-offset datetime class can move an instant across zones, so
    /// each admitted POSIX timestamp must be representable in every fixed zone.
    fn from_posix_instant(value: PosixInstant) -> Option<Self> {
        let (seconds, nanos) = value.parts();
        let instant = Self::from_unix_timestamp(seconds, nanos)?;
        let margin = runmat_value::zoned_datetime::MAX_FIXED_OFFSET_SECONDS;
        instant.at_fixed_offset(-margin)?;
        instant.at_fixed_offset(margin)?;
        Some(instant)
    }

    /// Named zones also have to fit the shared Jiff calendar's civil range.
    /// No TZif parsing or host clock access is needed to check this bound.
    pub(crate) fn from_zoned_posix_instant(
        value: PosixInstant,
        zone: DatetimeZone<'_>,
    ) -> Option<Self> {
        let instant = Self::from_posix_instant(value)?;
        if zone.iana().is_some() {
            instant.as_jiff_timestamp()?;
        }
        Some(instant)
    }

    pub(super) fn as_jiff_timestamp(self) -> Option<jiff::Timestamp> {
        use jiff::Timestamp;
        let seconds = self.unix_seconds();
        if !(Timestamp::MIN.as_second()..=Timestamp::MAX.as_second()).contains(&seconds) {
            return None;
        }
        Timestamp::new(seconds, (self.nanosecond() % 1_000_000_000) as i32).ok()
    }

    pub fn from_epoch_duration(epoch: Duration) -> Option<Self> {
        Self::from_unix_timestamp(i64::try_from(epoch.as_secs()).ok()?, epoch.subsec_nanos())
    }

    pub fn from_naive_utc(utc: NaiveDateTime) -> Self {
        Self(utc.and_utc())
    }

    /// Scheduling's nonnegative epoch domain cannot encode a leap second.
    pub fn to_epoch_duration(self) -> Option<Duration> {
        if self.nanosecond() >= 1_000_000_000 {
            return None;
        }
        Some(Duration::new(
            u64::try_from(self.unix_seconds()).ok()?,
            self.nanosecond(),
        ))
    }

    pub fn unix_seconds(self) -> i64 {
        self.0.timestamp()
    }
    pub fn nanosecond(self) -> u32 {
        self.0.nanosecond()
    }

    pub fn at_fixed_offset(self, seconds: i32) -> Option<NaiveDateTime> {
        self.0
            .naive_utc()
            .checked_add_offset(FixedOffset::east_opt(seconds)?)
    }

    pub(super) fn display_at_offset(self, seconds: i32) -> Option<DateTime<FixedOffset>> {
        let offset = FixedOffset::east_opt(seconds)?;
        self.0.naive_utc().checked_add_offset(offset)?;
        Some(self.0.with_timezone(&offset))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calendar_identity_does_not_normalize_signed_or_leap_instants_into_durations() {
        assert!(RuntimeCalendarInstant::from_unix_timestamp(-1, 0)
            .unwrap()
            .to_epoch_duration()
            .is_none());
        let leap =
            RuntimeCalendarInstant::from_unix_timestamp(1_483_228_799, 1_500_000_000).unwrap();
        assert_eq!(leap.nanosecond(), 1_500_000_000);
        assert!(leap.to_epoch_duration().is_none());
        assert!(RuntimeCalendarInstant::from_unix_timestamp(0, 1_500_000_000).is_none());
        use runmat_value::zoned_datetime::PosixInstant;
        for bound in [NaiveDateTime::MIN, NaiveDateTime::MAX] {
            let bound = bound.and_utc();
            let instant =
                PosixInstant::new(bound.timestamp(), bound.timestamp_subsec_nanos()).unwrap();
            assert!(RuntimeCalendarInstant::from_unix_timestamp(
                bound.timestamp(),
                bound.timestamp_subsec_nanos()
            )
            .is_some());
            assert!(RuntimeCalendarInstant::from_posix_instant(instant).is_none());
        }
        assert!(
            RuntimeCalendarInstant::from_posix_instant(PosixInstant::new(0, 0).unwrap()).is_some()
        );
    }
}
