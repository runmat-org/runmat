//! Fixed intervals on the unzoned civil clock.

use super::{invalid_component, BuiltinResult, Observation};
use crate::builtins::datetime::datenum_from_naive;
use chrono::{DateTime, Duration, NaiveDateTime};

const SECONDS_PER_DAY: i64 = 86_400;

#[derive(Clone, Copy)]
pub(in super::super) enum Unit {
    Second,
    Minute,
    Hour,
    Day,
    Week,
}

impl Unit {
    pub(super) fn from_name(name: &str) -> Option<Self> {
        match name {
            "second" => Some(Self::Second),
            "minute" => Some(Self::Minute),
            "hour" => Some(Self::Hour),
            "day" => Some(Self::Day),
            "week" => Some(Self::Week),
            _ => None,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Second => "second",
            Self::Minute => "minute",
            Self::Hour => "hour",
            Self::Day => "day",
            Self::Week => "week",
        }
    }

    pub(super) fn seconds(self) -> i64 {
        match self {
            Self::Second => 1,
            Self::Minute => 60,
            Self::Hour => 3600,
            Self::Day => SECONDS_PER_DAY,
            Self::Week => 7 * SECONDS_PER_DAY,
        }
    }

    fn anchor(self) -> i64 {
        // Sunday, 4 January 1970, on the unzoned civil timeline.
        if matches!(self, Self::Week) {
            3 * SECONDS_PER_DAY
        } else {
            0
        }
    }

    pub(super) fn locate(self, serial: f64, civil: NaiveDateTime) -> BuiltinResult<Observation> {
        let mut period = self.period(civil);
        let mut opening = datenum_from_naive(self.start(period)?);
        // Converting a civil serial back to a timestamp can round an exact
        // input edge to just before that edge. Compare against the same
        // stored representation the datetime constructor uses.
        if serial < opening {
            period -= 1;
            opening = datenum_from_naive(self.start(period)?);
        } else if let Ok(next) = self.start(period + 1) {
            let next = datenum_from_naive(next);
            if serial >= next {
                period += 1;
                opening = next;
            }
        }
        Ok(Observation {
            period,
            opening_edge: serial == opening,
        })
    }

    pub(super) fn label(
        self,
        period: i64,
        first: i64,
        include_right: bool,
    ) -> BuiltinResult<String> {
        let start = self.start(period)?;
        if matches!(self, Self::Week) {
            let last_day = start
                .checked_add_signed(Duration::days(6))
                .ok_or_else(invalid_component)?;
            let opening = if include_right && period != first {
                '('
            } else {
                '['
            };
            let closing = if include_right { ']' } else { ')' };
            return Ok(format!(
                "{opening}{}, {}{closing}",
                start.format("%d-%b-%Y"),
                last_day.format("%d-%b-%Y")
            ));
        }
        let format = match self {
            Self::Day => "%d-%b-%Y",
            _ => "%d-%b-%Y %H:%M:%S",
        };
        Ok(start.format(format).to_string())
    }

    pub(super) fn period(self, civil: NaiveDateTime) -> i64 {
        (civil.and_utc().timestamp() - self.anchor()).div_euclid(self.seconds())
    }

    pub(super) fn start(self, period: i64) -> BuiltinResult<NaiveDateTime> {
        let seconds = period * self.seconds() + self.anchor();
        DateTime::from_timestamp(seconds, 0)
            .map(|date| date.naive_utc())
            .ok_or_else(invalid_component)
    }
}
