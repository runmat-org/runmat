//! Fixed intervals on the unzoned civil clock.

use super::{invalid_component, BuiltinResult, Observation};
use crate::builtins::datetime::datenum_from_naive;
use chrono::{DateTime, NaiveDateTime};

#[derive(Clone, Copy)]
pub(in super::super) enum Unit {
    Second,
    Minute,
    Hour,
    Day,
}

impl Unit {
    pub(super) fn from_name(name: &str) -> Option<Self> {
        match name {
            "second" => Some(Self::Second),
            "minute" => Some(Self::Minute),
            "hour" => Some(Self::Hour),
            "day" => Some(Self::Day),
            _ => None,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Second => "second",
            Self::Minute => "minute",
            Self::Hour => "hour",
            Self::Day => "day",
        }
    }

    fn seconds(self) -> i64 {
        match self {
            Self::Second => 1,
            Self::Minute => 60,
            Self::Hour => 3600,
            Self::Day => 86400,
        }
    }

    pub(super) fn locate(self, serial: f64, civil: NaiveDateTime) -> BuiltinResult<Observation> {
        let mut period = civil.and_utc().timestamp().div_euclid(self.seconds());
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

    pub(super) fn label(self, period: i64) -> BuiltinResult<String> {
        let start = self.start(period)?;
        let format = match self {
            Self::Day => "%d-%b-%Y",
            _ => "%d-%b-%Y %H:%M:%S",
        };
        Ok(start.format(format).to_string())
    }

    fn start(self, period: i64) -> BuiltinResult<NaiveDateTime> {
        let seconds = period * self.seconds();
        DateTime::from_timestamp(seconds, 0)
            .map(|date| date.naive_utc())
            .ok_or_else(invalid_component)
    }
}
