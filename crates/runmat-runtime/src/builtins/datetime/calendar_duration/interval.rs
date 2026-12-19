//! A calendar shift moves the local clock first and adds elapsed time last.
//! Older values have only month and day fields and use the default method.
use super::*;
use runmat_builtins::{CALENDAR_METHOD_PROPERTY as METHOD, CALENDAR_SECONDS_PROPERTY as SECONDS};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Arithmetic {
    #[default]
    Default,
    EndMonth,
    EndQuarter,
}
impl Arithmetic {
    pub(crate) fn parse(text: &str) -> BuiltinResult<Self> {
        match text.to_ascii_lowercase().as_str() {
            "default" => Ok(Self::Default),
            "endofmonth" => Ok(Self::EndMonth),
            "endofquarter" => Ok(Self::EndQuarter),
            _ => Err(datetime_argument_error(
                "invalid calendar arithmetic method",
            )),
        }
    }
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::EndMonth => "endofmonth",
            Self::EndQuarter => "endofquarter",
        }
    }
    pub(crate) fn shift(
        self,
        value: NaiveDateTime,
        months: i64,
    ) -> BuiltinResult<NaiveDateTime> {
        let shifted = add_months_clamped(value, months)?;
        if self == Self::Default
            || months == 0
            || (self == Self::EndQuarter && value.month() % 3 != 0)
            || value.day() != days_in_month(value.year(), value.month())?
        {
            return Ok(shifted);
        }
        shifted
            .with_day(days_in_month(shifted.year(), shifted.month())?)
            .ok_or_else(|| datetime_error("calendar end outside the supported range"))
    }
}

pub(crate) struct Interval {
    pub(crate) months: Tensor,
    pub(crate) days: Tensor,
    pub(crate) seconds: Option<Tensor>,
    pub(crate) method: Arithmetic,
}
impl Interval {
    pub(crate) fn read(value: &Value) -> BuiltinResult<Self> {
        let (months, days) = calendar_duration_tensors_from_value(value)?;
        let Value::Object(o) = value else {
            return Err(datetime_error("expected calendarDuration"));
        };
        let seconds = o
            .property(SECONDS)
            .map(|_| calendar_duration_tensor_for_object(o, SECONDS))
            .transpose()?;
        let method = o
            .property(METHOD)
            .map(|v| Arithmetic::parse(&scalar_text(v, METHOD)?))
            .transpose()?
            .unwrap_or_default();
        let interval = Self {
            months,
            days,
            seconds,
            method,
        };
        interval.validate()?;
        Ok(interval)
    }
    fn validate(&self) -> BuiltinResult<()> {
        if self.months.shape() != self.days.shape()
            || self
                .seconds
                .as_ref()
                .is_some_and(|s| s.shape() != self.days.shape())
        {
            return Err(datetime_error("calendarDuration: component sizes differ"));
        }
        Ok(())
    }
    pub(crate) fn from_parts(
        months: Vec<f64>,
        days: Vec<f64>,
        seconds: Vec<f64>,
        shape: Vec<usize>,
        method: Arithmetic,
    ) -> BuiltinResult<Self> {
        let make = |v| Tensor::new(v, shape.clone()).map_err(datetime_error);
        let seconds = if seconds.iter().any(|s| *s != 0.) {
            Some(make(seconds)?)
        } else {
            None
        };
        Ok(Self {
            months: make(months)?,
            days: make(days)?,
            seconds,
            method,
        })
    }
    pub(crate) fn elapsed(&self, index: usize) -> f64 {
        self.seconds
            .as_ref()
            .map_or(0., |s| tensor::tensor_value_f64(s, index))
    }
    pub(crate) fn serial_days(&self) -> BuiltinResult<Tensor> {
        let Some(seconds) = &self.seconds else {
            return Ok(self.days.clone());
        };
        let days = tensor::tensor_values_f64_cow(&self.days);
        let seconds = tensor::tensor_values_f64_cow(seconds);
        Tensor::new(
            days.iter()
                .zip(seconds.iter())
                .map(|(d, s)| d + s / SECONDS_PER_DAY)
                .collect(),
            self.days.shape().to_vec(),
        )
        .map_err(datetime_error)
    }
    pub(crate) fn publish(
        self,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> BuiltinResult<Value> {
        self.validate()?;
        let mut fields = vec![
            (CALENDAR_MONTHS_FIELD, Value::Tensor(self.months)),
            (CALENDAR_DAYS_FIELD, Value::Tensor(self.days)),
        ];
        if let Some(seconds) = self.seconds {
            fields.push((SECONDS, Value::Tensor(seconds)));
        }
        if self.method != Arithmetic::Default {
            fields.push((METHOD, Value::string(self.method.name())));
        }
        let object = crate::execution::object::construct_object_from_borrowed_fields(
            runtime,
            CALENDAR_DURATION_CLASS.display_name(),
            fields.iter().map(|(name, value)| (*name, value)),
        )?;
        Ok(object.into_value_and_lease().0)
    }
}
