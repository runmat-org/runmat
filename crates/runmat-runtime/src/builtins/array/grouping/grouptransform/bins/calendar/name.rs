//! Calendar name bins use civil time and the existing categorical constructor.

use super::super::super::builtin;
use super::{datetime_object, invalid, invalid_component, regular};
use super::{BuiltinResult, RootedValue, RuntimeContext};
use crate::context::ZonedCivilCalendar;
use runmat_value::{zoned_datetime::ZonedArray, StringArray, StringElement, Value};

pub(in super::super) enum Name {
    Day,
    Month,
}

impl Name {
    pub(in super::super) fn from_name(name: &str) -> Option<Self> {
        match name {
            "dayname" => Some(Self::Day),
            "monthname" => Some(Self::Month),
            _ => None,
        }
    }

    pub(in super::super) async fn project(
        self,
        runtime: Option<&RuntimeContext>,
        value: &Value,
        name: &str,
    ) -> BuiltinResult<RootedValue> {
        let object = datetime_object(value, name)?;
        if let Some(values) = ZonedArray::from_object(object).map_err(invalid)? {
            crate::context::host_allocation::require_unbounded_workspace(
                runtime,
                "grouptransform",
                "calendar names need an unrestricted workspace",
            )?;
            let calendar = ZonedCivilCalendar::capture(values.time_zone(), runtime)?;
            let format = match self {
                Self::Day => "%A",
                Self::Month => "%B",
            };
            let names = regular::observe_indices(runtime, values.len(), |index| {
                let Some(instant) = values.at(index).map_err(invalid)? else {
                    return Ok(StringElement::Missing);
                };
                let local = calendar.at(instant).ok_or_else(invalid_component)?;
                Ok(StringElement::text(local.format(format).to_string()))
            })
            .await?;
            let names = StringArray::from_elements_unbounded(names, values.shape().to_vec())
                .map_err(invalid)?;
            return builtin(runtime, "categorical", vec![Value::StringArray(names)]).await;
        }
        let component = match self {
            Self::Day => "day",
            Self::Month => "month",
        };
        let names = builtin(
            runtime,
            component,
            vec![value.clone(), Value::string("name")],
        )
        .await?;
        builtin(runtime, "categorical", vec![names.value().clone()]).await
    }
}
