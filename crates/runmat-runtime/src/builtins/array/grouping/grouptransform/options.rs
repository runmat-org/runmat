use super::{invalid, BuiltinResult, Method, Value};
use crate::call::FunctionArgumentView;
use std::borrow::Cow;

pub(super) struct Controls<'a> {
    pub(super) method: &'a Value,
    pub(super) bins: Option<&'a Value>,
    pub(super) data: Option<&'a Value>,
    pub(super) replace: bool,
    pub(super) include_right: bool,
}

pub(super) fn text(value: &Value) -> Option<Cow<'_, str>> {
    match value {
        Value::String(value) => value.as_str().map(Cow::Borrowed),
        Value::StringArray(value) if value.data().len() == 1 => {
            value.data()[0].as_str().map(Cow::Borrowed)
        }
        Value::CharArray(value) if value.rows == 1 => {
            runmat_value::decode_utf16_code_units(value.data())
                .ok()
                .map(Cow::Owned)
        }
        _ => None,
    }
}

fn option_name(value: &Value) -> bool {
    text(value).is_some_and(|name| {
        name.eq_ignore_ascii_case("ReplaceValues") || name.eq_ignore_ascii_case("IncludedEdge")
    })
}

impl<'a> Controls<'a> {
    pub(super) fn parse(values: FunctionArgumentView<'a>, table: bool) -> BuiltinResult<Self> {
        let first = values
            .first()
            .ok_or_else(|| invalid("grouptransform: a transformation method is required"))?;
        let mut current = 1;
        let (method, bins) = if Method::is_control(first) {
            (first, None)
        } else if let Some(second) = values
            .get(current)
            .filter(|value| Method::is_control(value))
        {
            current += 1;
            (second, Some(first))
        } else {
            return Err(invalid(
                "grouptransform: use a named transformation or a function handle",
            ));
        };
        if table && bins.is_some() {
            return Err(invalid("grouptransform: table binning is not supported"));
        }
        let data = if table {
            values
                .get(current)
                .filter(|value| !option_name(value))
                .inspect(|_| current += 1)
        } else {
            None
        };
        let mut replace = None;
        let mut include_right = None;
        while current < values.len() {
            let name = text(&values[current])
                .ok_or_else(|| invalid("grouptransform: expected an option name"))?;
            let option = values
                .get(current + 1)
                .ok_or_else(|| invalid("grouptransform: incomplete name-value pair"))?;
            if name.eq_ignore_ascii_case("ReplaceValues") && replace.is_none() {
                replace = Some(match option {
                    Value::Bool(value) => *value,
                    Value::LogicalArray(value) if value.data.len() == 1 => value.data[0] != 0,
                    Value::Num(value) if *value == 0.0 || *value == 1.0 => *value == 1.0,
                    Value::Int(value) if value.try_to_u64().is_some_and(|value| value <= 1) => {
                        value.try_to_u64() == Some(1)
                    }
                    _ => {
                        return Err(invalid(
                            "grouptransform: ReplaceValues must be logical or numeric 0 or 1",
                        ))
                    }
                });
            } else if name.eq_ignore_ascii_case("IncludedEdge") && include_right.is_none() {
                if bins.is_none() {
                    return Err(invalid("grouptransform: IncludedEdge requires groupbins"));
                }
                include_right = Some(match text(option).as_deref() {
                    Some(value) if value.eq_ignore_ascii_case("right") => true,
                    Some(value) if value.eq_ignore_ascii_case("left") => false,
                    _ => {
                        return Err(invalid(
                            "grouptransform: IncludedEdge must be 'left' or 'right'",
                        ))
                    }
                });
            } else {
                return Err(invalid(format!(
                    "grouptransform: unexpected or duplicate option '{name}'"
                )));
            }
            current += 2;
        }
        Ok(Self {
            method,
            bins,
            data,
            replace: replace.unwrap_or(true),
            include_right: include_right.unwrap_or(false),
        })
    }
}
