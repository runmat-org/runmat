//! Pad canonical categorical codes while retaining their existing dictionary.
use super::*;
use crate::execution::RootedValue;
use runmat_value::{ObjectInstance, StringArray};

fn dictionary(object: &ObjectInstance) -> BuiltinResult<&StringArray> {
    match object.property("Categories") {
        Some(Value::StringArray(value)) => Ok(value),
        _ => Err(invalid("categorical dictionary is missing")),
    }
}
fn text_equals(value: &Value, text: &str) -> BuiltinResult<bool> {
    match value {
        Value::String(value) => Ok(value.as_str() == Some(text)),
        Value::StringArray(value) if value.data().len() == 1 => {
            Ok(value.data()[0].as_str() == Some(text))
        }
        Value::CharArray(value)
            if value.rows <= 1 && value.shape().iter().skip(2).all(|&n| n == 1) =>
        {
            Ok(value
                .data()
                .iter()
                .map(|unit| unit.raw())
                .eq(text.encode_utf16()))
        }
        _ => Err(invalid("categorical text FillValue must be scalar text")),
    }
}
pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    target: &Value,
    options: controls::Options<'_>,
) -> BuiltinResult<RootedValue> {
    let owner = HostAllocationReceipt::capture_owner(runtime)
        .map_err(|cause| allocation(runtime, cause))?;
    let authority = || match &owner {
        Some(owner) => owner
            .check(runtime.expect("owner has runtime"))
            .map_err(|cause| allocation(runtime, cause)),
        None => check(runtime, None),
    };
    authority()?;
    let source = RootedValue::in_optional_context(value.clone(), runtime)?;
    let fill = options
        .fill
        .map(|value| RootedValue::in_optional_context(value.clone(), runtime))
        .transpose()?;
    let Value::Object(object) = source.value() else {
        unreachable!("categorical dispatcher")
    };
    let dictionary = dictionary(object)?;
    let Some(codes @ Value::Tensor(tensor)) = object.property("Codes") else {
        return Err(invalid("categorical codes are missing"));
    };
    if tensor.integer_storage().is_some() {
        return Err(invalid(
            "categorical padding requires canonical floating code storage",
        ));
    }
    let view = crate::builtins::table::categorical_label_view(object)?;
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    for index in 0..view.len() {
        view.observation_label_at(index)?;
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        authority()?;
    }
    let custom = fill.as_ref().map(RootedValue::value);
    let custom_label = match custom {
        None => None,
        Some(Value::Tensor(value)) if value.len() == 0 => None,
        Some(Value::Object(value)) if value.is_class(runmat_types::standard::CATEGORICAL) => {
            let fill_view = crate::builtins::table::categorical_label_view(value)?;
            if fill_view.len() != 1 {
                return Err(invalid("categorical FillValue must be scalar"));
            }
            let ordinal = matches!(object.property("Ordinal"), Some(Value::Bool(true)));
            if ordinal != matches!(value.property("Ordinal"), Some(Value::Bool(true))) {
                return Err(invalid(
                    "categorical fill and input must agree on ordinal status",
                ));
            }
            if ordinal && dictionary.data() != self::dictionary(value)?.data() {
                return Err(invalid(
                    "ordinal FillValue must have the same ordered categories",
                ));
            }
            if !ordinal {
                let other = self::dictionary(value)?;
                if dictionary.data().len() != other.data().len() {
                    return Err(invalid(
                        "categorical FillValue with a different category set remains unqualified",
                    ));
                }
                for category in dictionary.data() {
                    let mut found = false;
                    for candidate in other.data() {
                        found |= category == candidate;
                        if let Some(budget) = &mut budget {
                            budget
                                .checkpoint(1)
                                .await
                                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
                        }
                        authority()?;
                    }
                    if !found {
                        return Err(invalid("categorical FillValue with a different category set remains unqualified"));
                    }
                }
            }
            fill_view.observation_label_at(0)?
        }
        Some(Value::String(value)) if value.as_str().is_none() => None,
        Some(Value::StringArray(value))
            if value.data().len() == 1 && value.data()[0].as_str().is_none() =>
        {
            None
        }
        Some(value) if text_equals(value, "")? => None,
        Some(_) => Some(""), // Scalar text is matched without allocating UTF-8 conversion.
    };
    let mut fill_code = f64::NAN;
    let mut append = None;
    if let Some(label) = custom_label {
        let mut found = false;
        for (index, category) in dictionary.data().iter().enumerate() {
            let text = category
                .as_str()
                .ok_or_else(|| invalid("categorical dictionaries cannot contain missing names"))?;
            let equal = if matches!(custom, Some(Value::Object(_))) {
                text == label
            } else {
                text_equals(custom.expect("custom label"), text)?
            };
            if equal {
                fill_code = (index + 1) as f64;
                found = true;
            }
            if let Some(budget) = &mut budget {
                budget
                    .checkpoint(1)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            }
            authority()?;
        }
        if !found {
            if matches!(object.property("Protected"), Some(Value::Bool(true)))
                || matches!(object.property("Ordinal"), Some(Value::Bool(true)))
            {
                return Err(invalid(
                    "cannot add a category because the input categories are protected",
                ));
            }
            if matches!(custom, Some(Value::Object(_))) {
                return Err(invalid(
                    "categorical FillValue with a different category set remains unqualified",
                ));
            }
            append = custom;
            fill_code = dictionary
                .data()
                .len()
                .checked_add(1)
                .ok_or_else(|| invalid("category count overflow"))? as f64;
        }
    }
    let fill = Value::Num(fill_code);
    let result = numeric::evaluate(
        runtime,
        codes,
        target,
        controls::Options {
            fill: Some(&fill),
            ..options
        },
    )
    .await?;
    let result = RootedValue::in_optional_context(result, runtime)?;
    authority()?;
    if matches!(result.value(), Value::Tensor(result) if result.shape() == tensor.shape() && result.len() == tensor.len())
    {
        return RootedValue::in_optional_context(source.value().clone(), runtime);
    }
    let dictionary = if let Some(label) = append {
        let dictionary =
            crate::builtins::table::append_categorical_category(runtime, dictionary, label).await?;
        Some(RootedValue::in_optional_context(
            Value::StringArray(dictionary),
            runtime,
        )?)
    } else {
        None
    };
    authority()?;
    let mut destination = object.clone();
    crate::execution::object::replacement::replace_properties(
        runtime,
        &mut destination,
        std::iter::once(("Codes", result.value()))
            .chain(dictionary.iter().map(|value| ("Categories", value.value()))),
        |_, cause| allocation(runtime, cause),
        invalid,
    )?;
    authority()?;
    RootedValue::in_optional_context(Value::Object(destination), runtime)
}
