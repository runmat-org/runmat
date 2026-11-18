//! Ordinal clipping retains the category dictionary and object metadata.
use super::*;
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationError, HostAllocationPlan, HostAllocationPolicy,
    HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::execution::RootedValue;

fn allocation(runtime: Option<&RuntimeContext>, cause: HostAllocationError) -> crate::RuntimeError {
    let mut error = host_allocation_runtime_error(
        runtime,
        "RunMat:clip:AllocationFailed",
        "clip: categorical code admission failed",
        cause,
    );
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}
fn check(
    runtime: Option<&RuntimeContext>,
    receipt: Option<&HostAllocationReceipt>,
) -> BuiltinResult<()> {
    match receipt {
        Some(receipt) => receipt.checkpoint(runtime.expect("receipt has runtime")),
        None => HostAllocationReceipt::policy(runtime).and_then(|policy| {
            if policy == HostAllocationPolicy::Unbounded {
                Ok(())
            } else {
                Err(HostAllocationError::StaleAuthority)
            }
        }),
    }
    .map_err(|error| allocation(runtime, error))
}

fn categories(object: &ObjectInstance) -> BuiltinResult<&StringArray> {
    match object.property("Categories") {
        Some(Value::StringArray(value)) => Ok(value),
        _ => Err(invalid_argument("clip: categorical dictionary is missing")),
    }
}

async fn validate<'a>(
    runtime: Option<&RuntimeContext>,
    value: &'a Value,
    dictionary: Option<&StringArray>,
) -> BuiltinResult<&'a Value> {
    let Value::Object(object) = value else {
        return Err(invalid_argument("clip: expected ordinal categorical value"));
    };
    if !object.is_class(CATEGORICAL_CLASS) || !categorical_is_ordinal(object) {
        return Err(invalid_argument(
            "clip: categorical clipping requires ordinal categorical arrays",
        ));
    }
    let own = categories(object)?;
    if let Some(dictionary) = dictionary {
        if own.data() != dictionary.data() {
            return Err(invalid_argument(
                "clip: ordinal bounds must have the same ordered categories as X",
            ));
        }
    }
    let Some(codes @ Value::Tensor(tensor)) = object.property("Codes") else {
        return Err(invalid_argument("clip: categorical codes are missing"));
    };
    let view = categorical_label_view(object)?;
    let owner = HostAllocationReceipt::capture_owner(runtime)
        .map_err(|error| allocation(runtime, error))?;
    let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
    for index in 0..tensor.len() {
        if let Some(owner) = &owner {
            owner
                .check(runtime.expect("owner has runtime"))
                .map_err(|error| allocation(runtime, error))?;
        }
        view.observation_label_at(index)?;
        if let Some(cooperation) = &mut cooperation {
            cooperation
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        if let Some(owner) = &owner {
            owner
                .check(runtime.expect("owner has runtime"))
                .map_err(|error| allocation(runtime, error))?;
        } else {
            check(runtime, None)?;
        }
    }
    Ok(codes)
}

fn scalar_text_equals(value: &Value, label: &str) -> BuiltinResult<bool> {
    match value {
        Value::String(value) => value
            .as_str()
            .map(|value| value == label)
            .ok_or_else(|| invalid_argument("clip: categorical bounds cannot be missing")),
        Value::CharArray(value)
            if value.shape().iter().skip(2).all(|&extent| extent == 1)
                && value
                    .shape()
                    .iter()
                    .take(2)
                    .filter(|&&extent| extent > 1)
                    .count()
                    <= 1 =>
        {
            Ok(value
                .data()
                .iter()
                .map(|unit| unit.raw())
                .eq(label.encode_utf16()))
        }
        _ => Err(invalid_argument(
            "clip: categorical text bounds must contain text scalars",
        )),
    }
}

fn label_equals(value: &Value, index: usize, label: &str) -> BuiltinResult<bool> {
    match value {
        Value::StringArray(value) => value.data()[index]
            .as_str()
            .map(|value| value == label)
            .ok_or_else(|| invalid_argument("clip: categorical bounds cannot be missing")),
        Value::Cell(value) => scalar_text_equals(&value.data()[index], label),
        value => scalar_text_equals(value, label),
    }
}

async fn bound(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    dictionary: &StringArray,
    lower: bool,
) -> BuiltinResult<RootedValue> {
    if matches!(value, Value::Object(object) if object.is_class(CATEGORICAL_CLASS)) {
        return RootedValue::in_optional_context(
            validate(runtime, value, Some(dictionary)).await?.clone(),
            runtime,
        );
    }
    if matches!(value, Value::Num(value) if value.is_infinite()) {
        if !matches!(value, Value::Num(value) if (lower && *value == f64::NEG_INFINITY) || (!lower && *value == f64::INFINITY))
        {
            return Err(invalid_argument(
                "clip: categorical infinity bounds can only remove their clipping side",
            ));
        }
        return RootedValue::in_optional_context(value.clone(), runtime);
    }
    let (shape, len, scalar) = match value {
        Value::String(_) | Value::CharArray(_) => (&[1, 1][..], 1, true),
        Value::StringArray(array) => (&array.shape[..], array.data().len(), false),
        Value::Cell(array) => (array.shape(), array.data().len(), false),
        _ => return Err(invalid_argument(
            "clip: categorical bounds require ordinal categories, text or infinite scalar bounds",
        )),
    };
    let bytes = if scalar {
        0
    } else {
        HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, shape)
            .map_err(|error| allocation(runtime, error))?
    };
    let receipt = HostAllocationReceipt::admit(
        runtime,
        HostAllocationPlan::new(0, bytes).map_err(|error| allocation(runtime, error))?,
    )
    .map_err(|error| allocation(runtime, error))?;
    check(runtime, receipt.as_ref())?;
    let mut exact = if !scalar {
        receipt
            .as_ref()
            .map(|receipt| {
                receipt.exact_output_tensor(
                    runtime.expect("receipt has runtime"),
                    NumericDType::F64,
                    shape,
                )
            })
            .transpose()
            .map_err(|error| allocation(runtime, error))?
    } else {
        None
    };
    let mut ordinary = if !scalar && receipt.is_none() {
        Some(vec![0.0; len])
    } else {
        None
    };
    let mut scalar_code = 0.0;
    let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
    for index in 0..len {
        let mut code = None;
        for (category, label) in dictionary.data().iter().enumerate() {
            check(runtime, receipt.as_ref())?;
            let label = label
                .as_str()
                .ok_or_else(|| invalid_argument("clip: invalid missing category name"))?;
            let matches = label_equals(value, index, label)?;
            if let Some(cooperation) = &mut cooperation {
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            }
            check(runtime, receipt.as_ref())?;
            if matches {
                code = Some((category + 1) as f64);
                break;
            }
        }
        let code = code
            .ok_or_else(|| invalid_argument("clip: categorical bound is not an input category"))?;
        if let Some(exact) = &mut exact {
            exact.as_f64_slice_mut().expect("double code output")[index] = code;
        } else if let Some(ordinary) = &mut ordinary {
            ordinary[index] = code;
        } else {
            scalar_code = code;
        }
    }
    check(runtime, receipt.as_ref())?;
    let value = if scalar {
        Value::Num(scalar_code)
    } else if let Some(exact) = exact {
        Value::Tensor(
            exact
                .into_tensor()
                .map_err(|error| allocation(runtime, error.into()))?,
        )
    } else {
        Value::Tensor(
            Tensor::new(ordinary.expect("ordinary output"), shape.to_vec())
                .map_err(invalid_argument)?,
        )
    };
    check(runtime, receipt.as_ref())?;
    RootedValue::in_optional_context(value, runtime)
}

pub(crate) async fn clip_categorical(
    runtime: Option<&RuntimeContext>,
    x: &Value,
    lower: &Value,
    upper: &Value,
) -> BuiltinResult<RootedValue> {
    let owner = HostAllocationReceipt::capture_owner(runtime)
        .map_err(|error| allocation(runtime, error))?;
    let check_owner = || {
        if let Some(owner) = &owner {
            owner
                .check(runtime.expect("owner has runtime"))
                .map_err(|error| allocation(runtime, error))
        } else {
            check(runtime, None)
        }
    };
    check_owner()?;
    let source = RootedValue::in_optional_context(x.clone(), runtime)?;
    let lower = RootedValue::in_optional_context(lower.clone(), runtime)?;
    let upper = RootedValue::in_optional_context(upper.clone(), runtime)?;
    let codes = validate(runtime, source.value(), None).await?;
    check_owner()?;
    let Value::Object(object) = source.value() else {
        unreachable!("validated category")
    };
    let dictionary = categories(object)?;
    let lower_codes = bound(runtime, lower.value(), dictionary, true).await?;
    check_owner()?;
    let upper_codes = bound(runtime, upper.value(), dictionary, false).await?;
    check_owner()?;
    let result = Box::pin(crate::builtins::math::elementwise::clip::evaluate(
        runtime,
        codes,
        lower_codes.value(),
        upper_codes.value(),
    ))
    .await?;
    check_owner()?;
    let mut destination = object.clone();
    crate::execution::object::replacement::replace_properties(
        runtime,
        &mut destination,
        std::iter::once(("Codes", result.value())),
        |_, cause| allocation(runtime, cause),
        invalid_argument,
    )?;
    check_owner()?;
    RootedValue::in_optional_context(Value::Object(destination), runtime)
}
