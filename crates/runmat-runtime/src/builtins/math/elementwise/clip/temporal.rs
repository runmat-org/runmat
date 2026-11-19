//! Clip borrowed canonical temporal components and retain receiver metadata.
use super::*;
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationError, HostAllocationPlan,
};
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use runmat_types::standard;
use runmat_value::{
    zoned_datetime::{PosixInstant, ZonedArray, ZonedArrayAllocation},
    NumericDType, ObjectInstance,
};
use std::borrow::Cow;
use std::cmp::Ordering;

fn component<'a>(value: &'a Value, datetime: bool) -> BuiltinResult<&'a Value> {
    let Value::Object(object) = value else {
        return Err(invalid(
            "temporal bounds must have the input class or be infinite scalar bounds",
        ));
    };
    let class = if datetime {
        standard::DATETIME
    } else {
        standard::DURATION
    };
    if !object.is_class(class) {
        return Err(invalid("temporal bounds must have the input class"));
    }
    if datetime && ZonedArray::from_object(object).map_err(invalid)?.is_some() {
        return Err(invalid("cannot mix zoned and unzoned datetime values"));
    }
    let field = if datetime {
        runmat_builtins::DATETIME_SERIAL_PROPERTY
    } else {
        runmat_builtins::DURATION_DAYS_PROPERTY
    };
    match object.property(field) {
        Some(value @ Value::Num(_)) => Ok(value),
        Some(value @ Value::Tensor(tensor)) if tensor.integer_storage().is_none() => Ok(value),
        _ => Err(invalid(
            "temporal values require real floating host component storage",
        )),
    }
}

fn bound(value: &Value, datetime: bool) -> BuiltinResult<Cow<'_, Value>> {
    if let Some(infinity) = double_infinity(value) {
        // Scalar sentinels need no broadcast metadata for retained unit axes.
        Ok(Cow::Owned(Value::Num(infinity)))
    } else {
        component(value, datetime).map(Cow::Borrowed)
    }
}

pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    x: &Value,
    lower: &Value,
    upper: &Value,
) -> BuiltinResult<RootedValue> {
    // All three objects remain live while selection cooperatively yields.
    let x = RootedValue::in_optional_context(x.clone(), runtime)?;
    let lower = RootedValue::in_optional_context(lower.clone(), runtime)?;
    let upper = RootedValue::in_optional_context(upper.clone(), runtime)?;
    let Value::Object(object) = x.value() else {
        unreachable!("temporal dispatcher")
    };
    let datetime = object.is_class(standard::DATETIME);
    if let Some(zoned) = ZonedArray::from_object(object).map_err(invalid)? {
        let fields = evaluate_zoned(runtime, zoned, lower.value(), upper.value()).await?;
        return replace(
            runtime,
            object,
            fields.iter().map(|(name, value)| (*name, value)),
        );
    }
    let payload = component(x.value(), datetime)?;
    let lower = bound(lower.value(), datetime)?;
    let upper = bound(upper.value(), datetime)?;
    let result = numeric::evaluate(runtime, payload, lower.as_ref(), upper.as_ref()).await?;
    let result = RootedValue::in_optional_context(result, runtime)?;
    let field = if datetime {
        runmat_builtins::DATETIME_SERIAL_PROPERTY
    } else {
        runmat_builtins::DURATION_DAYS_PROPERTY
    };
    replace(runtime, object, std::iter::once((field, result.value())))
}

fn replace<'a>(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
    fields: impl Iterator<Item = (&'a str, &'a Value)> + Clone,
) -> BuiltinResult<RootedValue> {
    let mut destination = object.clone();
    let allocation = |message: &'static str, cause: HostAllocationError| {
        let mut error =
            host_allocation_runtime_error(runtime, "RunMat:clip:AllocationFailed", message, cause);
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        error
    };
    crate::execution::object::replacement::replace_properties(
        runtime,
        &mut destination,
        fields,
        allocation,
        invalid,
    )?;
    RootedValue::in_optional_context(Value::Object(destination), runtime)
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum Limit {
    Below,
    At(PosixInstant),
    Above,
}

#[derive(Clone, Copy)]
enum ZonedBound<'a> {
    Dates(ZonedArray<'a>),
    Open(Limit),
}

impl<'a> ZonedBound<'a> {
    fn read(value: &'a Value, lower: bool) -> BuiltinResult<Self> {
        if let Some(infinity) = double_infinity(value) {
            if infinity.is_sign_negative() == lower {
                return Ok(Self::Open(if lower { Limit::Below } else { Limit::Above }));
            }
            return Err(invalid(
                "use -Inf for an open lower bound or Inf for an open upper bound",
            ));
        }
        let Value::Object(value) = value else {
            return Err(invalid(
                "zoned datetime bounds must be zoned datetime values or open bounds",
            ));
        };
        ZonedArray::from_object(value)
            .map_err(invalid)?
            .map(Self::Dates)
            .ok_or_else(|| invalid("cannot mix zoned and unzoned datetime values"))
    }

    fn shape(self) -> &'a [usize] {
        match self {
            Self::Dates(value) => value.shape(),
            Self::Open(_) => &[1, 1],
        }
    }

    fn at(self, index: usize) -> BuiltinResult<Option<Limit>> {
        match self {
            Self::Dates(value) => value
                .at(index)
                .map(|instant| instant.map(Limit::At))
                .map_err(invalid),
            Self::Open(limit) => Ok(Some(limit)),
        }
    }
}

async fn evaluate_zoned(
    runtime: Option<&RuntimeContext>,
    x: ZonedArray<'_>,
    lower: &Value,
    upper: &Value,
) -> BuiltinResult<[(&'static str, Value); 2]> {
    let lower = ZonedBound::read(lower, true)?;
    let upper = ZonedBound::read(upper, false)?;
    let retained = HostAllocationPlan::retained_tensor_bytes(NumericDType::I64, x.shape())
        .and_then(|bytes| {
            bytes
                .checked_add(HostAllocationPlan::retained_tensor_bytes(
                    NumericDType::U32,
                    x.shape(),
                )?)
                .ok_or(HostAllocationError::Overflow)
        });
    let output = numeric::evaluate_ordered(
        runtime,
        [x.shape(), lower.shape(), upper.shape()],
        retained,
        (
            |index| ZonedBound::Dates(x).at(index),
            |index| lower.at(index),
            |index| upper.at(index),
        ),
        |a, b| Some(a?.cmp(&b?)),
        |receipt| match receipt {
            Some(receipt) => {
                let runtime = runtime.expect("managed zoned clip runtime");
                let error = |cause| numeric::allocation(Some(runtime), cause);
                let permit = receipt.output_permit(runtime).map_err(error)?;
                ZonedArrayAllocation::exact(x.shape(), &permit).map_err(|cause| error(cause.into()))
            }
            None => Ok(ZonedArrayAllocation::new(x.len())),
        },
        |output, index, chosen| {
            let instant = match chosen {
                Some(Limit::At(instant)) => Some(instant),
                None => None,
                Some(Limit::Below | Limit::Above) => unreachable!("open bounds are never selected"),
            };
            output.set(index, instant);
            Ok(())
        },
    )
    .await?;
    output.finish(x.shape()).map_err(invalid)
}
