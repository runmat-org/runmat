use super::*;
use crate::builtins::common::broadcast::{BroadcastPlan, PreparedBroadcastPlan};
use crate::builtins::common::integer_conversion::IntegerClassExt;
use crate::builtins::logical::rel::integer_comparison::compare_numeric_scalars_exact as compare;
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationError, HostAllocationPlan, HostAllocationPolicy,
    HostAllocationReceipt, HostTypedWorkspace,
};
use crate::context::RuntimeContext;
use runmat_value::{
    ExactHostLogicalTensorAllocation, ExactHostTensorAllocation, LogicalArray, NumericDType,
    NumericScalar, NumericStorage, Tensor,
};
use std::cmp::Ordering;

#[derive(Clone, Copy)]
struct Input<'a>(&'a Value);
impl<'a> Input<'a> {
    fn new(value: &'a Value) -> BuiltinResult<Self> {
        if matches!(
            value,
            Value::Num(_)
                | Value::Int(_)
                | Value::Bool(_)
                | Value::Tensor(_)
                | Value::LogicalArray(_)
        ) {
            Ok(Self(value))
        } else {
            Err(invalid("expected real dense numeric or logical host data; other data owners are unfinished"))
        }
    }
    fn shape(self) -> &'a [usize] {
        match self.0 {
            Value::Tensor(value) => value.shape(),
            Value::LogicalArray(value) => &value.shape,
            _ => &[1, 1],
        }
    }
    fn len(self) -> usize {
        match self.0 {
            Value::Tensor(value) => value.len(),
            Value::LogicalArray(value) => value.data.len(),
            _ => 1,
        }
    }
    fn dtype(self) -> Option<NumericDType> {
        match self.0 {
            Value::Num(_) => Some(NumericDType::F64),
            Value::Int(value) => Some(value.numeric_dtype()),
            Value::Tensor(value) => Some(value.numeric_dtype()),
            _ => None,
        }
    }
    fn scalar(self) -> bool {
        matches!(self.0, Value::Num(_) | Value::Int(_) | Value::Bool(_))
    }
    fn at(self, index: usize) -> NumericScalar {
        match self.0 {
            Value::Num(value) => NumericScalar::F64(*value),
            Value::Int(value) => value.clone().into(),
            Value::Bool(value) => NumericScalar::U8(u8::from(*value)),
            Value::Tensor(value) => value
                .numeric_value_at(index)
                .expect("admitted native numeric element"),
            Value::LogicalArray(value) => NumericScalar::U8(u8::from(value.data[index] != 0)),
            _ => unreachable!("admitted dense host data"),
        }
    }
}

fn allocation(runtime: Option<&RuntimeContext>, cause: HostAllocationError) -> RuntimeError {
    let mut error = host_allocation_runtime_error(
        runtime,
        "RunMat:clip:AllocationFailed",
        "clip: native selection admission failed",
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
        Some(receipt) => {
            receipt.checkpoint(runtime.expect("managed receipt has its selected runtime"))
        }
        None => HostAllocationReceipt::policy(runtime).and_then(|policy| {
            if policy == HostAllocationPolicy::Unbounded {
                Ok(())
            } else {
                Err(HostAllocationError::StaleAuthority)
            }
        }),
    }
    .map_err(|cause| allocation(runtime, cause))
}
fn extent(shape: &[usize], axis: usize) -> usize {
    if shape.len() == 1 {
        if axis == 1 {
            shape[0]
        } else {
            1
        }
    } else {
        shape.get(axis).copied().unwrap_or(1)
    }
}
fn pair_extent(a: usize, b: usize) -> BuiltinResult<usize> {
    if a == b || b == 1 {
        Ok(a)
    } else if a == 1 {
        Ok(b)
    } else {
        Err(invalid("bounds have incompatible sizes"))
    }
}

pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    x: &Value,
    lower: &Value,
    upper: &Value,
) -> BuiltinResult<Value> {
    let (x, lower, upper) = (Input::new(x)?, Input::new(lower)?, Input::new(upper)?);
    let rank = x
        .shape()
        .len()
        .max(lower.shape().len())
        .max(upper.shape().len())
        .max(2);
    let error = |cause| allocation(runtime, cause);
    let owner = HostAllocationReceipt::capture_owner(runtime).map_err(error)?;
    let check_admission = || {
        match &owner {
            Some(owner) => owner.check(runtime.expect("captured owner has its runtime")),
            None => HostAllocationReceipt::policy(runtime).and_then(|policy| {
                if policy == HostAllocationPolicy::Unbounded {
                    Ok(())
                } else {
                    Err(HostAllocationError::StaleAuthority)
                }
            }),
        }
        .map_err(error)
    };
    let mut admission_budget = runtime.map(RuntimeContext::cpu_cooperation);
    for axis in 0..rank {
        check_admission()?;
        let actual = extent(x.shape(), axis);
        for bound in [lower, upper] {
            if pair_extent(actual, extent(bound.shape(), axis))? != actual {
                return Err(invalid(
                    "bounds must broadcast into X without expanding its size",
                ));
            }
        }
        if let Some(budget) = &mut admission_budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        check_admission()?;
    }
    let retained = if x.scalar() {
        0
    } else {
        match x.dtype() {
            Some(dtype) => HostAllocationPlan::retained_tensor_bytes(dtype, x.shape()),
            None => HostAllocationPlan::retained_logical_tensor_bytes(x.shape()),
        }
        .map_err(error)?
    };
    let plan_bytes = PreparedBroadcastPlan::quoted_bytes(rank)
        .map_err(error)?
        .checked_mul(3)
        .and_then(|bytes| {
            HostTypedWorkspace::<usize>::quoted_bytes(rank.checked_mul(2)?)
                .ok()
                .and_then(|metadata| bytes.checked_add(metadata))
        })
        .ok_or_else(|| error(HostAllocationError::Overflow))?;
    let receipt = HostAllocationReceipt::admit(
        runtime,
        HostAllocationPlan::new(plan_bytes, retained).map_err(error)?,
    )
    .map_err(error)?;
    check(runtime, receipt.as_ref())?;
    let mut output = Output::new(x, runtime, receipt.as_ref())?;
    if let Some(receipt) = &receipt {
        let runtime = runtime.expect("managed receipt has its runtime");
        let mut shapes = receipt
            .temporary_typed::<usize>(runtime, rank * 2)
            .map_err(error)?;
        let (out_shape, pair_shape) = shapes.as_mut_slice().split_at_mut(rank);
        for axis in 0..rank {
            out_shape[axis] = extent(x.shape(), axis);
            pair_shape[axis] =
                pair_extent(extent(lower.shape(), axis), extent(upper.shape(), axis))?;
        }
        let mut bounds = PreparedBroadcastPlan::prepare(
            receipt,
            runtime,
            lower.shape(),
            upper.shape(),
            pair_shape,
        )
        .map_err(error)?;
        let mut lo =
            PreparedBroadcastPlan::prepare(receipt, runtime, x.shape(), lower.shape(), out_shape)
                .map_err(error)?;
        let mut hi =
            PreparedBroadcastPlan::prepare(receipt, runtime, x.shape(), upper.shape(), out_shape)
                .map_err(error)?;
        select(
            Some(runtime),
            Some(receipt),
            x,
            lower,
            upper,
            bounds.iter(),
            lo.iter(),
            hi.iter(),
            &mut output,
        )
        .await?;
    } else {
        check(runtime, None)?;
        let bounds = BroadcastPlan::new(lower.shape(), upper.shape()).map_err(invalid)?;
        let lo = BroadcastPlan::new(x.shape(), lower.shape()).map_err(invalid)?;
        let hi = BroadcastPlan::new(x.shape(), upper.shape()).map_err(invalid)?;
        select(
            runtime,
            None,
            x,
            lower,
            upper,
            bounds.iter(),
            lo.iter(),
            hi.iter(),
            &mut output,
        )
        .await?;
    }
    check(runtime, receipt.as_ref())?;
    output.finish(x, runtime)
}

async fn select<I, J, K>(
    runtime: Option<&RuntimeContext>,
    receipt: Option<&HostAllocationReceipt>,
    x: Input<'_>,
    lower: Input<'_>,
    upper: Input<'_>,
    bounds: I,
    lo: J,
    hi: K,
    output: &mut Output,
) -> BuiltinResult<()>
where
    I: Iterator<Item = (usize, usize, usize)>,
    J: Iterator<Item = (usize, usize, usize)>,
    K: Iterator<Item = (usize, usize, usize)>,
{
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    let quantum = runtime.map_or(1024, |runtime| {
        match runtime.execution().cpu_cooperation_policy() {
            crate::execution::CpuCooperationPolicy::NeverYield => 1024,
            crate::execution::CpuCooperationPolicy::WorkQuantum(value) => value.get().min(1024),
        }
    });
    let mut pending = 0;
    for (_, li, ui) in bounds {
        if !matches!(
            compare(lower.at(li), upper.at(ui)),
            Some(Ordering::Less | Ordering::Equal)
        ) {
            return Err(invalid(
                "every lower bound must be nonmissing and less than or equal to its upper bound",
            ));
        }
        pending += 1;
        if pending == quantum {
            cooperate(runtime, receipt, &mut budget, pending).await?;
            pending = 0;
        }
    }
    for ((index, xi, li), (_, _, ui)) in lo.zip(hi) {
        let value = x.at(xi);
        // Unordered data (NaN) stays unchanged; bounds were independently
        // validated before any clipped element can be published.
        let chosen = if compare(value, lower.at(li)) == Some(Ordering::Less) {
            lower.at(li)
        } else if compare(value, upper.at(ui)) == Some(Ordering::Greater) {
            upper.at(ui)
        } else {
            value
        };
        output
            .set(index, cast(chosen, x.dtype()))
            .map_err(invalid)?;
        pending += 1;
        if pending == quantum {
            cooperate(runtime, receipt, &mut budget, pending).await?;
            pending = 0;
        }
    }
    cooperate(runtime, receipt, &mut budget, pending).await
}
async fn cooperate(
    runtime: Option<&RuntimeContext>,
    receipt: Option<&HostAllocationReceipt>,
    budget: &mut Option<crate::execution::CpuCooperationBudget>,
    work: u64,
) -> BuiltinResult<()> {
    check(runtime, receipt)?;
    if let Some(budget) = budget {
        budget
            .checkpoint(work)
            .await
            .map_err(|error| error.into_runtime_error_in_context(runtime))?;
    }
    check(runtime, receipt)
}

fn floating(value: NumericScalar) -> f64 {
    match value {
        NumericScalar::F64(value) => value,
        NumericScalar::F32(value) => f64::from(value),
        value => value.into_int_value().expect("native integer").to_f64(),
    }
}
fn cast(value: NumericScalar, dtype: Option<NumericDType>) -> NumericScalar {
    match dtype {
        None => NumericScalar::U8(u8::from(floating(value) != 0.0)),
        Some(NumericDType::F64) => NumericScalar::F64(floating(value)),
        Some(NumericDType::F32) => NumericScalar::F32(match value {
            NumericScalar::F64(v) => v as f32,
            NumericScalar::F32(v) => v,
            NumericScalar::I8(v) => v as f32,
            NumericScalar::I16(v) => v as f32,
            NumericScalar::I32(v) => v as f32,
            NumericScalar::I64(v) => v as f32,
            NumericScalar::U8(v) => v as f32,
            NumericScalar::U16(v) => v as f32,
            NumericScalar::U32(v) => v as f32,
            NumericScalar::U64(v) => v as f32,
        }),
        Some(dtype) => {
            let class = dtype.integer_class().expect("integer output class");
            match value.into_int_value() {
                Some(value) => class.cast_int(&value),
                None => class.cast_scalar(floating(value)),
            }
            .into()
        }
    }
}

enum Output {
    Scalar(NumericScalar),
    Numeric(NumericStorage),
    Logical(Vec<u8>),
    ExactNumeric(ExactHostTensorAllocation),
    ExactLogical(ExactHostLogicalTensorAllocation),
}
impl Output {
    fn new(
        x: Input<'_>,
        runtime: Option<&RuntimeContext>,
        receipt: Option<&HostAllocationReceipt>,
    ) -> BuiltinResult<Self> {
        if x.scalar() {
            return Ok(Self::Scalar(x.at(0)));
        }
        if let Some(receipt) = receipt {
            let runtime = runtime.expect("managed output has its runtime");
            match x.dtype() {
                Some(dtype) => receipt
                    .exact_output_tensor(runtime, dtype, x.shape())
                    .map(Self::ExactNumeric),
                None => {
                    let permit = receipt
                        .output_permit(runtime)
                        .map_err(|cause| allocation(Some(runtime), cause))?;
                    ExactHostLogicalTensorAllocation::new(x.shape(), &permit)
                        .map(Self::ExactLogical)
                        .map_err(Into::into)
                }
            }
            .map_err(|cause| allocation(Some(runtime), cause))
        } else {
            check(runtime, None)?;
            Ok(match x.dtype() {
                Some(dtype) => Self::Numeric(NumericStorage::zeros(dtype, x.len())),
                None => Self::Logical(vec![0; x.len()]),
            })
        }
    }
    fn set(&mut self, index: usize, value: NumericScalar) -> Result<(), String> {
        match self {
            Self::Scalar(target) => {
                *target = value;
                Ok(())
            }
            Self::Numeric(output) => output.set_value(index, value),
            Self::ExactNumeric(output) => output.set_value(index, value),
            Self::Logical(output) => {
                output[index] = u8::from(floating(value) != 0.0);
                Ok(())
            }
            Self::ExactLogical(output) => {
                output.as_mut_slice()[index] = u8::from(floating(value) != 0.0);
                Ok(())
            }
        }
    }
    fn finish(self, x: Input<'_>, runtime: Option<&RuntimeContext>) -> BuiltinResult<Value> {
        match self {
            Self::Scalar(value) => Ok(match x.dtype() {
                None => Value::Bool(floating(value) != 0.0),
                Some(NumericDType::F64) => Value::Num(floating(value)),
                Some(_) => Value::Int(value.into_int_value().expect("integer scalar output")),
            }),
            Self::Numeric(values) => Tensor::from_numeric_storage(values, x.shape().to_vec())
                .map(Value::Tensor)
                .map_err(invalid),
            Self::Logical(values) => LogicalArray::new(values, x.shape().to_vec())
                .map(Value::LogicalArray)
                .map_err(invalid),
            Self::ExactNumeric(output) => output
                .into_tensor()
                .map(Value::Tensor)
                .map_err(|cause| allocation(runtime, cause.into())),
            Self::ExactLogical(output) => output
                .into_array()
                .map(Value::LogicalArray)
                .map_err(|cause| allocation(runtime, cause.into())),
        }
    }
}
