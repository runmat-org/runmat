use super::allocation::{allocation, ClipAllocation};
use super::*;
use crate::builtins::common::broadcast::{BroadcastPlan, PreparedBroadcastPlan};
use crate::builtins::common::integer_conversion::IntegerClassExt;
use crate::builtins::logical::rel::integer_comparison::compare_numeric_scalars_exact as compare;
use crate::context::host_allocation::{
    HostAllocationError, HostAllocationPlan, HostAllocationReceipt, HostTypedWorkspace,
};
use crate::context::RuntimeContext;
use runmat_value::{
    ExactHostLogicalTensorAllocation, ExactHostTensorAllocation, LogicalArray, NumericDType,
    NumericScalar, NumericStorage, SparseTensor, Tensor,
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

enum Bound<'a> {
    Dense(Input<'a>),
    Sparse {
        data: &'a SparseTensor,
        shape: [usize; 2],
    },
}

impl<'a> Bound<'a> {
    fn new(value: &'a Value) -> BuiltinResult<Self> {
        if let Value::SparseTensor(data) = value {
            if data.is_complex() {
                return Err(invalid("sparse bounds must be real or logical"));
            }
            return Ok(Self::Sparse {
                data,
                shape: [data.rows, data.cols],
            });
        }
        Input::new(value).map(Self::Dense)
    }

    fn shape(&self) -> &[usize] {
        match self {
            Self::Dense(value) => value.shape(),
            Self::Sparse { shape, .. } => shape,
        }
    }

    fn at(&self, index: usize) -> BuiltinResult<NumericScalar> {
        match self {
            Self::Dense(value) => Ok(value.at(index)),
            Self::Sparse {
                data,
                shape: [rows, _],
            } => {
                // A broadcast plan never visits an element of an empty axis.
                // An in-bounds unpopulated entry is an actual zero bound.
                data.real_scalar_at(index % *rows, index / *rows)
                    .map(|stored| stored.unwrap_or(NumericScalar::F64(0.0)))
                    .map_err(invalid)
            }
        }
    }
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

#[cfg(test)]
pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    x: &Value,
    lower: &Value,
    upper: &Value,
) -> BuiltinResult<Value> {
    let authority = ClipAllocation::capture(runtime)?;
    evaluate_captured(&authority, x, lower, upper).await
}

pub(super) async fn evaluate_captured(
    owner: &ClipAllocation<'_>,
    x: &Value,
    lower: &Value,
    upper: &Value,
) -> BuiltinResult<Value> {
    let (x, lower, upper) = (Input::new(x)?, Bound::new(lower)?, Bound::new(upper)?);
    let retained = if x.scalar() {
        Ok(0)
    } else {
        match x.dtype() {
            Some(dtype) => HostAllocationPlan::retained_tensor_bytes(dtype, x.shape()),
            None => HostAllocationPlan::retained_logical_tensor_bytes(x.shape()),
        }
    };
    let output = evaluate_ordered(
        owner,
        [x.shape(), lower.shape(), upper.shape()],
        retained,
        (
            |index| Ok(x.at(index)),
            |index| lower.at(index),
            |index| upper.at(index),
        ),
        compare,
        |receipt| Output::new(x, owner, receipt),
        |output, index, chosen| output.set(index, cast(chosen, x.dtype())).map_err(invalid),
    )
    .await?;
    let result = output.finish(x, owner.runtime)?;
    owner.check(None)?;
    Ok(result)
}

/// Share clipping's broadcast validation and admitted traversal between
/// numeric values and domains with a compound exact element representation.
pub(super) async fn evaluate_ordered<T: Copy, O>(
    owner: &ClipAllocation<'_>,
    shapes: [&[usize]; 3],
    retained: Result<u64, HostAllocationError>,
    read: (
        impl Fn(usize) -> BuiltinResult<T>,
        impl Fn(usize) -> BuiltinResult<T>,
        impl Fn(usize) -> BuiltinResult<T>,
    ),
    compare: impl Fn(T, T) -> Option<Ordering>,
    new_output: impl FnOnce(Option<&HostAllocationReceipt>) -> BuiltinResult<O>,
    mut set: impl FnMut(&mut O, usize, T) -> BuiltinResult<()>,
) -> BuiltinResult<O> {
    let runtime = owner.runtime;
    let [x, lower, upper] = shapes;
    let rank = x.len().max(lower.len()).max(upper.len()).max(2);
    let error = |cause| allocation(runtime, cause);
    let mut budget = owner.budget();
    for axis in 0..rank {
        owner.check(None)?;
        let actual = extent(x, axis);
        for bound in [lower, upper] {
            if pair_extent(actual, extent(bound, axis))? != actual {
                return Err(invalid(
                    "bounds must broadcast into X without expanding its size",
                ));
            }
        }
        cooperate(owner, None, &mut budget, 1).await?;
    }
    let retained = retained.map_err(error)?;
    let plan_bytes = PreparedBroadcastPlan::quoted_bytes(rank)
        .map_err(error)?
        .checked_mul(3)
        .and_then(|bytes| {
            HostTypedWorkspace::<usize>::quoted_bytes(rank.checked_mul(2)?)
                .ok()
                .and_then(|metadata| bytes.checked_add(metadata))
        })
        .ok_or_else(|| error(HostAllocationError::Overflow))?;
    let receipt = owner.admit(HostAllocationPlan::new(plan_bytes, retained).map_err(error)?)?;
    owner.check(receipt.as_ref())?;
    let mut output = new_output(receipt.as_ref())?;
    let mut write = |index, chosen| set(&mut output, index, chosen);
    if let Some(receipt) = &receipt {
        let runtime = runtime.expect("managed receipt has its runtime");
        let mut shapes = receipt
            .temporary_typed::<usize>(runtime, rank * 2)
            .map_err(error)?;
        let (out_shape, pair_shape) = shapes.as_mut_slice().split_at_mut(rank);
        for axis in 0..rank {
            out_shape[axis] = extent(x, axis);
            pair_shape[axis] = pair_extent(extent(lower, axis), extent(upper, axis))?;
        }
        let mut bounds = PreparedBroadcastPlan::prepare(receipt, runtime, lower, upper, pair_shape)
            .map_err(error)?;
        let mut lo =
            PreparedBroadcastPlan::prepare(receipt, runtime, x, lower, out_shape).map_err(error)?;
        let mut hi =
            PreparedBroadcastPlan::prepare(receipt, runtime, x, upper, out_shape).map_err(error)?;
        select(
            owner,
            Some(receipt),
            &mut budget,
            read,
            &compare,
            bounds.iter(),
            lo.iter(),
            hi.iter(),
            &mut write,
        )
        .await?;
    } else {
        owner.check(None)?;
        let bounds = BroadcastPlan::new(lower, upper).map_err(invalid)?;
        let lo = BroadcastPlan::new(x, lower).map_err(invalid)?;
        let hi = BroadcastPlan::new(x, upper).map_err(invalid)?;
        select(
            owner,
            None,
            &mut budget,
            read,
            &compare,
            bounds.iter(),
            lo.iter(),
            hi.iter(),
            &mut write,
        )
        .await?;
    }
    owner.check(receipt.as_ref())?;
    Ok(output)
}

async fn select<T: Copy, I, J, K>(
    owner: &ClipAllocation<'_>,
    receipt: Option<&HostAllocationReceipt>,
    budget: &mut Option<crate::execution::CpuCooperationBudget>,
    read: (
        impl Fn(usize) -> BuiltinResult<T>,
        impl Fn(usize) -> BuiltinResult<T>,
        impl Fn(usize) -> BuiltinResult<T>,
    ),
    compare: impl Fn(T, T) -> Option<Ordering>,
    bounds: I,
    lo: J,
    hi: K,
    write: &mut impl FnMut(usize, T) -> BuiltinResult<()>,
) -> BuiltinResult<()>
where
    I: Iterator<Item = (usize, usize, usize)>,
    J: Iterator<Item = (usize, usize, usize)>,
    K: Iterator<Item = (usize, usize, usize)>,
{
    let (x, lower, upper) = read;
    let quantum = |budget: &Option<crate::execution::CpuCooperationBudget>| {
        budget
            .as_ref()
            .and_then(crate::execution::CpuCooperationBudget::remaining_until_turn)
            .map_or(1024, |remaining| remaining.get().min(1024))
    };
    let mut limit = quantum(budget);
    let mut pending = 0;
    for (_, li, ui) in bounds {
        if !matches!(
            compare(lower(li)?, upper(ui)?),
            Some(Ordering::Less | Ordering::Equal)
        ) {
            return Err(invalid(
                "every lower bound must be nonmissing and less than or equal to its upper bound",
            ));
        }
        pending += 1;
        if pending == limit {
            cooperate(owner, receipt, budget, pending).await?;
            pending = 0;
            limit = quantum(budget);
        }
    }
    for ((index, xi, li), (_, _, ui)) in lo.zip(hi) {
        let (value, lower) = (x(xi)?, lower(li)?);
        // Unordered data (NaN) stays unchanged; bounds were independently
        // validated before any clipped element can be published.
        let chosen = if compare(value, lower) == Some(Ordering::Less) {
            lower
        } else {
            let upper = upper(ui)?;
            if compare(value, upper) == Some(Ordering::Greater) {
                upper
            } else {
                value
            }
        };
        write(index, chosen)?;
        pending += 1;
        if pending == limit {
            cooperate(owner, receipt, budget, pending).await?;
            pending = 0;
            limit = quantum(budget);
        }
    }
    cooperate(owner, receipt, budget, pending).await
}
async fn cooperate(
    owner: &ClipAllocation<'_>,
    receipt: Option<&HostAllocationReceipt>,
    budget: &mut Option<crate::execution::CpuCooperationBudget>,
    work: u64,
) -> BuiltinResult<()> {
    owner.check(receipt)?;
    if let Some(budget) = budget {
        budget
            .checkpoint(work)
            .await
            .map_err(|error| error.into_runtime_error_in_context(owner.runtime))?;
    }
    owner.check(receipt)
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
        owner: &ClipAllocation<'_>,
        receipt: Option<&HostAllocationReceipt>,
    ) -> BuiltinResult<Self> {
        if x.scalar() {
            return Ok(Self::Scalar(x.at(0)));
        }
        if let Some(receipt) = receipt {
            let runtime = owner.runtime.expect("managed output has its runtime");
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
            owner.check(None)?;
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
