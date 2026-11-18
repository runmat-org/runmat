use super::controls::{Options, Pattern, Side, Sizes};
use super::*;
use crate::builtins::common::integer_conversion::IntegerClassExt;
use crate::context::host_allocation::{HostAllocationPlan, HostTypedWorkspace};
use runmat_value::{
    ComplexTensor, ExactHostComplexTensorAllocation, ExactHostLogicalTensorAllocation,
    ExactHostTensorAllocation, LogicalArray, NumericDType, NumericScalar, NumericStorage, Tensor,
};

#[derive(Clone, Copy)]
struct Source<'a>(&'a Value);
impl<'a> Source<'a> {
    fn new(value: &'a Value) -> BuiltinResult<Self> {
        if matches!(value, Value::ComplexTensor(tensor) if tensor.integer_storage().is_some()) {
            return Err(invalid(
                "complex integer storage is not a qualified MATLAB input form",
            ));
        }
        if matches!(
            value,
            Value::Num(_)
                | Value::Int(_)
                | Value::Bool(_)
                | Value::Tensor(_)
                | Value::LogicalArray(_)
                | Value::Complex(_, _)
                | Value::ComplexTensor(_)
        ) {
            Ok(Source(value))
        } else {
            Err(invalid("this route requires dense numeric or logical host data; other array owners remain unfinished"))
        }
    }
    fn shape(self) -> &'a [usize] {
        match self.0 {
            Value::Tensor(value) => value.shape(),
            Value::ComplexTensor(value) => value.shape(),
            Value::LogicalArray(value) => &value.shape,
            _ => &[1, 1],
        }
    }
    fn extent(self, axis: usize) -> usize {
        if self.shape().len() == 1 {
            if axis == 1 {
                self.shape()[0]
            } else {
                1
            }
        } else {
            self.shape().get(axis).copied().unwrap_or(1)
        }
    }
    fn dtype(self) -> Option<NumericDType> {
        match self.0 {
            Value::Tensor(value) => Some(value.numeric_dtype()),
            Value::ComplexTensor(value) => Some(value.numeric_dtype()),
            Value::Int(value) => Some(value.numeric_dtype()),
            Value::Num(_) | Value::Complex(_, _) => Some(NumericDType::F64),
            _ => None,
        }
    }
    fn len(self) -> usize {
        match self.0 {
            Value::Tensor(value) => value.len(),
            Value::ComplexTensor(value) => value.len(),
            Value::LogicalArray(value) => value.data.len(),
            _ => 1,
        }
    }
    fn at(self, index: usize) -> NumericScalar {
        match self.0 {
            Value::Num(value) => NumericScalar::F64(*value),
            Value::Complex(value, _) => NumericScalar::F64(*value),
            Value::ComplexTensor(value) => {
                value
                    .numeric_value_at(index)
                    .expect("native complex element")
                    .0
            }
            Value::Int(value) => value.clone().into(),
            Value::Bool(value) => NumericScalar::U8(u8::from(*value)),
            Value::Tensor(value) => value.numeric_value_at(index).expect("native input element"),
            Value::LogicalArray(value) => NumericScalar::U8(u8::from(value.data[index] != 0)),
            _ => unreachable!(),
        }
    }
    fn complex(self) -> bool {
        matches!(self.0, Value::Complex(_, _) | Value::ComplexTensor(_))
    }
    fn imaginary(self, index: usize) -> NumericScalar {
        match self.0 {
            Value::Complex(_, value) => NumericScalar::F64(*value),
            Value::ComplexTensor(value) => {
                value
                    .numeric_value_at(index)
                    .expect("native complex element")
                    .1
            }
            _ => cast(NumericScalar::F64(0.0), self.dtype()),
        }
    }
}

fn cast(value: NumericScalar, dtype: Option<NumericDType>) -> NumericScalar {
    match dtype {
        None => NumericScalar::U8(u8::from(!value.is_zero())),
        Some(NumericDType::F64) => NumericScalar::F64(value.materialize_f64()),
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
            let class = dtype.integer_class().expect("integer class");
            match value.into_int_value() {
                Some(value) => class.cast_int(&value),
                None => class.cast_scalar(value.materialize_f64()),
            }
            .into()
        }
    }
}
fn fill(
    value: Option<&Value>,
    dtype: Option<NumericDType>,
) -> BuiltinResult<(NumericScalar, NumericScalar, bool)> {
    let zero = cast(NumericScalar::F64(0.0), dtype);
    let (real, imaginary, complex) = match value {
        None => (zero, zero, false),
        Some(Value::Tensor(value)) if value.len() == 0 => (zero, zero, false),
        Some(value) => {
            let source = Source::new(value)?;
            if source.len() != 1 || source.shape().iter().any(|&extent| extent != 1) {
                return Err(invalid("FillValue must be a scalar or the default []"));
            }
            if source.complex() && !matches!(dtype, Some(NumericDType::F32 | NumericDType::F64)) {
                return Err(invalid(
                    "complex fill assignment is only qualified for floating arrays",
                ));
            }
            (
                cast(source.at(0), dtype),
                cast(source.imaginary(0), dtype),
                source.complex(),
            )
        }
    };
    Ok((real, imaginary, complex))
}

/// Signed coordinates use i128 so every platform-sized extent and doubled
/// reflection period remain representable without truncation or abs overflow.
fn mapped(coordinate: usize, leading: usize, extent: usize, pattern: Pattern) -> Option<usize> {
    let position = coordinate as i128 - leading as i128;
    let length = extent as i128;
    if position >= 0 && position < length {
        return Some(position as usize);
    }
    if pattern == Pattern::Constant || extent == 0 {
        return None;
    }
    Some(match pattern {
        Pattern::Edge => position.clamp(0, length - 1) as usize,
        Pattern::Circular => position.rem_euclid(length) as usize,
        Pattern::Flip => {
            let phase = position.rem_euclid(2 * length);
            (if phase < length {
                phase
            } else {
                2 * length - 1 - phase
            }) as usize
        }
        Pattern::Reflect if extent == 1 => 0,
        Pattern::Reflect => {
            let period = 2 * (length - 1);
            let phase = position.rem_euclid(period);
            (if phase < length {
                phase
            } else {
                period - phase
            }) as usize
        }
        Pattern::Constant => unreachable!(),
    })
}

pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    target: &Value,
    options: Options<'_>,
) -> BuiltinResult<Value> {
    let source = Source::new(value)?;
    let sizes = Sizes::new(target)?;
    let dimensions = options.dimension.map(Sizes::new).transpose()?;
    if dimensions.is_some_and(|dimensions| dimensions.len() != sizes.len()) {
        return Err(invalid(
            "Dimension and m must have the same number of elements",
        ));
    }
    let (fill, fill_imaginary, fill_complex) = fill(options.fill, source.dtype())?;
    let complex = source.complex() || fill_complex;
    let owner = HostAllocationReceipt::capture_owner(runtime)
        .map_err(|cause| allocation(runtime, cause))?;
    let authority = || match &owner {
        Some(owner) => owner
            .check(runtime.expect("owner has runtime"))
            .map_err(|cause| allocation(runtime, cause)),
        None => check(runtime, None),
    };
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    for control in [Some(sizes), dimensions].into_iter().flatten() {
        let mut nonunit = 0usize;
        for &extent in control.shape() {
            authority()?;
            nonunit += usize::from(extent > 1);
            if nonunit > 1 {
                return Err(invalid("sizes and dimensions must be vectors"));
            }
            if let Some(budget) = &mut budget {
                budget
                    .checkpoint(1)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            }
            authority()?;
        }
    }
    let mut rank = source.shape().len().max(2);
    let mut first_nonunit = None;
    let mut logical_length = Some(1usize);
    for (axis, &extent) in source.shape().iter().enumerate() {
        authority()?;
        if first_nonunit.is_none() && extent != 1 {
            first_nonunit = Some(axis);
        }
        if matches!(value, Value::LogicalArray(_)) {
            logical_length = logical_length.and_then(|count| count.checked_mul(extent));
        }
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        authority()?;
    }
    if matches!(value, Value::LogicalArray(_)) && logical_length != Some(source.len()) {
        return Err(invalid("logical input shape disagrees with its storage"));
    }
    let mut auto_axis = 0;
    if sizes.len() == 1 && dimensions.is_none() {
        auto_axis = first_nonunit.unwrap_or(0);
        if source.shape().len() == 1 {
            auto_axis = 1;
        }
    }
    for index in 0..sizes.len() {
        authority()?;
        sizes.at(index)?;
        let axis = match dimensions {
            Some(dimensions) => dimensions
                .at(index)?
                .checked_sub(1)
                .ok_or_else(|| invalid("Dimension must contain positive integers"))?,
            None if sizes.len() == 1 => auto_axis,
            None => index,
        };
        rank = rank.max(
            axis.checked_add(1)
                .ok_or_else(|| invalid("dimension rank overflow"))?,
        );
        if let Some(dimensions) = dimensions {
            for previous in 0..index {
                if dimensions.at(previous)? == axis + 1 {
                    return Err(invalid("Dimension cannot contain repeated dimensions"));
                }
                if let Some(budget) = &mut budget {
                    budget
                        .checkpoint(1)
                        .await
                        .map_err(|error| error.into_runtime_error_in_context(runtime))?;
                }
                authority()?;
            }
        }
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        authority()?;
    }
    let metadata_len = rank
        .checked_mul(3)
        .ok_or_else(|| allocation(runtime, HostAllocationError::Overflow))?;
    let scratch = HostTypedWorkspace::<usize>::quoted_bytes(metadata_len)
        .map_err(|cause| allocation(runtime, cause))?;
    let mut changed = false;
    let mut has_zero = false;
    for axis in 0..rank {
        authority()?;
        let size = output_extent(
            runtime,
            source,
            sizes,
            dimensions,
            auto_axis,
            axis,
            &mut budget,
            &authority,
        )
        .await?;
        changed |= size != source.extent(axis);
        has_zero |= size == 0;
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        authority()?;
    }
    if !changed {
        return Ok(value.clone());
    }
    let mut count = usize::from(!has_zero);
    if !has_zero {
        for axis in 0..rank {
            count = count
                .checked_mul(
                    output_extent(
                        runtime,
                        source,
                        sizes,
                        dimensions,
                        auto_axis,
                        axis,
                        &mut budget,
                        &authority,
                    )
                    .await?,
                )
                .ok_or_else(|| allocation(runtime, HostAllocationError::Overflow))?;
        }
    }
    if count != 0
        && options.pattern != Pattern::Constant
        && (0..rank).any(|axis| source.extent(axis) == 0)
    {
        return Err(invalid(
            "nonconstant patterns cannot extend an empty source axis",
        ));
    }
    let retained = match source.dtype() {
        Some(dtype) if complex => {
            HostAllocationPlan::retained_complex_tensor_bytes_for_dimensions(dtype, count, rank)
        }
        Some(dtype) => HostAllocationPlan::retained_tensor_bytes_for_dimensions(dtype, count, rank),
        None => ExactHostLogicalTensorAllocation::requested_bytes_for_dimensions(count, rank)
            .map_err(HostAllocationError::Numeric)
            .and_then(|bytes| {
                HostAllocationPlan::retained_exact_output_bytes(
                    u64::try_from(bytes).map_err(|_| HostAllocationError::Overflow)?,
                    ExactHostLogicalTensorAllocation::retained_claim_count(),
                )
            }),
    }
    .map_err(|cause| allocation(runtime, cause))?;
    let receipt = HostAllocationReceipt::admit(
        runtime,
        HostAllocationPlan::new(scratch, retained).map_err(|cause| allocation(runtime, cause))?,
    )
    .map_err(|cause| allocation(runtime, cause))?;
    authority()?;
    let mut exact_metadata = receipt
        .as_ref()
        .map(|receipt| {
            receipt.temporary_typed::<usize>(runtime.expect("receipt has runtime"), metadata_len)
        })
        .transpose()
        .map_err(|cause| allocation(runtime, cause))?;
    let mut ordinary_metadata = if receipt.is_none() {
        Some(vec![0usize; metadata_len])
    } else {
        None
    };
    let metadata = match &mut exact_metadata {
        Some(metadata) => metadata.as_mut_slice(),
        None => ordinary_metadata
            .as_mut()
            .expect("ordinary metadata")
            .as_mut_slice(),
    };
    let (shape, rest) = metadata.split_at_mut(rank);
    let (strides, offsets) = rest.split_at_mut(rank);
    let source_empty = (0..rank).any(|axis| source.extent(axis) == 0);
    let mut stride = usize::from(!source_empty);
    for axis in 0..rank {
        shape[axis] = output_extent(
            runtime,
            source,
            sizes,
            dimensions,
            auto_axis,
            axis,
            &mut budget,
            &authority,
        )
        .await?;
        check(runtime, receipt.as_ref())?;
        strides[axis] = stride;
        stride = stride
            .checked_mul(source.extent(axis))
            .ok_or_else(|| allocation(runtime, HostAllocationError::Overflow))?;
        let extra = shape[axis] - source.extent(axis);
        offsets[axis] = match options.side {
            Side::Trailing => 0,
            Side::Leading => extra,
            Side::Both => extra / 2,
        };
    }
    let mut output = Output::new(
        runtime,
        receipt.as_ref(),
        source.dtype(),
        shape,
        count,
        complex,
    )?;
    for index in 0..count {
        let mut remaining = index;
        let mut input = Some(0usize);
        for axis in 0..rank {
            let coordinate = remaining % shape[axis];
            remaining /= shape[axis];
            if let Some(position) = mapped(
                coordinate,
                offsets[axis],
                source.extent(axis),
                options.pattern,
            ) {
                input = input.map(|input| input + position * strides[axis]);
            } else {
                input = None;
            }
            if let Some(budget) = &mut budget {
                budget
                    .checkpoint(1)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            }
            check(runtime, receipt.as_ref())?;
        }
        output
            .set(
                index,
                input.map(|input| source.at(input)).unwrap_or(fill),
                input
                    .map(|input| source.imaginary(input))
                    .unwrap_or(fill_imaginary),
            )
            .map_err(invalid)?;
    }
    check(runtime, receipt.as_ref())?;
    let output = output.finish(runtime, shape)?;
    authority()?;
    Ok(output)
}

async fn output_extent(
    runtime: Option<&RuntimeContext>,
    source: Source<'_>,
    sizes: Sizes<'_>,
    dimensions: Option<Sizes<'_>>,
    auto_axis: usize,
    axis: usize,
    budget: &mut Option<crate::execution::CpuCooperationBudget>,
    authority: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<usize> {
    let mut extent = source.extent(axis);
    for index in 0..sizes.len() {
        authority()?;
        let selected = match dimensions {
            Some(dimensions) => dimensions.at(index)? - 1,
            None if sizes.len() == 1 => auto_axis,
            None => index,
        };
        if selected == axis {
            extent = extent.max(sizes.at(index)?);
        }
        if let Some(budget) = budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        authority()?;
    }
    Ok(extent)
}

enum Output {
    Numeric(NumericStorage),
    Logical(Vec<u8>),
    ExactNumeric(ExactHostTensorAllocation),
    ExactLogical(ExactHostLogicalTensorAllocation),
    Complex32(Vec<(f32, f32)>),
    Complex64(Vec<(f64, f64)>),
    ExactComplex(ExactHostComplexTensorAllocation),
}
impl Output {
    fn new(
        runtime: Option<&RuntimeContext>,
        receipt: Option<&HostAllocationReceipt>,
        dtype: Option<NumericDType>,
        shape: &[usize],
        count: usize,
        complex: bool,
    ) -> BuiltinResult<Self> {
        if let Some(receipt) = receipt {
            let runtime = runtime.expect("receipt has runtime");
            if complex {
                let permit = receipt
                    .output_permit(runtime)
                    .map_err(|cause| allocation(Some(runtime), cause))?;
                return ExactHostComplexTensorAllocation::new(
                    dtype.expect("complex dtype"),
                    shape,
                    &permit,
                )
                .map(Self::ExactComplex)
                .map_err(|cause| allocation(Some(runtime), cause.into()));
            }
            match dtype {
                Some(dtype) => receipt
                    .exact_output_tensor(runtime, dtype, shape)
                    .map(Self::ExactNumeric),
                None => {
                    let permit = receipt
                        .output_permit(runtime)
                        .map_err(|cause| allocation(Some(runtime), cause))?;
                    ExactHostLogicalTensorAllocation::new(shape, &permit)
                        .map(Self::ExactLogical)
                        .map_err(HostAllocationError::Numeric)
                }
            }
            .map_err(|cause| allocation(Some(runtime), cause))
        } else {
            check(runtime, None)?;
            if complex {
                return Ok(if dtype == Some(NumericDType::F32) {
                    Self::Complex32(vec![(0.0, 0.0); count])
                } else {
                    Self::Complex64(vec![(0.0, 0.0); count])
                });
            }
            Ok(match dtype {
                Some(dtype) => Self::Numeric(NumericStorage::zeros(dtype, count)),
                None => Self::Logical(vec![0; count]),
            })
        }
    }
    fn set(
        &mut self,
        index: usize,
        value: NumericScalar,
        imaginary: NumericScalar,
    ) -> Result<(), String> {
        match self {
            Self::Numeric(output) => output.set_value(index, value),
            Self::ExactNumeric(output) => output.set_value(index, value),
            Self::Logical(output) => {
                output[index] = u8::from(!value.is_zero());
                Ok(())
            }
            Self::ExactLogical(output) => {
                output.as_mut_slice()[index] = u8::from(!value.is_zero());
                Ok(())
            }
            Self::Complex32(output) => {
                let NumericScalar::F32(real) = value else {
                    return Err("paddata: complex single real class mismatch".into());
                };
                let NumericScalar::F32(imag) = imaginary else {
                    return Err("paddata: complex single imaginary class mismatch".into());
                };
                output[index] = (real, imag);
                Ok(())
            }
            Self::Complex64(output) => {
                output[index] = (value.materialize_f64(), imaginary.materialize_f64());
                Ok(())
            }
            Self::ExactComplex(output) => {
                if let (NumericScalar::F32(real), NumericScalar::F32(imag)) = (value, imaginary) {
                    output.set_f32(index, runmat_value::ComplexElement(real, imag))
                } else {
                    output.set(index, value.materialize_f64(), imaginary.materialize_f64())
                }
                .map_err(|error| error.to_string())
            }
        }
    }
    fn finish(self, runtime: Option<&RuntimeContext>, shape: &[usize]) -> BuiltinResult<Value> {
        match self {
            Self::Numeric(output) => Tensor::from_numeric_storage(output, shape.to_vec())
                .map(Value::Tensor)
                .map_err(invalid),
            Self::Logical(output) => LogicalArray::new(output, shape.to_vec())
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
            Self::Complex32(output) => ComplexTensor::from_f32(output, shape.to_vec())
                .map(Value::ComplexTensor)
                .map_err(invalid),
            Self::Complex64(output) => ComplexTensor::new(output, shape.to_vec())
                .map(Value::ComplexTensor)
                .map_err(invalid),
            Self::ExactComplex(output) => output
                .into_tensor()
                .map(Value::ComplexTensor)
                .map_err(|cause| allocation(runtime, cause.into())),
        }
    }
}
