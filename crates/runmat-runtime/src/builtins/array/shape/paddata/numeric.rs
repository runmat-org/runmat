use super::controls::Options;
use super::*;
use crate::builtins::common::integer_conversion::IntegerClassExt;
use crate::context::host_allocation::HostAllocationPlan;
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

pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    target: &Value,
    options: Options<'_>,
) -> BuiltinResult<Value> {
    let source = Source::new(value)?;
    let (fill, fill_imaginary, fill_complex) = fill(options.fill, source.dtype())?;
    let complex = source.complex() || fill_complex;
    let geometry = super::geometry::prepare(
        runtime,
        source.shape(),
        source.len(),
        target,
        options,
        |count, rank| match source.dtype() {
            Some(dtype) if complex => {
                HostAllocationPlan::retained_complex_tensor_bytes_for_dimensions(dtype, count, rank)
            }
            Some(dtype) => {
                HostAllocationPlan::retained_tensor_bytes_for_dimensions(dtype, count, rank)
            }
            None => ExactHostLogicalTensorAllocation::requested_bytes_for_dimensions(count, rank)
                .map_err(HostAllocationError::Numeric)
                .and_then(|bytes| {
                    HostAllocationPlan::retained_exact_output_bytes(
                        u64::try_from(bytes).map_err(|_| HostAllocationError::Overflow)?,
                        ExactHostLogicalTensorAllocation::retained_claim_count(),
                    )
                }),
        },
    )
    .await?;
    let Some(geometry) = geometry else {
        return Ok(value.clone());
    };
    let mut output = Output::new(
        runtime,
        geometry.receipt.as_ref(),
        source.dtype(),
        geometry.shape(),
        geometry.count,
        complex,
    )?;
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    for index in 0..geometry.count {
        let input = geometry.source_index(runtime, index, &mut budget).await?;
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
    geometry.checkpoint(runtime)?;
    let result = output.finish(runtime, geometry.shape())?;
    geometry.checkpoint(runtime)?;
    Ok(result)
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
