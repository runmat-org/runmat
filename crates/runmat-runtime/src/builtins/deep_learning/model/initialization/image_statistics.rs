//! Initialization publishes R2026a's native single-precision image statistics.

use runmat_value::{
    ComplexElement, ComplexStorage, ComplexTensor, ExactHostComplexTensorAllocation, NumericDType,
    NumericScalar, Tensor, Value,
};

use crate::builtins::deep_learning::deep_learning_error;
use crate::context::{
    host_allocation::{host_allocation_runtime_error, HostAllocationPlan, HostAllocationReceipt},
    RuntimeContext,
};
use crate::BuiltinResult;

enum Source<'a> {
    RealScalar(NumericScalar),
    ComplexScalar(f64, f64),
    Real(&'a Tensor),
    Complex(&'a ComplexTensor),
}

impl Source<'_> {
    fn real(&self, index: usize) -> f32 {
        match self {
            Self::RealScalar(value) => value.materialize_f32(),
            Self::Real(tensor) => tensor
                .numeric_value_at(index)
                .expect("admitted real statistic")
                .materialize_f32(),
            _ => unreachable!("real statistic"),
        }
    }

    fn complex(&self, index: usize) -> ComplexElement<f32> {
        match self {
            Self::ComplexScalar(re, im) => ComplexElement(*re as f32, *im as f32),
            Self::Complex(tensor) => {
                let (re, im) = tensor
                    .numeric_value_at(index)
                    .expect("admitted complex statistic");
                ComplexElement(re.materialize_f32(), im.materialize_f32())
            }
            _ => unreachable!("complex statistic"),
        }
    }
}

pub(super) async fn single(
    value: &Value,
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<Value> {
    let (source, shape, len): (Source<'_>, &[usize], usize) = match value {
        Value::Num(value) => (Source::RealScalar(NumericScalar::F64(*value)), &[1, 1], 1),
        Value::Int(value) => (Source::RealScalar(value.clone().into()), &[1, 1], 1),
        Value::Complex(re, im) => (Source::ComplexScalar(*re, *im), &[1, 1], 1),
        Value::Tensor(tensor) if tensor.numeric_dtype() == NumericDType::F32 => {
            return Ok(value.clone())
        }
        Value::ComplexTensor(tensor) if tensor.numeric_dtype() == NumericDType::F32 => {
            return Ok(value.clone())
        }
        Value::Tensor(tensor) => (Source::Real(tensor), tensor.shape(), tensor.len()),
        Value::ComplexTensor(tensor) => (Source::Complex(tensor), tensor.shape(), tensor.len()),
        _ => {
            return Err(deep_learning_error(
                function,
                "expected a host image normalization statistic",
            ))
        }
    };
    let complex = matches!(source, Source::Complex(_) | Source::ComplexScalar(..));
    let allocation = |source| {
        host_allocation_runtime_error(
            runtime,
            "RunMat:deepLearning:ImageNormalization",
            format!("{function}: could not allocate single image normalization statistics"),
            source,
        )
    };
    let retained = if complex {
        HostAllocationPlan::retained_complex_tensor_bytes(NumericDType::F32, shape)
    } else {
        HostAllocationPlan::retained_tensor_bytes(NumericDType::F32, shape)
    }
    .map_err(allocation)?;
    let receipt = HostAllocationReceipt::admit(
        runtime,
        HostAllocationPlan::new(0, retained).map_err(allocation)?,
    )
    .map_err(allocation)?;
    let owner = receipt.as_ref().zip(runtime);
    let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
    let quantum = cooperation
        .as_ref()
        .and_then(|budget| budget.remaining_until_turn())
        .map_or(4096, |remaining| remaining.get().min(4096) as usize);
    macro_rules! fill {
        ($push:expr) => {{
            for start in (0..len).step_by(quantum) {
                let end = start.saturating_add(quantum).min(len);
                for index in start..end {
                    ($push)(index);
                }
                if let Some(cooperation) = &mut cooperation {
                    cooperation
                        .checkpoint((end - start) as u64)
                        .await
                        .map_err(|error| error.into_runtime_error_in_context(runtime))?;
                }
                if let Some((receipt, runtime)) = owner {
                    receipt.checkpoint(runtime).map_err(allocation)?;
                }
            }
        }};
    }
    let reserve = |_| {
        deep_learning_error(
            function,
            "could not reserve single image normalization statistics",
        )
    };
    match (complex, owner) {
        (false, Some((receipt, runtime))) => {
            let mut output = receipt
                .exact_output_tensor(runtime, NumericDType::F32, shape)
                .map_err(allocation)?;
            let data = output
                .as_f32_slice_mut()
                .expect("single statistic allocation");
            fill!(|index: usize| data[index] = source.real(index));
            output
                .into_tensor()
                .map(Value::Tensor)
                .map_err(|error| allocation(error.into()))
        }
        (true, Some((receipt, runtime))) => {
            let mut output = receipt
                .with_output_allocation(runtime, |permit| {
                    ExactHostComplexTensorAllocation::new(NumericDType::F32, shape, permit)
                })
                .map_err(allocation)?;
            let data = output
                .as_complex_f32_slice_mut()
                .expect("complex single statistic allocation");
            fill!(|index: usize| data[index] = source.complex(index));
            output
                .into_tensor()
                .map(Value::ComplexTensor)
                .map_err(|error| allocation(error.into()))
        }
        (false, None) => {
            let mut data = Vec::new();
            data.try_reserve_exact(len).map_err(reserve)?;
            fill!(|index| data.push(source.real(index)));
            Tensor::from_f32(data, shape.to_vec())
                .map(Value::Tensor)
                .map_err(|source| deep_learning_error(function, source))
        }
        (true, None) => {
            let mut data = Vec::new();
            data.try_reserve_exact(len).map_err(reserve)?;
            fill!(|index| data.push(source.complex(index)));
            ComplexTensor::from_complex_storage(ComplexStorage::F32(data.into()), shape.to_vec())
                .map(Value::ComplexTensor)
                .map_err(|source| deep_learning_error(function, source))
        }
    }
}
