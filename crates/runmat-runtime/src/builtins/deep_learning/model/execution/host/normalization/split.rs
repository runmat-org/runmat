//! Image input real/imaginary channel splitting with reversible physical axes.

use runmat_builtins::{DeepLearningAxisLabel as A, DeepLearningAxisLayout};
use runmat_value::{
    ComplexElement, ComplexStorage, ComplexTensor, ExactHostComplexTensorAllocation, NumericDType,
    Tensor,
};

use crate::builtins::deep_learning::{
    deep_learning_error, model::execution::host::network::HostValue, model::plan::axes::AxisPlan,
};
use crate::context::{
    host_allocation::{host_allocation_runtime_error, HostAllocationPlan, HostAllocationReceipt},
    RuntimeContext,
};
use crate::BuiltinResult;

#[derive(Clone)]
pub(in crate::builtins::deep_learning) struct SplitPlan {
    input: AxisPlan,
    output: AxisPlan,
    /// Number of contiguous physical elements for all components of one
    /// outer coordinate. The doubled channel is laid out [all Re, all Im].
    block: usize,
}

impl SplitPlan {
    pub fn admit(input: &AxisPlan, function: &'static str) -> BuiltinResult<Self> {
        let error = |source| {
            deep_learning_error(
                function,
                format!("{function}: image channel split: {source:?}"),
            )
        };
        let channel_axis = input.layout().index(A::Channel);
        let channels = input.axis_size(A::Channel).unwrap_or(1);
        let doubled = channels
            .checked_mul(2)
            .ok_or_else(|| deep_learning_error(function, "split image channel count overflows"))?;
        let output = if channel_axis.is_some() {
            input.with_channel_extent(doubled).map_err(error)?
        } else {
            let mut labels = input.layout().axes().to_vec();
            let mut shape = input.shape().to_vec();
            labels.push(A::Channel);
            shape.push(doubled);
            let layout = DeepLearningAxisLayout::from_axes(&labels)
                .map_err(|source| deep_learning_error(function, format!("{source}")))?;
            AxisPlan::new(layout, &shape).map_err(error)?
        };
        let len = input.shape().len();
        let through_channel = channel_axis.map_or(len, |axis| axis + 1);
        let block = input.shape()[..through_channel].iter().product::<usize>();
        Ok(Self {
            input: input.clone(),
            output,
            block,
        })
    }

    pub fn output_axes(&self) -> &AxisPlan {
        &self.output
    }

    pub fn adjoint(&self, dtype: NumericDType, complex: bool) -> SplitAdjoint {
        SplitAdjoint {
            plan: self.clone(),
            dtype,
            complex,
        }
    }

    fn source(&self, index: usize) -> (usize, bool) {
        let half = index / self.block;
        (
            (half / 2) * self.block + index % self.block,
            !half.is_multiple_of(2),
        )
    }

    fn split_offset(&self, index: usize) -> usize {
        index + (index / self.block) * self.block
    }

    pub async fn forward(
        &self,
        value: HostValue,
        runtime: Option<&RuntimeContext>,
        function: &'static str,
    ) -> BuiltinResult<HostValue> {
        let (dtype, source_shape) = match &value {
            HostValue::Real(tensor) => (tensor.numeric_dtype(), tensor.shape()),
            HostValue::Complex(tensor) => (tensor.numeric_dtype(), tensor.shape()),
        };
        if source_shape != self.input.shape() {
            return Err(deep_learning_error(
                function,
                "image split payload differs from its admitted axes",
            ));
        }
        let active = crate::context::legacy::active();
        let runtime = runtime.or(active.as_ref());
        let shape = self.output.shape();
        let len = self.output.element_count();
        let allocation = |source| {
            host_allocation_runtime_error(
                runtime,
                "RunMat:deepLearning:ImageSplit",
                format!("{function}: could not allocate split image channels"),
                source,
            )
        };
        let retained =
            HostAllocationPlan::retained_tensor_bytes(dtype, shape).map_err(allocation)?;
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
            ($put:expr) => {{
                for start in (0..len).step_by(quantum) {
                    let end = start.saturating_add(quantum).min(len);
                    for index in start..end {
                        ($put)(index);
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
        macro_rules! publish {
            ($native:ident, $dest:ident, $finish:ident) => {{
                let read = |index: usize| {
                    let (source, imaginary) = self.source(index);
                    match &value {
                        HostValue::Real(_) if imaginary => 0.0,
                        HostValue::Real(tensor) => {
                            tensor.$native().expect("admitted dtype")[source]
                        }
                        HostValue::Complex(tensor) => {
                            let ComplexElement(re, im) =
                                tensor.$native().expect("admitted dtype")[source];
                            if imaginary {
                                im
                            } else {
                                re
                            }
                        }
                    }
                };
                if let Some((receipt, runtime)) = owner {
                    let mut output = receipt
                        .exact_output_tensor(runtime, dtype, shape)
                        .map_err(allocation)?;
                    let values = output.$dest().expect("admitted dtype");
                    fill!(|index: usize| values[index] = read(index));
                    output
                        .into_tensor()
                        .map_err(|source| allocation(source.into()))?
                } else {
                    let mut values = Vec::new();
                    values.try_reserve_exact(len).map_err(|_| {
                        deep_learning_error(function, "could not reserve split image channels")
                    })?;
                    fill!(|index| values.push(read(index)));
                    Tensor::$finish(values, shape.to_vec())
                        .map_err(|source| deep_learning_error(function, source))?
                }
            }};
        }
        Ok(HostValue::Real(match dtype {
            NumericDType::F32 => publish!(as_f32_slice, as_f32_slice_mut, from_f32),
            NumericDType::F64 => publish!(as_f64_slice, as_f64_slice_mut, new),
            _ => {
                return Err(deep_learning_error(
                    function,
                    "image split requires single or double predictors",
                ))
            }
        }))
    }
}

pub(in crate::builtins::deep_learning) struct SplitAdjoint {
    plan: SplitPlan,
    dtype: NumericDType,
    complex: bool,
}

impl SplitAdjoint {
    pub fn apply(
        &self,
        gradient: HostValue,
        runtime: Option<&RuntimeContext>,
        function: &'static str,
    ) -> BuiltinResult<HostValue> {
        let HostValue::Real(gradient) = gradient else {
            return Err(deep_learning_error(
                function,
                "split image channel adjoint requires a real seed",
            ));
        };
        if gradient.shape() != self.plan.output.shape() || gradient.numeric_dtype() != self.dtype {
            return Err(deep_learning_error(
                function,
                "split image gradient differs from the saved axes or precision",
            ));
        }
        let active = crate::context::legacy::active();
        let runtime = runtime.or(active.as_ref());
        let shape = self.plan.input.shape();
        let len = self.plan.input.element_count();
        let allocation = |source| {
            host_allocation_runtime_error(
                runtime,
                "RunMat:deepLearning:ImageSplit",
                format!("{function}: could not allocate split image input gradient"),
                source,
            )
        };
        let bytes = if self.complex {
            HostAllocationPlan::retained_complex_tensor_bytes(self.dtype, shape)
        } else {
            HostAllocationPlan::retained_tensor_bytes(self.dtype, shape)
        }
        .map_err(allocation)?;
        let receipt = HostAllocationReceipt::admit(
            runtime,
            HostAllocationPlan::new(0, bytes).map_err(allocation)?,
        )
        .map_err(allocation)?;
        let owner = receipt.as_ref().zip(runtime);
        let check = || {
            if let Some((receipt, runtime)) = owner {
                receipt.checkpoint(runtime).map_err(allocation)?;
            } else if let Some(runtime) = runtime.filter(|runtime| runtime.is_cancelled()) {
                return Err(crate::execution::ExecutionServiceError::Cancelled
                    .into_runtime_error_in_context(Some(runtime)));
            }
            Ok(())
        };
        macro_rules! fill {
            ($put:expr) => {{
                for start in (0..len).step_by(4096) {
                    check()?;
                    for index in start..start.saturating_add(4096).min(len) {
                        ($put)(index);
                    }
                }
                check()?;
            }};
        }
        macro_rules! write {
            ($prepare:expr, $destination:ident, $from:expr, $produce:expr, $variant:ident) => {{
                let produce = $produce;
                let out = if let Some((receipt, runtime)) = owner {
                    let mut output = ($prepare)(receipt, runtime)?;
                    let data = output.$destination().expect("admitted gradient dtype");
                    fill!(|i| data[i] = produce(i));
                    output
                        .into_tensor()
                        .map_err(|source| allocation(source.into()))?
                } else {
                    let mut data = Vec::new();
                    data.try_reserve_exact(len).map_err(|_| {
                        deep_learning_error(function, "could not reserve split image gradient")
                    })?;
                    fill!(|i| data.push(produce(i)));
                    ($from)(data).map_err(|source| deep_learning_error(function, source))?
                };
                HostValue::$variant(out)
            }};
        }
        let real = |receipt: &HostAllocationReceipt, runtime: &RuntimeContext| {
            receipt
                .exact_output_tensor(runtime, self.dtype, shape)
                .map_err(allocation)
        };
        let complex = |receipt: &HostAllocationReceipt, runtime: &RuntimeContext| {
            receipt
                .with_output_allocation(runtime, |permit| {
                    ExactHostComplexTensorAllocation::new(self.dtype, shape, permit)
                })
                .map_err(allocation)
        };
        Ok(match (self.dtype, self.complex) {
            (NumericDType::F32, false) => {
                let source = gradient.as_f32_slice().expect("single gradient");
                write!(
                    real,
                    as_f32_slice_mut,
                    |values| Tensor::from_f32(values, shape.to_vec()),
                    |i| source[self.plan.split_offset(i)],
                    Real
                )
            }
            (NumericDType::F64, false) => {
                let source = gradient.as_f64_slice().expect("double gradient");
                write!(
                    real,
                    as_f64_slice_mut,
                    |values| Tensor::new(values, shape.to_vec()),
                    |i| source[self.plan.split_offset(i)],
                    Real
                )
            }
            (NumericDType::F32, true) => {
                let source = gradient.as_f32_slice().expect("single gradient");
                write!(
                    complex,
                    as_complex_f32_slice_mut,
                    |values: Vec<ComplexElement<f32>>| ComplexTensor::from_complex_storage(
                        ComplexStorage::F32(values.into()),
                        shape.to_vec()
                    ),
                    |i| {
                        let p = self.plan.split_offset(i);
                        ComplexElement(source[p], source[p + self.plan.block])
                    },
                    Complex
                )
            }
            (NumericDType::F64, true) => {
                let source = gradient.as_f64_slice().expect("double gradient");
                write!(
                    complex,
                    as_complex_f64_slice_mut,
                    |values: Vec<ComplexElement<f64>>| ComplexTensor::from_complex_storage(
                        ComplexStorage::F64(values.into()),
                        shape.to_vec()
                    ),
                    |i| {
                        let p = self.plan.split_offset(i);
                        ComplexElement(source[p], source[p + self.plan.block])
                    },
                    Complex
                )
            }
            _ => {
                return Err(deep_learning_error(
                    function,
                    "split image gradient requires single or double",
                ))
            }
        })
    }
}
