//! Subtract a fixed scalar, channel, or image mean in the predictor's precision.

use runmat_builtins::DeepLearningAxisLabel as A;
use runmat_value::{
    ComplexElement, ComplexStorage, ComplexTensor, ExactHostComplexTensorAllocation, NumericDType,
    NumericScalar, Tensor, Value,
};

use crate::builtins::deep_learning::{
    deep_learning_error, model::execution::host::network::HostValue, model::plan::axes::AxisPlan,
    scalar_text,
};
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, HostAllocationError, HostAllocationPlan,
        HostAllocationReceipt,
    },
    RuntimeContext,
};
use crate::BuiltinResult;

#[derive(Clone, Copy)]
pub(in crate::builtins::deep_learning) struct FixedMean<'a> {
    value: &'a Value,
    stat_strides: [usize; 3],
    // Per H/W/C label in physical input order. Each tuple gives extent and
    // column-major stride; absent channel is a singleton.
    input_geometry: [(usize, usize); 3],
}

impl<'a> FixedMean<'a> {
    /// Plan against the exact input, without reading or expanding statistics.
    pub fn admit(
        value: &'a Value,
        dimension: &Value,
        axes: &AxisPlan,
        complex_input: bool,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        let (shape, complex): (&[usize], bool) = match value {
            Value::Num(_) | Value::Int(_) => (&[1, 1], false),
            Value::Complex(_, _) => (&[1, 1], true),
            Value::Tensor(tensor) => (tensor.shape(), false),
            Value::ComplexTensor(tensor) => (tensor.shape(), true),
            _ => {
                return Err(deep_learning_error(
                    function,
                    "image Mean must contain host numeric data",
                ))
            }
        };
        if complex && !complex_input {
            return Err(deep_learning_error(
                function,
                "complex image Mean with real input requires an output-domain promotion",
            ));
        }
        let mut input_geometry = [(1, 1); 3];
        let mut spatial = 0;
        let mut stride = 1;
        for (&label, &extent) in axes.layout().axes().iter().zip(axes.shape()) {
            let component = match label {
                A::Spatial => {
                    let index = spatial;
                    spatial += 1;
                    Some(index)
                }
                A::Channel => Some(2),
                _ => None,
            };
            if let Some(component) = component {
                input_geometry[component] = (extent, stride);
            }
            stride *= extent; // AxisPlan already checked the physical strides.
        }
        let [height, width, channels] = input_geometry.map(|(extent, _)| extent);
        let dimension = scalar_text(dimension, function)?.to_ascii_lowercase();
        let permitted = match dimension.as_str() {
            "auto" | "all" | "channel" | "element" => true,
            _ => false,
        };
        let stat_strides = match shape {
            [1, 1] | [1, 1, 1] if permitted => [0, 0, 0],
            [1, 1, c] if *c == channels && matches!(dimension.as_str(), "auto" | "channel") => {
                [0, 0, 1]
            }
            [h, w]
                if channels == 1
                    && *h == height
                    && *w == width
                    && matches!(dimension.as_str(), "auto" | "element") =>
            {
                [1, height, 0]
            }
            [h, w, c]
                if *h == height
                    && *w == width
                    && *c == channels
                    && matches!(dimension.as_str(), "auto" | "element") =>
            {
                let plane = height.checked_mul(width).ok_or_else(|| {
                    deep_learning_error(function, "image Mean geometry overflows")
                })?;
                [1, height, plane]
            }
            _ => {
                return Err(deep_learning_error(
                    function,
                    "image Mean shape differs from InputSize or NormalizationDimension",
                ))
            }
        };
        Ok(Self {
            value,
            stat_strides,
            input_geometry,
        })
    }

    fn statistic(&self, index: usize) -> (NumericScalar, Option<NumericScalar>) {
        let mut offset = 0;
        for ((extent, stride), stat_stride) in
            self.input_geometry.into_iter().zip(self.stat_strides)
        {
            if stat_stride != 0 {
                offset += (index / stride % extent) * stat_stride;
            }
        }
        match self.value {
            Value::Num(value) => (NumericScalar::F64(*value), None),
            Value::Int(value) => (value.clone().into(), None),
            Value::Tensor(tensor) => (
                tensor
                    .numeric_value_at(offset)
                    .expect("admitted image Mean"),
                None,
            ),
            Value::Complex(re, im) => (NumericScalar::F64(*re), Some(NumericScalar::F64(*im))),
            Value::ComplexTensor(tensor) => {
                let (re, im) = tensor
                    .numeric_value_at(offset)
                    .expect("admitted complex Mean");
                (re, Some(im))
            }
            _ => unreachable!("admitted host statistic"),
        }
    }

    /// Same-domain translation: no gradient is needed for Mean, which is a
    /// fixed statistical property, and the input adjoint is the identity.
    pub async fn apply(
        self,
        input: HostValue,
        runtime: Option<&RuntimeContext>,
        function: &'static str,
    ) -> BuiltinResult<HostValue> {
        let active = crate::context::legacy::active();
        let runtime = runtime.or(active.as_ref());
        let allocation = |source| {
            host_allocation_runtime_error(
                runtime,
                "RunMat:deepLearning:ImageNormalization",
                format!("{function}: could not allocate centered images"),
                source,
            )
        };
        let (dtype, shape, len, complex) = match &input {
            HostValue::Real(tensor) => {
                (tensor.numeric_dtype(), tensor.shape(), tensor.len(), false)
            }
            HostValue::Complex(tensor) => {
                (tensor.numeric_dtype(), tensor.shape(), tensor.len(), true)
            }
        };
        let bytes = if complex {
            HostAllocationPlan::retained_complex_tensor_bytes(dtype, shape)
        } else {
            HostAllocationPlan::retained_tensor_bytes(dtype, shape)
        }
        .map_err(allocation)?;
        let receipt = HostAllocationReceipt::admit(
            runtime,
            HostAllocationPlan::new(0, bytes).map_err(allocation)?,
        )
        .map_err(allocation)?;
        let owner = receipt.as_ref().zip(runtime);
        let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
        let quantum = runtime.map_or(4096, |runtime| {
            match runtime.execution().cpu_cooperation_policy() {
                crate::execution::CpuCooperationPolicy::NeverYield => 4096,
                crate::execution::CpuCooperationPolicy::WorkQuantum(value) => {
                    value.get().min(4096) as usize
                }
            }
        });
        macro_rules! generate {
            ($destination:expr, $produce:expr, $write:expr) => {{
                let mut destination = $destination;
                for start in (0..len).step_by(quantum) {
                    if let Some((receipt, runtime)) = owner {
                        receipt.checkpoint(runtime).map_err(allocation)?;
                    }
                    let end = start.saturating_add(quantum).min(len);
                    for index in start..end {
                        let value = ($produce)(index);
                        ($write)(&mut destination, index, value)?;
                    }
                    if let Some(cooperation) = &mut cooperation {
                        cooperation
                            .checkpoint((end - start) as u64)
                            .await
                            .map_err(|error| error.into_runtime_error_in_context(runtime))?;
                    }
                }
                if let Some((receipt, runtime)) = owner {
                    receipt.checkpoint(runtime).map_err(allocation)?;
                }
                destination
            }};
        }
        let reserve = || deep_learning_error(function, "could not reserve centered images");
        macro_rules! ordinary {
            ($type:ty, $produce:expr) => {{
                let mut output: Vec<$type> = Vec::new();
                output.try_reserve_exact(len).map_err(|_| reserve())?;
                generate!(output, $produce, |output: &mut Vec<$type>, _, value| {
                    output.push(value);
                    Ok::<_, crate::RuntimeError>(())
                })
            }};
        }
        macro_rules! real {
            ($src:expr, $scalar:ident, $native:ty, $dest:ident, $constructor:ident) => {{
                let produce = |i: usize| $src[i] - self.statistic(i).0.$scalar();
                let out = if let Some((receipt, runtime)) = owner {
                    let output = receipt
                        .exact_output_tensor(runtime, dtype, shape)
                        .map_err(allocation)?;
                    generate!(
                        output,
                        produce,
                        |output: &mut runmat_value::ExactHostTensorAllocation, i, x| {
                            output.$dest().expect("admitted floating dtype")[i] = x;
                            Ok::<_, crate::RuntimeError>(())
                        }
                    )
                    .into_tensor()
                    .map_err(|source| allocation(source.into()))?
                } else {
                    Tensor::$constructor(ordinary!($native, produce), shape.to_vec())
                        .map_err(|source| deep_learning_error(function, source))?
                };
                HostValue::Real(out)
            }};
        }
        macro_rules! complex {
            ($src:expr, $scalar:ident, $native:ty, $kind:ident, $set:expr) => {{
                let produce = |i: usize| {
                    let ComplexElement(re, im) = $src[i];
                    let (a, b) = self.statistic(i);
                    ComplexElement(re - a.$scalar(), b.map_or(im, |b| im - b.$scalar()))
                };
                let out = if let Some((receipt, runtime)) = owner {
                    let output = receipt
                        .with_output_allocation(runtime, |permit| {
                            ExactHostComplexTensorAllocation::new(dtype, shape, permit)
                        })
                        .map_err(allocation)?;
                    generate!(
                        output,
                        produce,
                        |output: &mut ExactHostComplexTensorAllocation, i, z| {
                            ($set)(output, i, z).map_err(|source| allocation(source.into()))
                        }
                    )
                    .into_tensor()
                    .map_err(|source| allocation(source.into()))?
                } else {
                    let output =
                        ComplexStorage::$kind(ordinary!(ComplexElement<$native>, produce).into());
                    ComplexTensor::from_complex_storage(output, shape.to_vec())
                        .map_err(|source| deep_learning_error(function, source))?
                };
                HostValue::Complex(out)
            }};
        }
        Ok(match (&input, dtype) {
            (HostValue::Real(tensor), NumericDType::F32) => {
                real!(
                    tensor.as_f32_slice().unwrap(),
                    materialize_f32,
                    f32,
                    as_f32_slice_mut,
                    from_f32
                )
            }
            (HostValue::Real(tensor), NumericDType::F64) => {
                real!(
                    tensor.as_f64_slice().unwrap(),
                    materialize_f64,
                    f64,
                    as_f64_slice_mut,
                    new
                )
            }
            (HostValue::Complex(tensor), NumericDType::F32) => {
                complex!(
                    tensor.as_f32_slice().unwrap(),
                    materialize_f32,
                    f32,
                    F32,
                    ExactHostComplexTensorAllocation::set_f32
                )
            }
            (HostValue::Complex(tensor), NumericDType::F64) => {
                complex!(
                    tensor.as_f64_slice().unwrap(),
                    materialize_f64,
                    f64,
                    F64,
                    |out: &mut ExactHostComplexTensorAllocation, i, ComplexElement(re, im)| out
                        .set(i, re, im)
                )
            }
            _ => {
                return Err(deep_learning_error(
                    function,
                    "image centering requires floating execution data",
                ))
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_builtins::DeepLearningInputKind;

    #[test]
    fn complex_centering_preserves_batch_first_physical_order() {
        let shape = vec![2, 2, 1, 2];
        let axes = AxisPlan::for_input("BSSC", DeepLearningInputKind::Image2d, &shape).unwrap();
        let data = HostValue::Complex(
            ComplexTensor::from_f32(
                (0..8)
                    .map(|index| (index as f32, index as f32 + 10.0))
                    .collect(),
                shape.clone(),
            )
            .unwrap(),
        );
        let mean = Value::ComplexTensor(
            ComplexTensor::new(vec![(1.0, -2.0), (3.0, 4.0)], vec![1, 1, 2]).unwrap(),
        );
        let dimension = Value::string("auto");
        let plan = FixedMean::admit(&mean, &dimension, &axes, true, "test").unwrap();
        let HostValue::Complex(output) =
            futures::executor::block_on(plan.apply(data, None, "test")).unwrap()
        else {
            panic!("complex image domain must be kept")
        };
        assert_eq!(output.shape(), shape);
        assert_eq!(
            output.as_f32_slice().unwrap(),
            &[
                ComplexElement(-1.0, 12.0),
                ComplexElement(0.0, 13.0),
                ComplexElement(1.0, 14.0),
                ComplexElement(2.0, 15.0),
                ComplexElement(1.0, 10.0),
                ComplexElement(2.0, 11.0),
                ComplexElement(3.0, 12.0),
                ComplexElement(4.0, 13.0),
            ]
        );
    }
}
