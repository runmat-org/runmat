//! Apply fixed image statistics and their input adjoint in the predictor's precision.

use runmat_value::{
    ComplexElement, ComplexStorage, ComplexTensor, ExactHostComplexTensorAllocation, NumericDType,
    NumericScalar, Tensor, Value,
};

use crate::builtins::deep_learning::{
    deep_learning_error, model::execution::host::network::HostValue, model::plan::axes::AxisPlan,
};
use crate::context::{
    host_allocation::{host_allocation_runtime_error, HostAllocationPlan, HostAllocationReceipt},
    RuntimeContext,
};
use crate::BuiltinResult;

use super::image_axes::{image_axes, StatisticDimensions as D};

#[derive(Clone, Copy)]
pub(in crate::builtins::deep_learning) struct ImageStatistic<'a> {
    value: &'a Value,
    stat_strides: [usize; 3],
    // Per H/W/C label in physical input order. Each tuple gives extent and
    // column-major stride; absent channel is a singleton.
    input_geometry: [(usize, usize); 3],
}

impl<'a> ImageStatistic<'a> {
    /// Plan against the exact input, without reading or expanding statistics.
    pub fn admit(
        value: &'a Value,
        dimension: &Value,
        axes: &AxisPlan,
        complex_input: bool,
        property: &'static str,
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
                    format!("image {property} must contain host numeric data"),
                ))
            }
        };
        if complex && !complex_input {
            return Err(deep_learning_error(
                function,
                format!("complex image {property} is not supported for this input domain"),
            ));
        }
        let [height_axis, width_axis, channel_axis, _] = image_axes(axes, function)?;
        let input_geometry = [height_axis, width_axis, channel_axis];
        let [height, width, channels] = input_geometry.map(|(extent, _)| extent);
        let dimension = D::parse(dimension, function)?;
        let stat_strides = match shape {
            [1, 1] | [1, 1, 1] => [0, 0, 0],
            [1, 1, c] if *c == channels && matches!(dimension, D::Auto | D::Channel) => [0, 0, 1],
            [h, w]
                if channels == 1
                    && *h == height
                    && *w == width
                    && matches!(dimension, D::Auto | D::Element) =>
            {
                [1, height, 0]
            }
            [h, w, c]
                if *h == height
                    && *w == width
                    && *c == channels
                    && matches!(dimension, D::Auto | D::Element) =>
            {
                let plane = height.checked_mul(width).ok_or_else(|| {
                    deep_learning_error(function, format!("image {property} geometry overflows"))
                })?;
                [1, height, plane]
            }
            _ => {
                return Err(deep_learning_error(
                    function,
                    format!(
                        "image {property} shape differs from InputSize or NormalizationDimension"
                    ),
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
        Self::read(self.value, offset)
    }

    fn read(value: &Value, offset: usize) -> (NumericScalar, Option<NumericScalar>) {
        match value {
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

    pub fn require_positive_deviation(
        &self,
        dtype: NumericDType,
        function: &'static str,
    ) -> BuiltinResult<()> {
        let len = match self.value {
            Value::Tensor(tensor) => tensor.len(),
            _ => 1,
        };
        for index in 0..len {
            let (value, complex) = Self::read(self.value, index);
            let deviation = match dtype {
                NumericDType::F32 => f64::from(value.materialize_f32()),
                _ => value.materialize_f64(),
            };
            if complex.is_some() || !deviation.is_finite() || deviation <= 0.0 {
                return Err(deep_learning_error(function,
                    "image zscore requires finite positive StandardDeviation in the predictor precision",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(in crate::builtins::deep_learning) struct FixedImageNormalization<'a> {
    pub mean: ImageStatistic<'a>,
    pub deviation: Option<ImageStatistic<'a>>,
}

impl FixedImageNormalization<'_> {
    /// Mean and deviation are fixed, not learnable. A zscore trace only pins
    /// the divisor and its admitted physical index mapping.
    pub fn adjoint(
        &self,
        axes: &AxisPlan,
        dtype: NumericDType,
        complex: bool,
    ) -> Option<ScaleAdjoint> {
        self.deviation.map(|statistic| {
            let mut shape = [1; 4];
            let rank = axes.shape().len();
            shape[..rank].copy_from_slice(axes.shape());
            ScaleAdjoint {
                deviation: statistic.value.clone(),
                stat_strides: statistic.stat_strides,
                input_geometry: statistic.input_geometry,
                shape,
                rank,
                dtype,
                complex,
            }
        })
    }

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
                let produce = |i: usize| {
                    let centered = $src[i] - self.mean.statistic(i).0.$scalar();
                    self.deviation
                        .map_or(centered, |scale| centered / scale.statistic(i).0.$scalar())
                };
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
                    let (a, b) = self.mean.statistic(i);
                    let centered =
                        ComplexElement(re - a.$scalar(), b.map_or(im, |b| im - b.$scalar()));
                    self.deviation.map_or(centered, |scale| {
                        let divisor = scale.statistic(i).0.$scalar();
                        ComplexElement(centered.0 / divisor, centered.1 / divisor)
                    })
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

/// Adjoint of division by a real, fixed statistic. The forward trace owns the
/// same immutable scalar/payload and the same H/W/C mapping.
pub(in crate::builtins::deep_learning) struct ScaleAdjoint {
    deviation: Value,
    stat_strides: [usize; 3],
    input_geometry: [(usize, usize); 3],
    shape: [usize; 4],
    rank: usize,
    dtype: NumericDType,
    complex: bool,
}

impl ScaleAdjoint {
    pub fn apply(
        &self,
        gradient: HostValue,
        runtime: Option<&RuntimeContext>,
        function: &'static str,
    ) -> BuiltinResult<HostValue> {
        let (dtype, shape, len, complex) = match &gradient {
            HostValue::Real(tensor) => {
                (tensor.numeric_dtype(), tensor.shape(), tensor.len(), false)
            }
            HostValue::Complex(tensor) => {
                (tensor.numeric_dtype(), tensor.shape(), tensor.len(), true)
            }
        };
        if dtype != self.dtype || complex != self.complex || shape != &self.shape[..self.rank] {
            return Err(deep_learning_error(
                function,
                "image zscore adjoint differs from the saved shape or precision",
            ));
        }
        let active = crate::context::legacy::active();
        let runtime = runtime.or(active.as_ref());
        let allocation = |source| {
            host_allocation_runtime_error(
                runtime,
                "RunMat:deepLearning:ImageNormalization",
                format!("{function}: could not allocate image zscore gradient"),
                source,
            )
        };
        let retained = if complex {
            HostAllocationPlan::retained_complex_tensor_bytes(dtype, shape)
        } else {
            HostAllocationPlan::retained_tensor_bytes(dtype, shape)
        }
        .map_err(allocation)?;
        let receipt = HostAllocationReceipt::admit(
            runtime,
            HostAllocationPlan::new(0, retained).map_err(allocation)?,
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
        let deviation = ImageStatistic {
            value: &self.deviation,
            stat_strides: self.stat_strides,
            input_geometry: self.input_geometry,
        };
        macro_rules! fill {
            ($write:expr) => {{
                for start in (0..len).step_by(4096) {
                    check()?;
                    for i in start..start.saturating_add(4096).min(len) {
                        ($write)(i);
                    }
                }
                check()?;
            }};
        }
        let reserve = |_| deep_learning_error(function, "could not reserve image zscore gradient");
        macro_rules! write {
            ($prepare:expr, $destination:ident, $from:expr, $produce:expr, $variant:ident) => {{
                let produce = $produce;
                let out = if let Some((receipt, runtime)) = owner {
                    let mut output = ($prepare)(receipt, runtime)?;
                    let data = output
                        .$destination()
                        .expect("admitted image gradient dtype");
                    fill!(|i| data[i] = produce(i));
                    output
                        .into_tensor()
                        .map_err(|source| allocation(source.into()))?
                } else {
                    let mut data = Vec::new();
                    data.try_reserve_exact(len).map_err(reserve)?;
                    fill!(|i| data.push(produce(i)));
                    ($from)(data).map_err(|source| deep_learning_error(function, source))?
                };
                HostValue::$variant(out)
            }};
        }
        let real = |receipt: &HostAllocationReceipt, runtime: &RuntimeContext| {
            receipt
                .exact_output_tensor(runtime, dtype, shape)
                .map_err(allocation)
        };
        let complex = |receipt: &HostAllocationReceipt, runtime: &RuntimeContext| {
            receipt
                .with_output_allocation(runtime, |permit| {
                    ExactHostComplexTensorAllocation::new(dtype, shape, permit)
                })
                .map_err(allocation)
        };
        Ok(match (&gradient, dtype) {
            (HostValue::Real(tensor), NumericDType::F32) => {
                let src = tensor.as_f32_slice().expect("single gradient");
                write!(
                    real,
                    as_f32_slice_mut,
                    |values| Tensor::from_f32(values, shape.to_vec()),
                    |i: usize| src[i] / deviation.statistic(i).0.materialize_f32(),
                    Real
                )
            }
            (HostValue::Real(tensor), NumericDType::F64) => {
                let src = tensor.as_f64_slice().expect("double gradient");
                write!(
                    real,
                    as_f64_slice_mut,
                    |values| Tensor::new(values, shape.to_vec()),
                    |i: usize| src[i] / deviation.statistic(i).0.materialize_f64(),
                    Real
                )
            }
            (HostValue::Complex(tensor), NumericDType::F32) => {
                let src = tensor.as_f32_slice().expect("complex single gradient");
                write!(
                    complex,
                    as_complex_f32_slice_mut,
                    |values: Vec<ComplexElement<f32>>| ComplexTensor::from_complex_storage(
                        ComplexStorage::F32(values.into()),
                        shape.to_vec()
                    ),
                    |i: usize| {
                        let scale = deviation.statistic(i).0.materialize_f32();
                        ComplexElement(src[i].0 / scale, src[i].1 / scale)
                    },
                    Complex
                )
            }
            (HostValue::Complex(tensor), NumericDType::F64) => {
                let src = tensor.as_f64_slice().expect("complex double gradient");
                write!(
                    complex,
                    as_complex_f64_slice_mut,
                    |values: Vec<ComplexElement<f64>>| ComplexTensor::from_complex_storage(
                        ComplexStorage::F64(values.into()),
                        shape.to_vec()
                    ),
                    |i: usize| {
                        let scale = deviation.statistic(i).0.materialize_f64();
                        ComplexElement(src[i].0 / scale, src[i].1 / scale)
                    },
                    Complex
                )
            }
            _ => {
                return Err(deep_learning_error(
                    function,
                    "image zscore gradient must be floating",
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
        let plan = FixedImageNormalization {
            mean: ImageStatistic::admit(&mean, &dimension, &axes, true, "Mean", "test").unwrap(),
            deviation: None,
        };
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
