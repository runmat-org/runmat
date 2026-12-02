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

use super::image_axes::{image_axes, valid_rescaling_range, StatisticDimensions as D};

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
        // Trailing singleton dimensions beyond the third do not change the size.
        let rank = shape
            .iter()
            .rposition(|&extent| extent != 1)
            .map_or(0, |last| last + 1)
            .max(3.min(shape.len()));
        let shape = &shape[..rank];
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
    offset: ImageStatistic<'a>,
    scale: Option<ImageScale<'a>>,
}

#[derive(Clone, Copy)]
enum ImageScale<'a> {
    Deviation(ImageStatistic<'a>),
    Rescale {
        max: ImageStatistic<'a>,
        symmetric: bool,
    },
}

impl<'a> FixedImageNormalization<'a> {
    pub fn centered(mean: ImageStatistic<'a>, deviation: Option<ImageStatistic<'a>>) -> Self {
        Self {
            offset: mean,
            scale: deviation.map(ImageScale::Deviation),
        }
    }

    pub fn rescaled(
        min: ImageStatistic<'a>,
        max: ImageStatistic<'a>,
        symmetric: bool,
        dtype: NumericDType,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        // Check each distinct statistic pair once, without traversing the
        // batch axis or materializing a broadcast of either statistic.
        let shape = std::array::from_fn::<_, 3, _>(|axis| {
            if min.stat_strides[axis] != 0 || max.stat_strides[axis] != 0 {
                min.input_geometry[axis].0
            } else {
                1
            }
        });
        // Read canonical statistic coordinates directly. An empty input
        // batch can have subsequent physical strides equal to zero.
        let index = |coords: [usize; 3], stat: &ImageStatistic<'_>| {
            coords
                .into_iter()
                .zip(stat.stat_strides)
                .map(|(c, stride)| c * stride)
                .sum::<usize>()
        };
        for c in 0..shape[2] {
            for w in 0..shape[1] {
                for h in 0..shape[0] {
                    let coordinates = [h, w, c];
                    let lower = ImageStatistic::read(min.value, index(coordinates, &min)).0;
                    let upper = ImageStatistic::read(max.value, index(coordinates, &max)).0;
                    if !valid_rescaling_range(lower, upper, dtype) {
                        return Err(deep_learning_error(function,
                            "image rescaling requires a finite, strictly positive Max-Min in the predictor precision",
                        ));
                    }
                }
            }
        }
        Ok(Self {
            offset: min,
            scale: Some(ImageScale::Rescale { max, symmetric }),
        })
    }

    /// The trace pins only the statistics used by the derivative.
    pub fn adjoint(
        &self,
        axes: &AxisPlan,
        dtype: NumericDType,
        complex: bool,
    ) -> Option<ScaleAdjoint> {
        self.scale.map(|scale| {
            let mut shape = [1; 4];
            let rank = axes.shape().len();
            shape[..rank].copy_from_slice(axes.shape());
            ScaleAdjoint {
                scale: match scale {
                    ImageScale::Deviation(statistic) => {
                        SavedScale::Deviation(SavedStatistic::new(statistic))
                    }
                    ImageScale::Rescale { max, symmetric } => SavedScale::Rescale {
                        min: SavedStatistic::new(self.offset),
                        max: SavedStatistic::new(max),
                        symmetric,
                    },
                },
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
                format!("{function}: could not allocate normalized images"),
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
        if complex && matches!(self.scale, Some(ImageScale::Rescale { .. })) {
            return Err(deep_learning_error(
                function,
                "image rescaling requires real predictors",
            ));
        }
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
                    let offset = self.offset.statistic(i).0.$scalar();
                    let centered = $src[i] - offset;
                    match self.scale {
                        None => centered,
                        Some(ImageScale::Deviation(scale)) => {
                            centered / scale.statistic(i).0.$scalar()
                        }
                        Some(ImageScale::Rescale { max, symmetric }) => {
                            let span = max.statistic(i).0.$scalar() - offset;
                            if symmetric {
                                (2.0 * centered) / span - 1.0
                            } else {
                                centered / span
                            }
                        }
                    }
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
                    let (a, b) = self.offset.statistic(i);
                    let centered =
                        ComplexElement(re - a.$scalar(), b.map_or(im, |b| im - b.$scalar()));
                    match self.scale {
                        None => centered,
                        Some(ImageScale::Deviation(scale)) => {
                            let divisor = scale.statistic(i).0.$scalar();
                            ComplexElement(centered.0 / divisor, centered.1 / divisor)
                        }
                        _ => unreachable!("rescale admission requires real predictors"),
                    }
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

struct SavedStatistic {
    value: Value,
    stat_strides: [usize; 3],
    input_geometry: [(usize, usize); 3],
}

impl SavedStatistic {
    fn new(stat: ImageStatistic<'_>) -> Self {
        Self {
            value: stat.value.clone(),
            stat_strides: stat.stat_strides,
            input_geometry: stat.input_geometry,
        }
    }

    fn at(&self, index: usize) -> NumericScalar {
        ImageStatistic {
            value: &self.value,
            stat_strides: self.stat_strides,
            input_geometry: self.input_geometry,
        }
        .statistic(index)
        .0
    }
}

enum SavedScale {
    Deviation(SavedStatistic),
    Rescale {
        min: SavedStatistic,
        max: SavedStatistic,
        symmetric: bool,
    },
}

/// Adjoint of the fixed normalization scale. The forward trace owns the
/// immutable statistics and their physical H/W/C mapping.
pub(in crate::builtins::deep_learning) struct ScaleAdjoint {
    scale: SavedScale,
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
                "image normalization adjoint differs from the saved shape or precision",
            ));
        }
        let active = crate::context::legacy::active();
        let runtime = runtime.or(active.as_ref());
        let allocation = |source| {
            host_allocation_runtime_error(
                runtime,
                "RunMat:deepLearning:ImageNormalization",
                format!("{function}: could not allocate image normalization gradient"),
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
        let reserve =
            |_| deep_learning_error(function, "could not reserve image normalization gradient");
        macro_rules! scaled {
            ($value:expr, $index:expr, $cast:ident) => {
                match &self.scale {
                    SavedScale::Deviation(stat) => $value / stat.at($index).$cast(),
                    SavedScale::Rescale {
                        min,
                        max,
                        symmetric,
                    } => {
                        let span = max.at($index).$cast() - min.at($index).$cast();
                        if *symmetric {
                            (2.0 * $value) / span
                        } else {
                            $value / span
                        }
                    }
                }
            };
        }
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
                    |i: usize| scaled!(src[i], i, materialize_f32),
                    Real
                )
            }
            (HostValue::Real(tensor), NumericDType::F64) => {
                let src = tensor.as_f64_slice().expect("double gradient");
                write!(
                    real,
                    as_f64_slice_mut,
                    |values| Tensor::new(values, shape.to_vec()),
                    |i: usize| scaled!(src[i], i, materialize_f64),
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
                        let SavedScale::Deviation(stat) = &self.scale else {
                            unreachable!("complex zscore adjoint")
                        };
                        let scale = stat.at(i).materialize_f32();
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
                        let SavedScale::Deviation(stat) = &self.scale else {
                            unreachable!("complex zscore adjoint")
                        };
                        let scale = stat.at(i).materialize_f64();
                        ComplexElement(src[i].0 / scale, src[i].1 / scale)
                    },
                    Complex
                )
            }
            _ => {
                return Err(deep_learning_error(
                    function,
                    "image normalization gradient must be floating",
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
        let plan = FixedImageNormalization::centered(
            ImageStatistic::admit(&mean, &dimension, &axes, true, "Mean", "test").unwrap(),
            None,
        );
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
