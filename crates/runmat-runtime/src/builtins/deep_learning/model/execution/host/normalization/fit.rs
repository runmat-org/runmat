//! Fit image statistics without materializing batches or expanded statistics.

use runmat_value::{ExactHostTensorAllocation, NumericDType, NumericScalar, Tensor, Value};

use crate::builtins::deep_learning::{deep_learning_error, model::plan::axes::AxisPlan};
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, HostAllocationError, HostAllocationPlan,
        HostAllocationReceipt,
    },
    RuntimeContext,
};
use crate::BuiltinResult;

use super::image_axes::{image_axes, valid_rescaling_range, StatisticDimensions as D};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::builtins::deep_learning) enum ImageFitKind {
    Mean,
    Range,
}

#[derive(Debug)]
pub(in crate::builtins::deep_learning) enum FittedImageStatistics {
    Mean(Tensor),
    Range { minimum: Tensor, maximum: Tensor },
}

impl FittedImageStatistics {
    pub fn fields(&self) -> [Option<(&'static str, &Tensor)>; 2] {
        match self {
            Self::Mean(mean) => [Some(("Mean", mean)), None],
            Self::Range { minimum, maximum } => [Some(("Min", minimum)), Some(("Max", maximum))],
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::builtins::deep_learning) struct ImageStatisticsFit {
    physical_shape: [usize; 4],
    physical_rank: usize,
    geometry: [(usize, usize); 4],
    kept: [bool; 4],
    statistics_shape: [usize; 3],
    statistics_rank: usize,
    groups: usize,
    samples_per_group: usize,
    precision: NumericDType,
    kind: ImageFitKind,
}

impl ImageStatisticsFit {
    pub fn admit(
        dimension: &Value,
        axes: &AxisPlan,
        precision: NumericDType,
        kind: ImageFitKind,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        if !matches!(precision, NumericDType::F32 | NumericDType::F64) {
            return Err(deep_learning_error(
                function,
                "image statistic fitting requires floating execution data",
            ));
        }
        let geometry = image_axes(axes, function)?;
        let [height, width, channels, batches] = geometry.map(|(extent, _)| extent);
        if [height, width, channels, batches].contains(&0) {
            return Err(deep_learning_error(
                function,
                "cannot fit image statistics without training observations",
            ));
        }
        let (kept, statistics_shape, statistics_rank) = match D::parse(dimension, function)? {
            D::All => ([false; 4], [1, 1, 1], 2),
            D::Auto | D::Channel => ([false, false, true, false], [1, 1, channels], 3),
            D::Element => ([true, true, true, false], [height, width, channels], 3),
        };
        let mut physical_shape = [1; 4];
        let physical_rank = axes.shape().len();
        physical_shape[..physical_rank].copy_from_slice(axes.shape());
        let groups = statistics_shape.iter().product::<usize>(); // Subproduct of an admitted, nonempty shape.
        let samples_per_group = axes.element_count() / groups;
        debug_assert_eq!(groups * samples_per_group, axes.element_count());
        Ok(Self {
            physical_shape,
            physical_rank,
            geometry,
            kept,
            statistics_shape,
            statistics_rank,
            groups,
            samples_per_group,
            precision,
            kind,
        })
    }

    fn source_offset(&self, mut index: usize, kept: bool) -> usize {
        let mut offset = 0;
        for ((extent, stride), is_kept) in self.geometry.into_iter().zip(self.kept) {
            if is_kept == kept {
                offset += (index % extent) * stride;
                index /= extent;
            }
        }
        offset
    }

    /// Called only after the trainer admits its input, target, and loss.
    /// One input buffer is shared with the minibatch owner; each element is
    /// visited once and the only size-dependent allocations are the statistics.
    pub async fn fit(
        self,
        input: &Tensor,
        runtime: Option<&RuntimeContext>,
        function: &'static str,
    ) -> BuiltinResult<FittedImageStatistics> {
        if input.shape() != &self.physical_shape[..self.physical_rank]
            || input.numeric_dtype() != self.precision
        {
            return Err(deep_learning_error(
                function,
                "prepared predictors differ from admitted image statistics geometry",
            ));
        }
        let active = crate::context::legacy::active();
        let runtime = runtime.or(active.as_ref());
        let allocation = |source| {
            host_allocation_runtime_error(
                runtime,
                "RunMat:deepLearning:ImageNormalization",
                format!("{function}: could not allocate fitted image statistics"),
                source,
            )
        };
        let shape = &self.statistics_shape[..self.statistics_rank];
        let retained = HostAllocationPlan::retained_tensor_bytes(self.precision, shape)
            .map_err(allocation)?
            .checked_mul(if self.kind == ImageFitKind::Range {
                2
            } else {
                1
            })
            .ok_or_else(|| allocation(HostAllocationError::Overflow))?;
        let receipt = HostAllocationReceipt::admit(
            runtime,
            HostAllocationPlan::new(0, retained).map_err(allocation)?,
        )
        .map_err(allocation)?;
        let owner = receipt.as_ref().zip(runtime);
        let allocate = || match owner {
            Some((receipt, runtime)) => Ok(StatisticsOutput::Managed(
                receipt
                    .exact_output_tensor(runtime, self.precision, shape)
                    .map_err(allocation)?,
            )),
            None => StatisticsOutput::ordinary(self.precision, self.groups, function),
        };
        let mut first = allocate()?;
        let mut second = if self.kind == ImageFitKind::Range {
            Some(allocate()?)
        } else {
            None
        };
        let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
        let mut work = 0;
        let quantum = cooperation
            .as_ref()
            .and_then(|budget| budget.remaining_until_turn())
            .map_or(4096, |remaining| remaining.get().min(4096));
        for group in 0..self.groups {
            let base = self.source_offset(group, true);
            let mut accumulator = ScaledMean::default();
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for sample in 0..self.samples_per_group {
                let offset = base + self.source_offset(sample, false);
                let value = input
                    .numeric_value_at(offset)
                    .expect("admitted image coordinate")
                    .materialize_f64();
                if self.kind == ImageFitKind::Mean {
                    accumulator.push(value);
                } else {
                    if !value.is_finite() {
                        return Err(deep_learning_error(
                            function,
                            "fitting image rescaling requires finite predictors",
                        ));
                    }
                    lo = lo.min(value);
                    hi = hi.max(value);
                }
                work += 1;
                if work == quantum {
                    if let Some(cooperation) = &mut cooperation {
                        cooperation
                            .checkpoint(work)
                            .await
                            .map_err(|error| error.into_runtime_error_in_context(runtime))?;
                    }
                    if let Some((receipt, runtime)) = owner {
                        receipt.checkpoint(runtime).map_err(allocation)?;
                    }
                    work = 0;
                }
            }
            if let Some(second) = &mut second {
                if !valid_rescaling_range(
                    NumericScalar::F64(lo),
                    NumericScalar::F64(hi),
                    self.precision,
                ) {
                    return Err(deep_learning_error(function, "fitted image rescaling requires a finite, strictly positive range in each statistics group"));
                }
                first.write(group, lo, self.precision);
                second.write(group, hi, self.precision);
            } else {
                first.write(
                    group,
                    accumulator.mean(self.samples_per_group),
                    self.precision,
                );
            }
        }
        if let Some(cooperation) = &mut cooperation {
            cooperation
                .checkpoint(work)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        if let Some((receipt, runtime)) = owner {
            receipt.checkpoint(runtime).map_err(allocation)?;
        }
        let finish = |output| match output {
            StatisticsOutput::Managed(output) => output
                .into_tensor()
                .map_err(|source| allocation(source.into())),
            StatisticsOutput::Single(values) => Tensor::from_f32(values, shape.to_vec())
                .map_err(|source| deep_learning_error(function, source)),
            StatisticsOutput::Double(values) => Tensor::new(values, shape.to_vec())
                .map_err(|source| deep_learning_error(function, source)),
        };
        let first = finish(first)?;
        Ok(match second {
            Some(second) => FittedImageStatistics::Range {
                minimum: first,
                maximum: finish(second)?,
            },
            None => FittedImageStatistics::Mean(first),
        })
    }
}

/// Compensate rounding within a scale that grows with the largest magnitude.
/// Finite input stays finite even when an unscaled sum would overflow.
/// Nonfinite samples follow the usual IEEE mean propagation.
#[derive(Default)]
struct ScaledMean {
    scale: f64,
    sum: f64,
    correction: f64,
    nonfinite: Option<f64>,
}

impl ScaledMean {
    fn push(&mut self, value: f64) {
        if !value.is_finite() {
            self.nonfinite = Some(self.nonfinite.map_or(value, |previous| previous + value));
            return;
        }
        if self.nonfinite.is_some() || value == 0.0 {
            return;
        }
        if value.abs() > self.scale {
            let ratio = self.scale / value.abs();
            self.sum *= ratio;
            self.correction *= ratio;
            self.scale = value.abs();
        }
        let value = value / self.scale;
        let next = self.sum + value;
        self.correction += if self.sum.abs() >= value.abs() {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.sum = next;
    }

    fn mean(self, count: usize) -> f64 {
        self.nonfinite.unwrap_or_else(|| {
            ((self.sum + self.correction) / count as f64).clamp(-1.0, 1.0) * self.scale
        })
    }
}

enum StatisticsOutput {
    Managed(ExactHostTensorAllocation),
    Single(Vec<f32>),
    Double(Vec<f64>),
}

impl StatisticsOutput {
    fn ordinary(dtype: NumericDType, len: usize, function: &'static str) -> BuiltinResult<Self> {
        fn reserve<T>(len: usize, function: &'static str) -> BuiltinResult<Vec<T>> {
            let mut values = Vec::new();
            values.try_reserve_exact(len).map_err(|_| {
                deep_learning_error(function, "could not reserve fitted image statistics")
            })?;
            Ok(values)
        }
        match dtype {
            NumericDType::F32 => reserve(len, function).map(Self::Single),
            NumericDType::F64 => reserve(len, function).map(Self::Double),
            _ => unreachable!("admitted floating image precision"),
        }
    }

    fn write(&mut self, index: usize, mean: f64, dtype: NumericDType) {
        match self {
            Self::Managed(output) if dtype == NumericDType::F32 => {
                output.as_f32_slice_mut().expect("single Mean")[index] = mean as f32;
            }
            Self::Managed(output) => {
                output.as_f64_slice_mut().expect("double Mean")[index] = mean;
            }
            Self::Single(values) => values.push(mean as f32),
            Self::Double(values) => values.push(mean),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_builtins::DeepLearningInputKind;

    #[test]
    fn image_mean_fit_groups_by_semantic_axis_not_physical_order() {
        let shape = vec![3, 2, 2, 2];
        let axes = AxisPlan::for_input("BSSC", DeepLearningInputKind::Image2d, &shape).unwrap();
        let mut data = Vec::new();
        for channel in 0..2 {
            for width in 0..2 {
                for height in 0..2 {
                    for batch in 0..3 {
                        data.push((channel * 100 + width * 10 + height + batch * 2) as f64);
                    }
                }
            }
        }
        let input = Tensor::new(data, shape).unwrap();
        for (dimension, shape, expected) in [
            ("auto", vec![1, 1, 2], vec![7.5, 107.5]),
            ("channel", vec![1, 1, 2], vec![7.5, 107.5]),
            ("all", vec![1, 1], vec![57.5]),
            (
                "element",
                vec![2, 2, 2],
                vec![2., 3., 12., 13., 102., 103., 112., 113.],
            ),
        ] {
            let plan = ImageStatisticsFit::admit(
                &Value::string(dimension),
                &axes,
                NumericDType::F64,
                ImageFitKind::Mean,
                "test",
            )
            .unwrap();
            let FittedImageStatistics::Mean(mean) =
                futures::executor::block_on(plan.fit(&input, None, "test")).unwrap()
            else {
                panic!("fitted Mean")
            };
            assert_eq!(mean.shape(), shape);
            let got = mean.as_f64_slice().unwrap();
            assert_eq!(got.len(), expected.len());
            for (&got, want) in got.iter().zip(expected) {
                assert!(
                    (got - want).abs() <= want * f64::EPSILON * 2.0,
                    "{got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn image_rescaling_fit_keeps_paired_extrema_in_semantic_axis_order() {
        let shape = vec![3, 2, 2, 2];
        let axes = AxisPlan::for_input("BSSC", DeepLearningInputKind::Image2d, &shape).unwrap();
        let mut data = Vec::new();
        for channel in 0..2 {
            for width in 0..2 {
                for height in 0..2 {
                    for batch in 0..3 {
                        data.push((channel * 100 + width * 10 + height + batch * 2) as f32);
                    }
                }
            }
        }
        let input = Tensor::from_f32(data, shape.clone()).unwrap();
        for (dimension, expected_shape, lo, hi) in [
            ("auto", vec![1, 1, 2], vec![0., 100.], vec![15., 115.]),
            ("channel", vec![1, 1, 2], vec![0., 100.], vec![15., 115.]),
            ("all", vec![1, 1], vec![0.], vec![115.]),
            (
                "element",
                vec![2, 2, 2],
                vec![0., 1., 10., 11., 100., 101., 110., 111.],
                vec![4., 5., 14., 15., 104., 105., 114., 115.],
            ),
        ] {
            let plan = ImageStatisticsFit::admit(
                &Value::string(dimension),
                &axes,
                NumericDType::F32,
                ImageFitKind::Range,
                "test",
            )
            .unwrap();
            let FittedImageStatistics::Range { minimum, maximum } =
                futures::executor::block_on(plan.fit(&input, None, "test")).unwrap()
            else {
                panic!("fitted Min and Max")
            };
            for (statistic, values) in [(minimum, lo), (maximum, hi)] {
                assert_eq!(statistic.shape(), expected_shape);
                assert_eq!(statistic.as_f32_slice(), Some(values.as_slice()));
            }
        }
        let plan = ImageStatisticsFit::admit(
            &Value::string("auto"),
            &axes,
            NumericDType::F32,
            ImageFitKind::Range,
            "test",
        )
        .unwrap();
        let constant = Tensor::from_f32(vec![1.; input.len()], shape).unwrap();
        let error = futures::executor::block_on(plan.fit(&constant, None, "test")).unwrap_err();
        assert!(error.message().contains("strictly positive range"));
    }

    #[test]
    fn image_mean_fit_handles_finite_values_that_overflow_an_unscaled_sum() {
        let mut mean = ScaledMean::default();
        for value in [f64::MAX, f64::MAX, -f64::MAX] {
            mean.push(value);
        }
        assert!((mean.mean(3) / (f64::MAX / 3.0) - 1.0).abs() <= f64::EPSILON);
        let mut mean = ScaledMean::default();
        mean.push(f64::INFINITY);
        mean.push(-f64::INFINITY);
        assert!(mean.mean(2).is_nan());
    }

    #[test]
    fn image_mean_fit_charges_its_retained_output_before_scanning() {
        use crate::context::{
            host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
            RuntimeParallelService, RuntimeServicePorts,
        };
        use std::rc::Rc;

        struct Managed(ManagedHostEffectLedger);
        impl RuntimeParallelService for Managed {
            fn supports(&self, _: ParallelCapability) -> bool {
                false
            }
            fn placement_resources(&self) -> RuntimeParallelResources {
                let snapshot = self.0.snapshot();
                RuntimeParallelResources {
                    memory_available_bytes: Some(snapshot.free_bytes()),
                    epoch: snapshot.epoch,
                    ..RuntimeParallelResources::default()
                }
            }
            fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
                Some(self.0.clone())
            }
        }
        let axes = AxisPlan::for_input("", DeepLearningInputKind::Image2d, &[2, 1, 2, 2]).unwrap();
        let input =
            Tensor::from_f32(vec![1., 5., 3., 7., 1., 5., 3., 7.], axes.shape().to_vec()).unwrap();
        let bytes_per_stat =
            HostAllocationPlan::retained_tensor_bytes(NumericDType::F32, &[1, 1, 2]).unwrap();
        for (kind, fields) in [(ImageFitKind::Mean, 1), (ImageFitKind::Range, 2)] {
            let plan = ImageStatisticsFit::admit(
                &Value::string("channel"),
                &axes,
                NumericDType::F32,
                kind,
                "test",
            )
            .unwrap();
            let retained = bytes_per_stat * fields;
            for bytes in [retained - 1, retained] {
                let ledger = ManagedHostEffectLedger::new(bytes);
                let context =
                    RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                        .with_service_ports(
                            RuntimeServicePorts::default()
                                .with_parallel(Rc::new(Managed(ledger.clone()))),
                        );
                let result = futures::executor::block_on(plan.fit(&input, Some(&context), "test"));
                if bytes < retained {
                    let error = result.unwrap_err();
                    assert_eq!(
                        error.identifier(),
                        Some("RunMat:deepLearning:ImageNormalization")
                    );
                } else {
                    let fitted = result.unwrap();
                    assert_eq!(
                        fitted.fields().into_iter().flatten().count(),
                        fields as usize
                    );
                    assert_eq!(ledger.snapshot().live_claimed_bytes, retained);
                    drop(fitted);
                }
                assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
            }
        }
    }
}
