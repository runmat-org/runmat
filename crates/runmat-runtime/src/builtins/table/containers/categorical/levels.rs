//! Read nominal dictionaries and aggregate their physical observation codes.

use super::*;
use crate::context::host_allocation::{
    host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError, HostAllocationPlan,
    HostAllocationPolicy, HostAllocationReceipt, HostTypedWorkspace,
};
use crate::context::RuntimeContext;
use crate::execution::{object::replacement, CpuCooperationBudget, RootedValue};

pub(in crate::builtins::table) async fn nominal_levels(
    runtime: Option<&RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    let mut work = LevelRead::capture(runtime)?;
    let source = work.root(value)?;
    let (object, labels) = work.view(&source, "getlevels").await?;
    let levels = labels.dictionary_len();
    let codes = work
        .tensor(
            2,
            levels,
            |axis| [1, levels][axis],
            async |data, work| {
                for (index, code) in data.iter_mut().enumerate() {
                    *code = (index + 1) as f64;
                    work.completed().await?;
                }
                Ok(())
            },
        )
        .await?;
    let codes = work.root(Value::Tensor(codes))?;
    let mut output = object.clone();
    let update = std::iter::once(("Codes", codes.value()));
    let allocation = |_, error| work.allocation(error);
    if let Some((runtime, captured)) = work.runtime.zip(work.captured.as_ref()) {
        replacement::replace_properties_captured(
            runtime,
            captured,
            &mut output,
            update,
            allocation,
            invalid_variable,
        )?;
    } else {
        replacement::replace_properties(None, &mut output, update, allocation, invalid_variable)?;
    }
    work.root(Value::Object(output))
}

pub(in crate::builtins::table) async fn nominal_level_counts(
    runtime: Option<&RuntimeContext>,
    value: Value,
    dimension: Option<&Value>,
) -> BuiltinResult<RootedValue> {
    let mut work = LevelRead::capture(runtime)?;
    let source = work.root(value)?;
    let (_, labels) = work.view(&source, "levelcounts").await?;
    let dimensions = labels.shape();
    let extent = |axis| match dimensions {
        [length] => {
            if axis == 1 {
                *length
            } else {
                1
            }
        }
        _ => dimensions.get(axis).copied().unwrap_or(1),
    };
    let rank = dimensions.len().max(2);
    let dim = match dimension {
        Some(dimension) => {
            if !matches!(dimension, Value::Num(_))
                && !matches!(dimension, Value::Tensor(tensor) if matches!(tensor.numeric_dtype(), NumericDType::F32 | NumericDType::F64))
            {
                return Err(invalid_argument(
                    "levelcounts: dim must be a positive single or double integer",
                ));
            }
            crate::builtins::common::tensor::parse_dimension(dimension, "levelcounts")
                .map_err(invalid_argument)?
                - 1
        }
        None => (0..rank).find(|&axis| extent(axis) != 1).unwrap_or(0),
    };
    let levels = labels.dictionary_len();
    let output_extent = |axis| if axis == dim { levels } else { extent(axis) };
    let output_rank = rank.max(dim + 1);
    // Only the explicitly selected axis can change the product beyond rank.
    let mut count = if dim >= rank { levels } else { 1 };
    if (0..rank).any(|axis| output_extent(axis) == 0) {
        count = 0;
    } else {
        for axis in 0..rank {
            count = count
                .checked_mul(output_extent(axis))
                .ok_or_else(|| work.allocation(HostAllocationError::Overflow))?;
        }
    }
    let inner = if labels.len() == 0 {
        1
    } else {
        (0..dim.min(rank))
            .try_fold(1usize, |stride, axis| stride.checked_mul(extent(axis)))
            .ok_or_else(|| work.allocation(HostAllocationError::Overflow))?
    };
    let along = extent(dim);
    let output = work
        .tensor(output_rank, count, output_extent, async |data, work| {
            for index in 0..labels.len() {
                if let Some(level) = labels.observation_index_at(index)? {
                    let outer = index / inner / along;
                    let slot = (outer * levels + level) * inner + index % inner;
                    data[slot] += 1.;
                }
                work.completed().await?;
            }
            Ok(())
        })
        .await?;
    work.root(Value::Tensor(output))
}

struct LevelRead<'a> {
    runtime: Option<&'a RuntimeContext>,
    captured: Option<CapturedHostAllocation>,
    cpu: Option<CpuCooperationBudget>,
}

impl<'a> LevelRead<'a> {
    fn capture(runtime: Option<&'a RuntimeContext>) -> BuiltinResult<Self> {
        let captured = runtime
            .map(CapturedHostAllocation::capture)
            .transpose()
            .map_err(|error| allocation(runtime, error))?;
        let cpu = runtime.zip(captured.as_ref()).map(|(runtime, owner)| {
            CpuCooperationBudget::new(runtime.execution().clone(), owner.cancellation_token())
        });
        let work = Self {
            runtime,
            captured,
            cpu,
        };
        work.check()?;
        Ok(work)
    }

    async fn view<'value>(
        &self,
        source: &'value RootedValue,
        name: &str,
    ) -> BuiltinResult<(&'value ObjectInstance, CategoricalLabelView<'value>)> {
        let Value::Object(object) = source.value() else {
            return Err(invalid_argument(format!("{name} requires a nominal array")));
        };
        if !object.is_class(NOMINAL_CLASS) || categorical_is_ordinal(object) {
            return Err(invalid_argument(format!("{name} requires a nominal array")));
        }
        let view = categorical_label_view(object)?;
        match self.runtime.zip(self.captured.as_ref()) {
            Some((runtime, captured)) => {
                view.checked_dictionary_captured(runtime, captured).await?;
            }
            None => {
                view.checked_dictionary(None).await?;
            }
        }
        self.check()?;
        Ok((object, view))
    }

    fn allocation(&self, error: HostAllocationError) -> crate::RuntimeError {
        allocation(self.runtime, error)
    }

    fn check(&self) -> BuiltinResult<()> {
        match self.runtime.zip(self.captured.as_ref()) {
            Some((runtime, captured)) => captured.check(runtime),
            None => HostAllocationReceipt::policy(None).and_then(|policy| match policy {
                HostAllocationPolicy::Unbounded => Ok(()),
                _ => Err(HostAllocationError::StaleAuthority),
            }),
        }
        .map_err(|error| self.allocation(error))
    }

    async fn completed(&mut self) -> BuiltinResult<()> {
        if let Some(cpu) = self.cpu.as_mut() {
            cpu.checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(self.runtime))?;
        }
        self.check()
    }

    fn root(&self, value: Value) -> BuiltinResult<RootedValue> {
        self.check()?;
        match self.runtime.zip(self.captured.as_ref()) {
            Some((runtime, captured)) => RootedValue::in_captured_context(value, runtime, captured),
            None => RootedValue::in_optional_context(value, None),
        }
    }

    async fn tensor(
        &mut self,
        rank: usize,
        len: usize,
        extent: impl Fn(usize) -> usize,
        fill: impl AsyncFnOnce(&mut [f64], &mut Self) -> BuiltinResult<()>,
    ) -> BuiltinResult<Tensor> {
        let runtime = self.runtime;
        let allocate = |cause| allocation(runtime, cause);
        let retained =
            HostAllocationPlan::retained_tensor_bytes_for_dimensions(NumericDType::F64, len, rank)
                .map_err(allocate)?;
        let scratch = HostTypedWorkspace::<usize>::quoted_bytes(rank).map_err(allocate)?;
        let plan = HostAllocationPlan::new(scratch, retained).map_err(allocate)?;
        let receipt = self
            .runtime
            .zip(self.captured.as_ref())
            .map(|(runtime, owner)| owner.admit(runtime, plan))
            .transpose()
            .map_err(allocate)?
            .flatten();
        if let Some((receipt, runtime)) = receipt.as_ref().zip(self.runtime) {
            let mut shape = receipt
                .temporary_typed::<usize>(runtime, rank)
                .map_err(allocate)?;
            for (axis, value) in shape.as_mut_slice().iter_mut().enumerate() {
                *value = extent(axis);
                self.completed().await?;
            }
            let mut result = receipt
                .exact_output_tensor(runtime, NumericDType::F64, shape.as_slice())
                .map_err(allocate)?;
            drop(shape);
            fill(
                result.as_f64_slice_mut().expect("allocated double output"),
                self,
            )
            .await?;
            receipt.checkpoint(runtime).map_err(allocate)?;
            result.into_tensor().map_err(|cause| allocate(cause.into()))
        } else {
            let mut shape =
                runmat_value::exact_capacity_vec(rank).map_err(|cause| allocate(cause.into()))?;
            for axis in 0..rank {
                shape.push(extent(axis));
                self.completed().await?;
            }
            let mut result =
                runmat_value::exact_capacity_vec(len).map_err(|cause| allocate(cause.into()))?;
            result.resize(len, 0.);
            fill(&mut result, self).await?;
            self.check()?;
            Tensor::new(result, shape).map_err(invalid_variable)
        }
    }
}

fn allocation(runtime: Option<&RuntimeContext>, error: HostAllocationError) -> crate::RuntimeError {
    host_allocation_runtime_error(
        runtime,
        "RunMat:nominal:AllocationFailed",
        "nominal level output admission failed",
        error,
    )
}
