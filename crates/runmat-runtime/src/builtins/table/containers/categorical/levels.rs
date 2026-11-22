//! Read nominal dictionaries and aggregate their physical observation codes.

use super::level_queries::{LevelQueries, LevelQuery};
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
    work.publish(object, codes, None)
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

pub(in crate::builtins::table) async fn nominal_is_level(
    runtime: Option<&RuntimeContext>,
    value: Value,
    queries: Value,
) -> BuiltinResult<RootedValue> {
    let mut work = LevelRead::capture(runtime)?;
    let source = work.root(value)?;
    let queries = work.root(queries)?;
    let (object, _) = work.view(&source, "islevel").await?;
    let queries = LevelQueries::from_value(queries.value())?;
    let shape = queries.shape();
    let dictionary = dictionary(object)?;
    let retained = HostAllocationPlan::retained_logical_tensor_bytes(shape)
        .map_err(|error| work.allocation(error))?;
    let plan = HostAllocationPlan::new(0, retained).map_err(|error| work.allocation(error))?;
    let receipt = runtime
        .zip(work.captured.as_ref())
        .map(|(runtime, owner)| owner.admit(runtime, plan))
        .transpose()
        .map_err(|error| work.allocation(error))?
        .flatten();
    let exact = receipt
        .as_ref()
        .zip(runtime)
        .map(|(receipt, runtime)| -> Result<_, HostAllocationError> {
            let permit = receipt.output_permit(runtime)?;
            runmat_value::ExactHostLogicalTensorAllocation::new(shape, &permit).map_err(Into::into)
        })
        .transpose()
        .map_err(|error| work.allocation(error))?;
    let mask = if let Some(mut exact) = exact {
        for (index, cell) in exact.as_mut_slice().iter_mut().enumerate() {
            *cell = u8::from(
                work.locate(dictionary, &queries.at(index)?)
                    .await?
                    .is_some(),
            );
        }
        exact
            .into_array()
            .map_err(|cause| work.allocation(cause.into()))?
    } else {
        let mut cells = runmat_value::exact_capacity_vec(queries.len())
            .map_err(|cause| work.allocation(cause.into()))?;
        for index in 0..queries.len() {
            cells.push(u8::from(
                work.locate(dictionary, &queries.at(index)?)
                    .await?
                    .is_some(),
            ));
        }
        LogicalArray::new(cells, shape.to_vec()).map_err(invalid_variable)?
    };
    work.root(Value::LogicalArray(mask))
}

pub(in crate::builtins::table) async fn nominal_drop_levels(
    runtime: Option<&RuntimeContext>,
    value: Value,
    old_levels: Option<&Value>,
) -> BuiltinResult<RootedValue> {
    // The mutable remapping plan and new dictionary need a complete
    // simultaneous peak quote before this can run with finite workspace.
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "droplevels",
        "nominal dictionary updates require unrestricted host workspace",
    )?;
    let mut work = LevelRead::capture(runtime)?;
    let source = work.root(value)?;
    let (object, labels) = work.view(&source, "droplevels").await?;
    let dictionary = dictionary(object)?;
    let mut mapping = runmat_value::exact_capacity_vec(dictionary.len())
        .map_err(|cause| work.allocation(cause.into()))?;
    mapping.resize(dictionary.len(), usize::from(old_levels.is_some()));
    if let Some(old_levels) = old_levels {
        let queries = LevelQueries::from_value(old_levels)?;
        for index in 0..queries.len() {
            let level = work
                .locate(dictionary, &queries.at(index)?)
                .await?
                .ok_or_else(|| {
                    invalid_argument("droplevels: oldlevels must name declared levels")
                })?;
            mapping[level] = 0;
        }
    } else {
        for index in 0..labels.len() {
            if let Some(level) = labels.observation_index_at(index)? {
                mapping[level] = 1;
            }
            work.completed().await?;
        }
    }
    let count = mapping.iter().filter(|&&entry| entry != 0).count();
    if count == dictionary.len() {
        work.check()?;
        return Ok(source);
    }
    let mut elements =
        runmat_value::exact_capacity_vec(count).map_err(|cause| work.allocation(cause.into()))?;
    for (index, target) in mapping.iter_mut().enumerate() {
        if *target != 0 {
            elements.push(dictionary[index].clone());
            *target = elements.len();
        }
        work.completed().await?;
    }
    let dictionary =
        StringArray::from_elements_unbounded(elements, vec![1, count]).map_err(invalid_variable)?;
    let shape = labels.shape();
    let codes = work
        .tensor(
            shape.len(),
            labels.len(),
            |axis| shape[axis],
            async |data, work| {
                for (index, code) in data.iter_mut().enumerate() {
                    let target = labels
                        .observation_index_at(index)?
                        .map_or(0, |level| mapping[level]);
                    *code = if target == 0 { f64::NAN } else { target as f64 };
                    work.completed().await?;
                }
                Ok(())
            },
        )
        .await?;
    work.publish(object, codes, Some(dictionary))
}

fn dictionary(object: &ObjectInstance) -> BuiltinResult<&[StringElement]> {
    match object.property("Categories") {
        Some(Value::StringArray(dictionary)) => Ok(dictionary.data()),
        _ => Err(invalid_variable("nominal: missing level dictionary")),
    }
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

    async fn locate(
        &mut self,
        dictionary: &[StringElement],
        query: &LevelQuery<'_>,
    ) -> BuiltinResult<Option<usize>> {
        for (index, label) in dictionary.iter().enumerate() {
            let matches = label.as_str().is_some_and(|label| query.matches(label));
            self.completed().await?;
            if matches {
                return Ok(Some(index));
            }
        }
        self.completed().await?;
        Ok(None)
    }

    fn publish(
        &self,
        object: &ObjectInstance,
        codes: Tensor,
        dictionary: Option<StringArray>,
    ) -> BuiltinResult<RootedValue> {
        let codes = self.root(Value::Tensor(codes))?;
        let dictionary = dictionary
            .map(|value| self.root(Value::StringArray(value)))
            .transpose()?;
        let update = std::iter::once(("Codes", codes.value())).chain(
            dictionary
                .as_ref()
                .map(|dictionary| ("Categories", dictionary.value())),
        );
        let mut output = object.clone();
        let allocation = |_, error| self.allocation(error);
        if let Some((runtime, captured)) = self.runtime.zip(self.captured.as_ref()) {
            replacement::replace_properties_captured(
                runtime,
                captured,
                &mut output,
                update,
                allocation,
                invalid_variable,
            )?;
        } else {
            replacement::replace_properties(
                None,
                &mut output,
                update,
                allocation,
                invalid_variable,
            )?;
        }
        self.root(Value::Object(output))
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
