//! Read categorical and nominal dictionaries and aggregate their physical observation codes.

use super::dictionary::selected_categorical_dictionary;
use super::level_queries::{LevelQueries, LevelQuery};
use super::*;
use crate::context::host_allocation::{
    host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError, HostAllocationPlan,
    HostAllocationPolicy, HostAllocationReceipt, HostControlVec, HostTypedWorkspace,
};
use crate::context::RuntimeContext;
use crate::execution::{object::replacement, CpuCooperationBudget, RootedValue};
use runmat_value::Utf8Text;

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
    work.publish_codes(object, codes)
}

pub(in crate::builtins::table) async fn category_level_counts(
    runtime: Option<&RuntimeContext>,
    family: runmat_types::StaticClassIdentity,
    value: Value,
    dimension: Option<&Value>,
) -> BuiltinResult<RootedValue> {
    let mut work = LevelRead::capture(runtime)?;
    work.family = family;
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
            if family == NOMINAL_CLASS
                && !matches!(dimension, Value::Num(_))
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

pub(in crate::builtins::table) async fn category_drop_levels(
    runtime: Option<&RuntimeContext>,
    family: runmat_types::StaticClassIdentity,
    value: Value,
    old_levels: Option<&Value>,
) -> BuiltinResult<RootedValue> {
    let mut work = LevelRead::capture(runtime)?;
    work.family = family;
    let source = work.root(value)?;
    let (object, labels) = work.mutation_view(&source, "droplevels").await?;
    let dictionary = dictionary(object)?;
    let owner = work
        .captured
        .as_ref()
        .and_then(CapturedHostAllocation::control_owner);
    let mut mapping = HostControlVec::with_capacity(dictionary.len(), owner.as_ref())
        .map_err(|cause| work.allocation(cause))?;
    for _ in 0..dictionary.len() {
        mapping
            .try_push(usize::from(old_levels.is_some()))
            .map_err(|_| invalid_variable("nominal remap capacity changed"))?;
        work.completed().await?;
    }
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
    let mut next = 0;
    for target in mapping.iter_mut() {
        if *target != 0 {
            next += 1;
            *target = next;
        }
        work.completed().await?;
    }
    let dictionary = selected_categorical_dictionary(
        runtime,
        work.captured.as_ref(),
        count,
        dictionary
            .iter()
            .zip(mapping.iter())
            .filter(|&(_, &target)| target != 0)
            .map(|(label, _)| label.text_ref().expect("checked categorical dictionary")),
    )
    .await?;
    let codes = work
        .remap_codes(&labels, |level| mapping[level].checked_sub(1))
        .await?;
    drop(mapping);
    work.publish_categories(codes, dictionary)
}

pub(in crate::builtins::table) async fn category_add_levels(
    runtime: Option<&RuntimeContext>,
    family: runmat_types::StaticClassIdentity,
    value: Value,
    new_levels: Value,
    position: Option<(bool, &Value)>,
) -> BuiltinResult<RootedValue> {
    let mut work = LevelRead::capture(runtime)?;
    work.family = family;
    let source = work.root(value)?;
    let new_levels = work.root(new_levels)?;
    let (object, labels) = work.mutation_view(&source, "addlevels").await?;
    if work.ordinal && position.is_none() {
        return Err(invalid_argument(
            "addcats: ordinal arrays require Before or After",
        ));
    }
    let queries = LevelQueries::from_value(new_levels.value())?;
    if queries.len() == 0 {
        return Ok(source);
    }
    let original = dictionary(object)?;
    let count = original
        .len()
        .checked_add(queries.len())
        .ok_or_else(|| work.allocation(HostAllocationError::Overflow))?;
    if !u64::try_from(count).is_ok_and(|count| count <= (1_u64 << 53)) {
        return Err(invalid_variable(
            "nominal dictionary exceeds exact code storage",
        ));
    }
    let owner = work
        .captured
        .as_ref()
        .and_then(CapturedHostAllocation::control_owner);
    let mut additions = HostControlVec::with_capacity(queries.len(), owner.as_ref())
        .map_err(|cause| work.allocation(cause))?;
    for index in 0..queries.len() {
        let label = queries
            .at(index)?
            .to_label(runtime, work.captured.as_ref())?;
        additions
            .try_push(label)
            .map_err(|_| invalid_variable("nominal label count changed"))?;
        work.completed().await?;
    }
    let split = match position {
        Some((after, target)) => {
            let query = LevelQueries::from_value(target)?;
            if query.len() != 1 {
                return Err(invalid_argument("addcats: expected one reference category"));
            }
            work.locate(original, &query.at(0)?)
                .await?
                .ok_or_else(|| invalid_argument("addcats: unknown reference category"))?
                + usize::from(after)
        }
        None => original.len(),
    };
    let result = selected_categorical_dictionary(
        runtime,
        work.captured.as_ref(),
        count,
        original[..split]
            .iter()
            .map(dictionary_text)
            .chain(additions.iter())
            .chain(original[split..].iter().map(dictionary_text)),
    )
    .await?;
    if split != original.len() {
        CategoricalLabelView::validate_dictionary_values_captured(
            result.data(),
            runtime,
            work.captured.as_ref(),
        )
        .await?;
        let codes = work
            .remap_codes(&labels, |level| {
                Some(if level < split {
                    level
                } else {
                    level + additions.len()
                })
            })
            .await?;
        return work.publish_categories(codes, result);
    }
    drop(additions);
    work.finish_dictionary_edit(&labels, result).await
}

pub(in crate::builtins::table) async fn category_set_labels(
    runtime: Option<&RuntimeContext>,
    family: runmat_types::StaticClassIdentity,
    value: Value,
    new_labels: Value,
    selected: Option<&Value>,
) -> BuiltinResult<RootedValue> {
    let mut work = LevelRead::capture(runtime)?;
    work.family = family;
    let source = work.root(value)?;
    let new_labels = work.root(new_labels)?;
    let (object, labels) = work.mutation_view(&source, "setlabels").await?;
    let renamed = LevelQueries::from_value(new_labels.value())?;
    let selected = selected.map(LevelQueries::from_value).transpose()?;
    let original = dictionary(object)?;
    let selected_count = selected.as_ref().map_or(original.len(), LevelQueries::len);
    if renamed.len() != selected_count {
        return Err(invalid_argument(
            "setlabels requires one new label for every selected level",
        ));
    }
    if selected_count == 0 {
        return Ok(source);
    }
    let owner = work
        .captured
        .as_ref()
        .and_then(CapturedHostAllocation::control_owner);
    let mut replacements =
        HostControlVec::<Option<Utf8Text>>::with_capacity(original.len(), owner.as_ref())
            .map_err(|cause| work.allocation(cause))?;
    for _ in original {
        replacements
            .try_push(None)
            .map_err(|_| invalid_variable("nominal label count changed"))?;
        work.completed().await?;
    }
    for index in 0..selected_count {
        // Resolve against the original dictionary, so renames are simultaneous.
        let target = if let Some(selected) = &selected {
            work.locate(original, &selected.at(index)?)
                .await?
                .ok_or_else(|| invalid_argument("setlabels: levels must name declared levels"))?
        } else {
            index
        };
        if replacements[target].is_some() {
            return Err(invalid_argument(
                "setlabels: a level may be selected only once",
            ));
        }
        replacements[target] = Some(
            renamed
                .at(index)?
                .to_label(runtime, work.captured.as_ref())?,
        );
        work.completed().await?;
    }
    let result = selected_categorical_dictionary(
        runtime,
        work.captured.as_ref(),
        original.len(),
        original
            .iter()
            .zip(replacements.iter())
            .map(|(prior, replacement)| {
                replacement
                    .as_ref()
                    .unwrap_or_else(|| dictionary_text(prior))
            }),
    )
    .await?;
    drop(replacements);
    work.finish_dictionary_edit(&labels, result).await
}

/// `mergelevels(A, oldlevels, newlevel)` (stats/nominal.mergelevels.html):
/// the listed levels become one level at the position of the earliest of them,
/// labelled `newlevel` or, when it is omitted, the first label in `oldlevels`.
pub(in crate::builtins::table) async fn category_merge_levels(
    runtime: Option<&RuntimeContext>,
    family: runmat_types::StaticClassIdentity,
    value: Value,
    old_levels: Value,
    new_level: Option<&Value>,
) -> BuiltinResult<RootedValue> {
    let mut work = LevelRead::capture(runtime)?;
    work.family = family;
    let source = work.root(value)?;
    let old_levels = work.root(old_levels)?;
    let (object, labels) = work.mutation_view(&source, "mergelevels").await?;
    let original = dictionary(object)?;
    let queries = LevelQueries::from_value(old_levels.value())?;
    if queries.len() == 0 {
        return Err(invalid_argument(
            "mergelevels: oldlevels must name at least one level",
        ));
    }
    let owner = work
        .captured
        .as_ref()
        .and_then(CapturedHostAllocation::control_owner);
    let mut merged = HostControlVec::with_capacity(original.len(), owner.as_ref())
        .map_err(|cause| work.allocation(cause))?;
    for _ in original {
        merged
            .try_push(false)
            .map_err(|_| invalid_variable("nominal remap capacity changed"))?;
        work.completed().await?;
    }
    let mut first = None;
    for index in 0..queries.len() {
        let level = work
            .locate(original, &queries.at(index)?)
            .await?
            .ok_or_else(|| invalid_argument("mergelevels: oldlevels must name declared levels"))?;
        first.get_or_insert(level);
        merged[level] = true;
    }
    let first = first.expect("at least one merged level");
    let target = merged
        .iter()
        .position(|&entry| entry)
        .expect("at least one merged level");
    if work.ordinal
        && merged[target..]
            .iter()
            .skip_while(|&&flag| flag)
            .any(|&flag| flag)
    {
        return Err(invalid_argument(
            "mergecats: ordinal categories must be consecutive",
        ));
    }
    let new_label = match new_level {
        Some(new_level) => {
            let names = LevelQueries::from_value(new_level)?;
            if names.len() != 1 {
                return Err(invalid_argument(
                    "mergelevels: newlevel must be a character vector or string scalar",
                ));
            }
            Some(names.at(0)?.to_label(runtime, work.captured.as_ref())?)
        }
        None => None,
    };
    let label = new_label
        .as_ref()
        .unwrap_or_else(|| dictionary_text(&original[first]));
    for (index, prior) in original.iter().enumerate() {
        if !merged[index] && dictionary_text(prior).as_str() == label.as_str() {
            return Err(invalid_argument(
                "mergelevels: newlevel is already a level outside oldlevels",
            ));
        }
        work.completed().await?;
    }
    let mut mapping = HostControlVec::with_capacity(original.len(), owner.as_ref())
        .map_err(|cause| work.allocation(cause))?;
    let mut next = 0;
    for index in 0..original.len() {
        let destination = if merged[index] && index != target {
            None
        } else {
            next += 1;
            Some(next - 1)
        };
        mapping
            .try_push(destination)
            .map_err(|_| invalid_variable("nominal remap capacity changed"))?;
        work.completed().await?;
    }
    let target_code = mapping[target];
    for index in 0..original.len() {
        if merged[index] {
            mapping[index] = target_code;
        }
    }
    let result = selected_categorical_dictionary(
        runtime,
        work.captured.as_ref(),
        next,
        original
            .iter()
            .enumerate()
            .filter(|&(index, _)| !merged[index] || index == target)
            .map(|(index, prior)| {
                if index == target {
                    label
                } else {
                    dictionary_text(prior)
                }
            }),
    )
    .await?;
    let codes = work.remap_codes(&labels, |level| mapping[level]).await?;
    drop(mapping);
    drop(merged);
    work.publish_categories(codes, result)
}

/// `reorderlevels(A, newlevels)` (stats/nominal.reorderlevels.html):
/// `newlevels` lists every level of A exactly once, in the new order.
pub(in crate::builtins::table) async fn category_reorder_levels(
    runtime: Option<&RuntimeContext>,
    family: runmat_types::StaticClassIdentity,
    value: Value,
    new_order: Value,
) -> BuiltinResult<RootedValue> {
    let mut work = LevelRead::capture(runtime)?;
    work.family = family;
    let source = work.root(value)?;
    let new_order = work.root(new_order)?;
    let (object, labels) = work.mutation_view(&source, "reorderlevels").await?;
    let original = dictionary(object)?;
    let queries = LevelQueries::from_value(new_order.value())?;
    if queries.len() != original.len() {
        return Err(invalid_argument(
            "reorderlevels: newlevels must list every level of A exactly once",
        ));
    }
    let owner = work
        .captured
        .as_ref()
        .and_then(CapturedHostAllocation::control_owner);
    let mut mapping = HostControlVec::with_capacity(original.len(), owner.as_ref())
        .map_err(|cause| work.allocation(cause))?;
    for _ in original {
        mapping
            .try_push(None::<usize>)
            .map_err(|_| invalid_variable("nominal remap capacity changed"))?;
        work.completed().await?;
    }
    let mut order = HostControlVec::with_capacity(original.len(), owner.as_ref())
        .map_err(|cause| work.allocation(cause))?;
    for position in 0..queries.len() {
        let level = work
            .locate(original, &queries.at(position)?)
            .await?
            .ok_or_else(|| {
                invalid_argument("reorderlevels: newlevels must name declared levels")
            })?;
        if mapping[level].replace(position).is_some() {
            return Err(invalid_argument(
                "reorderlevels: newlevels must list every level of A exactly once",
            ));
        }
        order
            .try_push(level)
            .map_err(|_| invalid_variable("nominal remap capacity changed"))?;
    }
    let result = selected_categorical_dictionary(
        runtime,
        work.captured.as_ref(),
        original.len(),
        order.iter().map(|&level| dictionary_text(&original[level])),
    )
    .await?;
    let codes = work.remap_codes(&labels, |level| mapping[level]).await?;
    drop(mapping);
    drop(order);
    work.publish_categories(codes, result)
}

fn dictionary_text(element: &StringElement) -> &Utf8Text {
    element.text_ref().expect("checked categorical dictionary")
}

fn dictionary(object: &ObjectInstance) -> BuiltinResult<&[StringElement]> {
    match object.property("Categories") {
        Some(Value::StringArray(dictionary)) => Ok(dictionary.data()),
        _ => Err(invalid_variable("nominal: missing level dictionary")),
    }
}

struct LevelRead<'a> {
    family: runmat_types::StaticClassIdentity,
    ordinal: bool,
    protected: bool,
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
            family: NOMINAL_CLASS,
            ordinal: false,
            protected: false,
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
            return Err(invalid_argument(format!(
                "{name} requires a {} array",
                self.family.display_name()
            )));
        };
        if !object.is_class(self.family)
            || (self.family == NOMINAL_CLASS && categorical_is_ordinal(object))
        {
            return Err(invalid_argument(format!(
                "{name} requires a {} array",
                self.family.display_name()
            )));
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

    async fn mutation_view<'value>(
        &mut self,
        source: &'value RootedValue,
        name: &str,
    ) -> BuiltinResult<(&'value ObjectInstance, CategoricalLabelView<'value>)> {
        let (object, labels) = self.view(source, name).await?;
        // Fresh category values have these four canonical fields. Preserve
        // the plain class and reject forged state this edit cannot keep.
        if object.property_count() != 4
            || object.dynamic_property_count() != 0
            || object.selected_class().is_some()
            || object.has_native_payload()
            || !matches!(object.property("Ordinal"), Some(Value::Bool(_)))
            || !matches!(object.property("Protected"), Some(Value::Bool(_)))
            || (self.family == NOMINAL_CLASS
                && matches!(object.property("Protected"), Some(Value::Bool(true))))
        {
            return Err(invalid_variable(format!(
                "{name} requires canonical category storage"
            )));
        }
        self.ordinal = categorical_is_ordinal(object);
        self.protected = matches!(object.property("Protected"), Some(Value::Bool(true)));
        Ok((object, labels))
    }

    async fn finish_dictionary_edit(
        &mut self,
        labels: &CategoricalLabelView<'_>,
        dictionary: StringArray,
    ) -> BuiltinResult<RootedValue> {
        CategoricalLabelView::validate_dictionary_values_captured(
            dictionary.data(),
            self.runtime,
            self.captured.as_ref(),
        )
        .await?;
        let codes = if self
            .captured
            .as_ref()
            .is_some_and(CapturedHostAllocation::is_managed)
        {
            self.remap_codes(labels, Some).await?
        } else {
            labels.checked_code_component(self.runtime).await?.clone()
        };
        self.publish_categories(codes, dictionary)
    }

    async fn remap_codes(
        &mut self,
        labels: &CategoricalLabelView<'_>,
        selected: impl Fn(usize) -> Option<usize>,
    ) -> BuiltinResult<Tensor> {
        let shape = labels.shape();
        self.tensor(
            shape.len(),
            labels.len(),
            |axis| shape[axis],
            async |data, work| {
                for (index, code) in data.iter_mut().enumerate() {
                    *code = labels
                        .observation_index_at(index)?
                        .and_then(&selected)
                        .map_or(f64::NAN, |level| (level + 1) as f64);
                    work.completed().await?;
                }
                Ok(())
            },
        )
        .await
    }

    fn publish_categories(
        &self,
        codes: Tensor,
        dictionary: StringArray,
    ) -> BuiltinResult<RootedValue> {
        // Fresh metadata cannot leave claims on still-live source aliases.
        let fields = categorical_code_fields(codes, dictionary, self.ordinal, self.protected);
        let fields = fields.iter().map(|(name, value)| (*name, value));
        let output = match self.runtime.zip(self.captured.as_ref()) {
            Some((runtime, captured)) => {
                crate::execution::object::construct_object_with_metadata_in_captured_context(
                    runtime,
                    captured,
                    self.family.display_name(),
                    fields,
                    None,
                    None,
                )?
            }
            None => crate::execution::object::construct_object_from_borrowed_fields(
                None,
                self.family.display_name(),
                fields,
            )?,
        };
        self.check()?;
        Ok(output)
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

    fn publish_codes(&self, object: &ObjectInstance, codes: Tensor) -> BuiltinResult<RootedValue> {
        let codes = self.root(Value::Tensor(codes))?;
        let update = std::iter::once(("Codes", codes.value()));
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
