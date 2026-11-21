//! Preserve categorical level order across all observations, then write only retained codes.
use super::*;
use crate::context::{
    host_allocation::{
        frame_hash_table_retained_bytes, host_allocation_runtime_error, CapturedHostAllocation,
        FrameCollectionGate, HostAllocationError, HostAllocationPlan, HostControlVec,
        OperationCollectionAllocator,
    },
    RuntimeContext,
};
use hashbrown::HashMap;
use runmat_value::{
    ExactArrayStorage, ExactHostNumericAllocationError, SharedShape, StringElement, Utf8Text,
};
use std::collections::hash_map::RandomState;

pub(in crate::builtins::table) struct CategoricalRowAppend {
    allocation: CapturedHostAllocation,
    ordinal: bool,
    protected: bool,
    observed: bool,
    trailing: HostControlVec<usize>,
    categories: HostControlVec<Utf8Text>,
    positions: HashMap<Utf8Text, usize, RandomState, OperationCollectionAllocator>,
    gate: FrameCollectionGate,
}

impl CategoricalRowAppend {
    pub(in crate::builtins::table) fn new(
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        object: &ObjectInstance,
    ) -> BuiltinResult<Self> {
        let error = |cause| allocation_error(runtime, cause);
        allocation.check(runtime).map_err(error)?;
        let (ordinal, protected, shape) = layout(object)?;
        let owner = allocation.control_owner();
        let trailing = trailing_shape(shape);
        let mut geometry =
            HostControlVec::with_capacity(trailing.len(), owner.as_ref()).map_err(error)?;
        for &extent in trailing {
            allocation.check(runtime).map_err(error)?;
            geometry
                .try_push(extent)
                .map_err(|_| invalid_variable("categorical row geometry extent changed"))?;
        }
        let gate = if allocation.is_managed() {
            let bytes = FrameCollectionGate::retained_bytes().map_err(error)?;
            let receipt = allocation
                .admit(runtime, HostAllocationPlan::new(0, bytes).map_err(error)?)
                .map_err(error)?
                .ok_or_else(|| error(HostAllocationError::StaleAuthority))?;
            FrameCollectionGate::prepare(runtime, &receipt).map_err(error)?
        } else {
            FrameCollectionGate::unbounded()
        };
        allocation.check(runtime).map_err(error)?;
        Ok(Self {
            allocation: allocation.clone(),
            ordinal,
            protected,
            observed: false,
            trailing: geometry,
            categories: HostControlVec::with_capacity(0, owner.as_ref()).map_err(error)?,
            positions: HashMap::with_hasher_in(RandomState::new(), gate.allocator()),
            gate,
        })
    }

    pub(in crate::builtins::table) async fn observe(
        &mut self,
        runtime: &RuntimeContext,
        object: &ObjectInstance,
    ) -> BuiltinResult<usize> {
        let error = |cause| allocation_error(runtime, cause);
        self.allocation.check(runtime).map_err(error)?;
        let rows = self.compatible(object)?[0];
        let view = categorical_label_view(object)?;
        let dictionary = view
            .checked_dictionary_captured(runtime, &self.allocation)
            .await?;
        let mut cooperation = runtime.cpu_cooperation();
        // Validate before changing the union, including batches whose rows
        // the enclosing suffix will discard.
        for index in 0..view.len() {
            self.allocation.check(runtime).map_err(error)?;
            view.observation_label_at(index)?;
            cooperation
                .checkpoint(1)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
        }
        if self.protected && self.observed {
            if dictionary.len() != self.categories.len() {
                return Err(invalid_variable(
                    "protected categorical row batches must have the same categories",
                ));
            }
            for (index, category) in dictionary.iter().enumerate() {
                self.allocation.check(runtime).map_err(error)?;
                let label = category.as_str().expect("checked dictionary");
                if !self.positions.contains_key(label)
                    || (self.ordinal && self.categories[index].as_str() != label)
                {
                    return Err(invalid_variable(
                        "protected categorical row batches changed categories or ordinal order",
                    ));
                }
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
            }
        } else {
            let mut added = 0usize;
            for category in dictionary {
                self.allocation.check(runtime).map_err(error)?;
                if !self
                    .positions
                    .contains_key(category.as_str().expect("checked dictionary"))
                {
                    added = added
                        .checked_add(1)
                        .ok_or_else(|| error(HostAllocationError::Overflow))?;
                }
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
            }
            self.reserve_levels(runtime, added)?;
            for category in dictionary {
                self.allocation.check(runtime).map_err(error)?;
                let text = category.text_ref().expect("checked dictionary");
                if !self.positions.contains_key(text.as_str()) {
                    let owned = if self.allocation.is_managed() && !text.has_retained_claim() {
                        crate::call::argument_text::copy_parts_captured(
                            &[text.as_str()],
                            runtime,
                            &self.allocation,
                        )?
                    } else {
                        text.clone()
                    };
                    let code = self.categories.len() + 1;
                    self.categories
                        .try_push(owned.clone())
                        .map_err(|_| invalid_variable("categorical dictionary extent changed"))?;
                    self.positions.insert(owned, code);
                }
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
            }
        }
        self.allocation.check(runtime).map_err(error)?;
        self.observed = true;
        Ok(rows)
    }

    fn reserve_levels(&mut self, runtime: &RuntimeContext, added: usize) -> BuiltinResult<()> {
        let error = |cause| allocation_error(runtime, cause);
        self.allocation.check(runtime).map_err(error)?;
        if added == 0 {
            return Ok(());
        }
        let count = self
            .categories
            .len()
            .checked_add(added)
            .ok_or_else(|| error(HostAllocationError::Overflow))?;
        if !u64::try_from(count).is_ok_and(|count| count <= (1u64 << 53)) {
            return Err(invalid_variable(
                "categorical dictionary exceeds exact code storage",
            ));
        }
        if count > self.positions.capacity() {
            let bytes = frame_hash_table_retained_bytes::<Utf8Text, usize>(count).map_err(error)?;
            let receipt = self
                .allocation
                .admit(runtime, HostAllocationPlan::new(0, bytes).map_err(error)?)
                .map_err(error)?;
            let _permit = match &receipt {
                Some(receipt) => self.gate.install(runtime, receipt),
                None => self.gate.install_unbounded(),
            }
            .map_err(error)?;
            self.positions.try_reserve(added).map_err(|_| {
                error(HostAllocationError::Numeric(
                    ExactHostNumericAllocationError::AllocationFailed,
                ))
            })?;
        }
        if count > self.categories.capacity() {
            let capacity = self
                .categories
                .capacity()
                .checked_mul(2)
                .ok_or_else(|| error(HostAllocationError::Overflow))?
                .max(count);
            self.categories.reserve_capacity(capacity).map_err(error)?;
        }
        self.allocation.check(runtime).map_err(error)
    }

    fn compatible<'a>(&self, object: &'a ObjectInstance) -> BuiltinResult<&'a [usize]> {
        let (ordinal, protected, shape) = layout(object)?;
        if ordinal != self.ordinal
            || protected != self.protected
            || trailing_shape(shape) != &*self.trailing
        {
            return Err(invalid_variable(
                "categorical row batches changed ordering, protection or trailing shape",
            ));
        }
        Ok(shape)
    }

    /// Both the ordinary file path and a measured finite caller use the
    /// same immutable dictionary and one destination code layout.
    pub(in crate::builtins::table) async fn finish(
        &self,
        runtime: &RuntimeContext,
        inputs: Vec<Value>,
    ) -> BuiltinResult<Value> {
        let error = |cause| allocation_error(runtime, cause);
        self.allocation.check(runtime).map_err(error)?;
        if !self.observed && !inputs.is_empty() {
            return Err(invalid_variable(
                "categorical rows were not observed before assembly",
            ));
        }
        let owner = self.allocation.control_owner();
        let mut views =
            HostControlVec::with_capacity(inputs.len(), owner.as_ref()).map_err(error)?;
        let mut codes =
            HostControlVec::with_capacity(inputs.len(), owner.as_ref()).map_err(error)?;
        for input in &inputs {
            self.allocation.check(runtime).map_err(error)?;
            let Value::Object(object) = input else {
                return Err(invalid_variable("categorical row payload is missing"));
            };
            self.compatible(object)?;
            views
                .try_push(categorical_label_view(object)?)
                .map_err(|_| invalid_variable("categorical fragment extent changed"))?;
            codes
                .try_push(Value::Tensor(row_codes(object)?.clone()))
                .map_err(|_| invalid_variable("categorical code extent changed"))?;
        }
        let output_codes = crate::builtins::array::shape::cat::mapped_column_codes(
            runtime,
            &self.allocation,
            crate::call::FunctionArgumentView::from_slice(&codes),
            |ordinal, index| {
                Ok(match views[ordinal].observation_label_at(index)? {
                    Some(label) => *self.positions.get(label).ok_or_else(|| {
                        invalid_variable("categorical row is outside the admitted dictionary")
                    })? as f64,
                    None => f64::NAN,
                })
            },
        )
        .await?;
        drop(views);
        drop(codes);
        let dictionary = self.dictionary_value(runtime)?;
        let fields =
            categorical_code_fields(output_codes, dictionary, self.ordinal, self.protected);
        let value = crate::execution::object::construct_object_with_metadata_in_captured_context(
            runtime,
            &self.allocation,
            CATEGORICAL_CLASS.display_name(),
            fields.iter().map(|(name, value)| (*name, value)),
            None,
            None,
        )?;
        self.allocation.check(runtime).map_err(error)?;
        Ok(value.into_value_and_lease().0)
    }

    fn dictionary_value(&self, runtime: &RuntimeContext) -> BuiltinResult<StringArray> {
        let count = self.categories.len();
        let shape = [1, count];
        let error = |cause| allocation_error(runtime, cause);
        if !self.allocation.is_managed() {
            return StringArray::from_texts_unbounded(self.categories.to_vec(), shape.to_vec())
                .map_err(invalid_variable);
        }
        let bytes =
            StringArray::requested_bytes_for_new_dimensions(count, shape.len(), std::iter::empty())
                .map_err(|cause| error(cause.into()))?;
        let retained = HostAllocationPlan::retained_exact_output_bytes(
            u64::try_from(bytes).map_err(|_| error(HostAllocationError::Overflow))?,
            1 + usize::from(count != 0),
        )
        .map_err(error)?;
        let receipt = self
            .allocation
            .admit(
                runtime,
                HostAllocationPlan::new(0, retained).map_err(error)?,
            )
            .map_err(error)?
            .ok_or_else(|| error(HostAllocationError::StaleAuthority))?;
        receipt
            .with_output_construction(runtime, |permit| {
                let mut slots = ExactArrayStorage::try_begin(count, permit)
                    .map_err(|cause| error(cause.into()))?;
                for text in self.categories.iter() {
                    self.allocation.check(runtime).map_err(error)?;
                    slots
                        .try_push(StringElement::Text(text.clone()))
                        .map_err(|_| {
                            invalid_variable("categorical dictionary slot extent changed")
                        })?;
                }
                let slots = slots
                    .try_finish()
                    .map_err(|_| invalid_variable("categorical dictionary is incomplete"))?;
                let shape = SharedShape::new_admitted_from_slice(&shape, permit)
                    .map_err(|cause| error(cause.into()))?;
                StringArray::from_admitted(slots, shape).map_err(invalid_variable)
            })
            .map_err(error)?
    }
}

fn layout(object: &ObjectInstance) -> BuiltinResult<(bool, bool, &[usize])> {
    if !object.is_class(CATEGORICAL_CLASS)
        || object.property_count() != 4
        || object.dynamic_property_count() != 0
        || object.selected_class().is_some()
        || object.has_native_payload()
    {
        return Err(invalid_variable(
            "categorical row append requires canonical storage",
        ));
    }
    let (Some(Value::Bool(ordinal)), Some(Value::Bool(protected))) =
        (object.property("Ordinal"), object.property("Protected"))
    else {
        return Err(invalid_variable(
            "categorical row ordering or protection is missing",
        ));
    };
    let codes = row_codes(object)?;
    if (*ordinal && !*protected) || codes.shape().len() < 2 {
        return Err(invalid_variable("invalid categorical row layout"));
    }
    Ok((*ordinal, *protected, codes.shape()))
}

fn trailing_shape(shape: &[usize]) -> &[usize] {
    let trailing = &shape[1..];
    let rank = trailing
        .iter()
        .rposition(|&extent| extent != 1)
        .map_or(1, |index| index + 1);
    &trailing[..rank]
}

fn allocation_error(runtime: &RuntimeContext, cause: HostAllocationError) -> crate::RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        "RunMat:categorical:AllocationFailed",
        "categorical row assembly allocation authority changed or was insufficient",
        cause,
    )
}
