//! Borrowed categorical observation labels, using the same code decoder as owned labels.

use super::*;
use crate::context::host_allocation::{
    host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError, HostAllocationPlan,
    HostAllocationPolicy, HostAllocationReceipt,
};
use runmat_value::ExactHostLogicalTensorAllocation;
use std::collections::HashSet;

pub(crate) struct CategoricalLabelView<'a> {
    object: &'a ObjectInstance,
    categories: &'a [runmat_value::StringElement],
    codes: &'a Tensor,
    ordinal: bool,
}

pub(crate) fn categorical_label_view(
    object: &ObjectInstance,
) -> BuiltinResult<CategoricalLabelView<'_>> {
    if !has_category_storage(object) {
        return Err(invalid_variable("expected a categorical or nominal array"));
    }
    let categories = match object.properties().get("Categories") {
        Some(Value::StringArray(array)) => {
            array.validate_layout().map_err(invalid_variable)?;
            array.data()
        }
        _ => return Err(invalid_variable("categorical: missing Categories property")),
    };
    let codes = match object.properties().get("Codes") {
        Some(Value::Tensor(tensor)) => tensor,
        _ => return Err(invalid_variable("categorical: missing Codes property")),
    };
    Ok(CategoricalLabelView {
        object,
        categories,
        codes,
        ordinal: categorical_is_ordinal(object),
    })
}

impl<'a> CategoricalLabelView<'a> {
    /// Retain the physical numeric representation only after the shared
    /// dictionary and exact typed decoder have validated every observation.
    pub(crate) async fn checked_code_component(
        &self,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> BuiltinResult<&'a Tensor> {
        self.checked_dictionary(runtime).await?;
        let mut cooperation = runtime.map(crate::context::RuntimeContext::cpu_cooperation);
        for index in 0..self.len() {
            self.observation_label_at(index)?;
            if let Some(cooperation) = &mut cooperation {
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
            }
            projection_workspace(runtime)?;
        }
        projection_workspace(runtime)?;
        Ok(self.codes)
    }

    /// Publish checked reduced codes through the original categorical object
    /// generation. Dictionary, ordinal/protection flags and native metadata
    /// remain owned by the exact property replacement path.
    pub(crate) async fn with_reduced_codes(
        &self,
        runtime: Option<&crate::context::RuntimeContext>,
        codes: Tensor,
    ) -> BuiltinResult<crate::execution::RootedValue> {
        projection_workspace(runtime)?;
        let source = crate::execution::RootedValue::in_optional_context(
            Value::Object(self.object.clone()),
            runtime,
        )?;
        let codes =
            crate::execution::RootedValue::in_optional_context(Value::Tensor(codes), runtime)?;
        let Value::Object(original) = source.value() else {
            unreachable!("categorical view source")
        };
        let mut output = original.clone();
        crate::execution::object::replacement::replace_properties(
            runtime,
            &mut output,
            std::iter::once(("Codes", codes.value())),
            |_, cause| {
                let mut error = crate::context::host_allocation::host_allocation_runtime_error(
                    runtime,
                    "RunMat:categorical:AllocationFailed",
                    "categorical reduced-code replacement failed",
                    cause,
                );
                error.gpu_gather_retry = crate::GpuGatherRetry::Never;
                error
            },
            invalid_variable,
        )?;
        let output =
            crate::execution::RootedValue::in_optional_context(Value::Object(output), runtime)?;
        let Value::Object(object) = output.value() else {
            unreachable!("categorical replacement")
        };
        categorical_label_view(object)?
            .checked_code_component(runtime)
            .await?;
        projection_workspace(runtime)?;
        Ok(output)
    }
    pub(crate) fn shape(&self) -> &'a [usize] {
        self.codes.shape()
    }
    pub(crate) fn is_ordinal(&self) -> bool {
        self.ordinal
    }
    pub(crate) fn dictionary_len(&self) -> usize {
        self.categories.len()
    }

    /// Borrow the source dictionary in its declared order. This ordinary-host
    /// validation creates no replacement dictionary or code interpretation.
    pub(crate) async fn checked_dictionary(
        &self,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> BuiltinResult<&'a [runmat_value::StringElement]> {
        projection_workspace(runtime)?;
        let mut seen = HashSet::with_capacity(self.categories.len());
        Self::validate_dictionary(
            self.categories,
            runtime,
            || projection_workspace(runtime),
            |label| seen.insert(label),
        )
        .await
    }

    /// Validate the original dictionary using exact scratch under the
    /// row owner's existing budget. General categorical projections retain
    /// their separate capability gates.
    pub(in crate::builtins::table) async fn checked_dictionary_captured(
        &self,
        runtime: &crate::context::RuntimeContext,
        captured: &CapturedHostAllocation,
    ) -> BuiltinResult<&'a [runmat_value::StringElement]> {
        Self::validate_dictionary_values_captured(self.categories, Some(runtime), Some(captured))
            .await
    }

    pub(super) async fn validate_dictionary_values_captured(
        categories: &'a [StringElement],
        runtime: Option<&crate::context::RuntimeContext>,
        captured: Option<&CapturedHostAllocation>,
    ) -> BuiltinResult<&'a [StringElement]> {
        use crate::context::host_allocation::frame_hash_table_retained_bytes;

        let Some((runtime, captured)) = runtime.zip(captured) else {
            projection_workspace(runtime)?;
            let mut seen = HashSet::with_capacity(categories.len());
            return Self::validate_dictionary(
                categories,
                runtime,
                || projection_workspace(runtime),
                |label| seen.insert(label),
            )
            .await;
        };
        let error = |cause| {
            host_allocation_runtime_error(
                Some(runtime),
                "RunMat:categorical:AllocationFailed",
                "categorical dictionary validation allocation failed",
                cause,
            )
        };
        let check = || captured.check(runtime).map_err(error);
        check()?;
        if !captured.is_managed() {
            let mut seen = HashSet::with_capacity(categories.len());
            return Self::validate_dictionary(categories, Some(runtime), check, |label| {
                seen.insert(label)
            })
            .await;
        }
        if categories.is_empty() {
            return Ok(categories);
        }
        let bytes = frame_hash_table_retained_bytes::<&str, ()>(categories.len()).map_err(error)?;
        let plan = HostAllocationPlan::new(0, bytes).map_err(error)?;
        let receipt = captured
            .admit(runtime, plan)
            .map_err(error)?
            .ok_or_else(|| error(HostAllocationError::StaleAuthority))?;
        let allocator = receipt.collection_allocator(runtime).map_err(error)?;
        let mut seen = hashbrown::HashSet::with_hasher_in(
            std::collections::hash_map::RandomState::new(),
            allocator,
        );
        seen.try_reserve(categories.len()).map_err(|_| {
            error(HostAllocationError::Numeric(
                runmat_value::ExactHostNumericAllocationError::AllocationFailed,
            ))
        })?;
        Self::validate_dictionary(categories, Some(runtime), check, |label| seen.insert(label))
            .await
    }

    async fn validate_dictionary(
        categories: &'a [StringElement],
        runtime: Option<&crate::context::RuntimeContext>,
        check: impl Fn() -> BuiltinResult<()>,
        mut insert: impl FnMut(&'a str) -> bool,
    ) -> BuiltinResult<&'a [runmat_value::StringElement]> {
        let mut cooperation = runtime.map(crate::context::RuntimeContext::cpu_cooperation);
        for category in categories {
            check()?;
            let label = category
                .as_str()
                .filter(|label| !label.is_empty())
                .ok_or_else(|| {
                    invalid_variable(
                        "categorical: dictionary labels must be nonempty and nonmissing",
                    )
                })?;
            if !insert(label) {
                return Err(invalid_variable(
                    "categorical: dictionary labels must be unique",
                ));
            }
            if let Some(cooperation) = &mut cooperation {
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
            }
        }
        check()?;
        Ok(categories)
    }

    /// Project observations through the same exact typed decoder. None selects
    /// undefined observations; Some selects a label from the source dictionary.
    /// The caller retains the source root and checks its dictionary once before
    /// a sequence of projections. Each mask keeps the original physical shape.
    pub(crate) async fn observation_mask(
        &self,
        runtime: Option<&crate::context::RuntimeContext>,
        label: Option<&str>,
    ) -> BuiltinResult<crate::execution::RootedValue> {
        let allocation = |cause| {
            host_allocation_runtime_error(
                runtime,
                "RunMat:categorical:AllocationFailed",
                "categorical observation mask allocation failed",
                cause,
            )
        };
        let captured = runtime
            .map(CapturedHostAllocation::capture)
            .transpose()
            .map_err(allocation)?;
        let context = runtime.zip(captured.as_ref());
        let check = || {
            match context {
                Some((runtime, captured)) => captured.check(runtime),
                None => HostAllocationReceipt::policy(None).and_then(|policy| match policy {
                    HostAllocationPolicy::Unbounded => Ok(()),
                    _ => Err(HostAllocationError::StaleAuthority),
                }),
            }
            .map_err(allocation)
        };
        check()?;
        let receipt =
            if let Some((runtime, captured)) = context.filter(|(_, owner)| owner.is_managed()) {
                let bytes = HostAllocationPlan::retained_logical_tensor_bytes(self.shape())
                    .map_err(allocation)?;
                let plan = HostAllocationPlan::new(0, bytes).map_err(allocation)?;
                Some(
                    captured
                        .admit(runtime, plan)
                        .map_err(allocation)?
                        .ok_or_else(|| allocation(HostAllocationError::StaleAuthority))?,
                )
            } else {
                None
            };
        let mut ordinary = if receipt.is_none() {
            vec![0; self.len()]
        } else {
            Vec::new()
        };
        let mut exact = if let Some((receipt, runtime)) = receipt.as_ref().zip(runtime) {
            let permit = receipt.output_permit(runtime).map_err(allocation)?;
            Some(
                ExactHostLogicalTensorAllocation::new(self.shape(), &permit)
                    .map_err(|cause| allocation(cause.into()))?,
            )
        } else {
            None
        };
        let mut cooperation = context.map(|(runtime, captured)| {
            crate::execution::CpuCooperationBudget::new(
                runtime.execution().clone(),
                captured.cancellation_token(),
            )
        });
        let mask = match exact.as_mut() {
            Some(storage) => storage.as_mut_slice(),
            None => ordinary.as_mut_slice(),
        };
        for (index, flag) in mask.iter_mut().enumerate() {
            *flag = u8::from(self.observation_label_at(index)? == label);
            if let Some(cooperation) = &mut cooperation {
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
            }
            check()?;
        }
        check()?;
        let mask = match exact {
            Some(storage) => storage
                .into_array()
                .map_err(|cause| allocation(cause.into()))?,
            None => LogicalArray::new(ordinary, self.shape().to_vec()).map_err(invalid_variable)?,
        };
        let mask =
            crate::execution::RootedValue::in_optional_context(Value::LogicalArray(mask), runtime)?;
        check()?;
        Ok(mask)
    }
    pub(crate) fn len(&self) -> usize {
        self.codes.len()
    }

    /// Undefined or out-of-range codes retain the empty-label behavior of
    /// `categorical_labels`; malformed physical storage remains an error.
    pub(crate) fn label_at(&self, index: usize) -> BuiltinResult<&'a str> {
        let code = self
            .codes
            .numeric_value_at(index)
            .ok_or_else(|| invalid_variable("categorical: invalid numeric code storage"))?;
        Ok(category_label_ref_for_numeric_code(code, self.categories).unwrap_or_default())
    }

    /// Preserve the distinction between undefined observations and malformed
    /// nonmissing codes without allocating an owned label vector first.
    pub(crate) fn observation_label_at(&self, index: usize) -> BuiltinResult<Option<&'a str>> {
        self.observation_index_at(index)
            .map(|index| index.and_then(|index| self.categories[index].as_str()))
    }

    pub(super) fn observation_index_at(&self, index: usize) -> BuiltinResult<Option<usize>> {
        let code = self
            .codes
            .numeric_value_at(index)
            .ok_or_else(|| invalid_variable("categorical: invalid numeric code storage"))?;
        if code.materialize_f64().is_nan() {
            return Ok(None);
        }
        category_index_for_numeric_code(code)
            .filter(|&index| {
                self.categories
                    .get(index)
                    .and_then(|label| label.as_str())
                    .is_some()
            })
            .map(Some)
            .ok_or_else(|| invalid_variable("categorical: category code is out of range"))
    }
}

fn projection_workspace(runtime: Option<&crate::context::RuntimeContext>) -> BuiltinResult<()> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "categorical",
        "observation projection workspace requires an unrestricted host context",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::IntegerStorage;

    #[test]
    fn borrowed_labels_match_owned_labels_for_integer_and_undefined_codes() {
        let codes = Tensor::from_f32(vec![2.0, f32::NAN, 1.5], vec![1, 3]).unwrap();
        let mut object =
            runmat_value::UnboundedObjectBuilder::with_property_capacity(CATEGORICAL_CLASS, 2);
        object.insert("Codes".into(), Value::Tensor(codes));
        object.insert(
            "Categories".into(),
            Value::StringArray(
                StringArray::new(vec!["one".into(), "two".into()], vec![1, 2]).unwrap(),
            ),
        );
        let mut object = object.finish();
        let view = categorical_label_view(&object).unwrap();
        let borrowed = (0..view.len())
            .map(|index| view.label_at(index).unwrap().to_owned())
            .collect::<Vec<_>>();
        assert_eq!(borrowed, categorical_object_labels(&object).unwrap());
        assert_eq!(borrowed, ["two", "", ""]);
        assert_eq!(view.shape(), [1, 3]);
        assert!(!view.is_ordinal());
        assert!(
            futures::executor::block_on(view.observation_mask(None, None)).is_err(),
            "fractional nonmissing codes must not become undefined"
        );

        object
            .try_replace_property_unique(
                "Codes",
                Value::Tensor(
                    Tensor::new_integer(IntegerStorage::U64(vec![2]), vec![1, 1]).unwrap(),
                ),
            )
            .expect("detached fixture has a unique property generation");
        assert_eq!(
            categorical_label_view(&object)
                .unwrap()
                .label_at(0)
                .unwrap(),
            "two"
        );
        let view = categorical_label_view(&object).unwrap();
        let dictionary = futures::executor::block_on(view.checked_dictionary(None)).unwrap();
        assert_eq!(
            dictionary
                .iter()
                .map(|label| label.as_str().unwrap())
                .collect::<Vec<_>>(),
            ["one", "two"]
        );
        let selected =
            futures::executor::block_on(view.observation_mask(None, Some("two"))).unwrap();
        assert!(
            matches!(selected.value(), Value::LogicalArray(mask) if mask.data.as_slice() == [1] && mask.shape.as_slice() == [1,1])
        );
        assert!(futures::executor::block_on(
            view.with_reduced_codes(None, Tensor::new(vec![3.], vec![1, 1]).unwrap())
        )
        .is_err());
        assert_eq!(
            view.observation_label_at(0).unwrap(),
            Some("two"),
            "failed replacement must leave the source generation unchanged"
        );
    }

    #[test]
    fn observation_view_distinguishes_undefined_from_invalid_nonmissing_code() {
        let codes = Tensor::new(vec![f64::NAN, 2.0, 3.0], vec![3, 1]).unwrap();
        let mut object =
            runmat_value::UnboundedObjectBuilder::with_property_capacity(CATEGORICAL_CLASS, 2);
        object.insert("Codes".into(), Value::Tensor(codes));
        object.insert(
            "Categories".into(),
            Value::StringArray(
                StringArray::new(vec!["one".into(), "two".into()], vec![2, 1]).unwrap(),
            ),
        );
        let mut object = object.finish();
        let view = categorical_label_view(&object).unwrap();
        assert_eq!(view.observation_label_at(0).unwrap(), None);
        assert_eq!(view.observation_label_at(1).unwrap(), Some("two"));
        assert!(view.observation_label_at(2).is_err());
        assert!(categorical_observation_labels(&object).is_err());
        assert!(futures::executor::block_on(view.observation_mask(None, None)).is_err());
        for labels in [
            vec!["same".into(), "same".into()],
            vec![runmat_value::StringElement::Missing, "two".into()],
            vec!["".into(), "two".into()],
        ] {
            object
                .try_replace_property_unique(
                    "Categories",
                    Value::StringArray(
                        StringArray::from_elements_unbounded(labels, vec![1, 2]).unwrap(),
                    ),
                )
                .expect("detached fixture");
            let view = categorical_label_view(&object).unwrap();
            assert!(futures::executor::block_on(view.checked_dictionary(None)).is_err());
        }
    }
}
