//! Freeze selected body names/role once on its exact existing definition owner.
use super::*;
use runmat_execution::resource::ExactShared;
use runmat_value::{
    FunctionDefinitionLease, FunctionObservationClassOwner, FunctionObservationMetadata,
    FunctionObservationNameOwner, Utf8Text,
};

#[derive(Clone, Copy)]
pub struct ProfilerNameOwnerRecipe<'a> {
    pub display_name: &'a str,
    pub source_role: runmat_types::FunctionSourceRole,
    pub origin: runmat_execution::FunctionBindingOrigin,
    pub kind: runmat_value::FunctionObservationNameOwnerKind,
}

/// Raw selected-body facts. Qualified binding names are not automatically
/// MATLAB FunctionName/CompleteName formatting for local/nested/class forms.
pub struct ProfilerFunctionMetadataRecipe<'a> {
    pub display_name: &'a str,
    pub qualified_binding_name: Option<&'a str>,
    pub local_name: Option<&'a str>,
    pub source_role: runmat_types::FunctionSourceRole,
    pub class_owner: Option<&'a runmat_types::ClassMethodOwner>,
    pub name_owner: Option<ProfilerNameOwnerRecipe<'a>>,
}
impl ProfilerFunctionMetadataRecipe<'_> {
    fn matches(&self, metadata: &FunctionObservationMetadata) -> bool {
        metadata.matches(
            self.display_name,
            self.qualified_binding_name,
            self.local_name,
            self.source_role,
        ) && match (self.class_owner, metadata.class_owner()) {
            (Some(recipe), Some(owner)) => owner.matches(recipe),
            (None, None) => true,
            _ => false,
        } && match (self.name_owner, metadata.name_owner()) {
            (Some(recipe), Some(owner)) => {
                recipe.display_name == owner.display_name()
                    && recipe.source_role == owner.source_role()
                    && recipe.origin == owner.origin()
                    && recipe.kind == owner.kind()
            }
            // Absence is unavailable selected-view evidence, not a contrary
            // declaration. Preserve the original immutable descriptor, even
            // when a later view could prove more; never fabricate an upgrade.
            _ => true,
        }
    }
}
fn invalid() -> crate::RuntimeError {
    collection_error(ProfilerCollectorError::InvalidDefinitionMetadata)
}
impl RuntimeContext {
    /// The VM supplies the same lease and immutable body it selected for entry.
    /// Cached facts are checked, never overwritten after source/role changes.
    pub fn prepare_profiler_function_metadata(
        &self,
        definition: &FunctionDefinitionLease,
        recipe: ProfilerFunctionMetadataRecipe<'_>,
    ) -> Result<(), crate::RuntimeError> {
        if let Some(metadata) = definition.observation_metadata() {
            return if recipe.matches(metadata) {
                Ok(())
            } else {
                Err(invalid())
            };
        }
        let owner = HostControlAllocationOwner::capture(self)
            .map_err(ProfilerCollectorError::Allocation)
            .map_err(collection_error)?;
        let cancellation = self.cancellation();
        let display = crate::call::argument_text::copy_str(recipe.display_name, Some(self))?;
        let copy_name = |name: Option<&str>| -> Result<Option<Utf8Text>, crate::RuntimeError> {
            name.map(|name| {
                if name == recipe.display_name {
                    Ok(display.clone())
                } else {
                    crate::call::argument_text::copy_str(name, Some(self))
                }
            })
            .transpose()
        };
        let qualified = copy_name(recipe.qualified_binding_name)?;
        let local = copy_name(recipe.local_name)?;
        let class_owner = recipe
            .class_owner
            .map(|owner| -> Result<_, crate::RuntimeError> {
                Ok(FunctionObservationClassOwner::new(
                    copy_name(Some(owner.declaring_class.display_name()))?
                        .expect("present class label"),
                    copy_name(Some(owner.method.display_name()))?.expect("present method label"),
                    owner.is_static,
                    owner.role,
                ))
            })
            .transpose()?;
        let name_owner = recipe
            .name_owner
            .map(|owner| -> Result<_, crate::RuntimeError> {
                Ok(FunctionObservationNameOwner::new(
                    copy_name(Some(owner.display_name))?.expect("present owner label"),
                    owner.source_role,
                    owner.origin,
                    owner.kind,
                ))
            })
            .transpose()?;
        if let Some(owner) = &owner {
            owner
                .checkpoint(self)
                .map_err(ProfilerCollectorError::Allocation)
                .map_err(collection_error)?;
        }
        let claim = owner
            .as_ref()
            .map(|owner| owner.claim(ExactShared::<FunctionObservationMetadata>::requested_bytes()))
            .transpose()
            .map_err(ProfilerCollectorError::Allocation)
            .map_err(collection_error)?;
        let metadata = ExactShared::try_new(FunctionObservationMetadata::new(
            display,
            qualified,
            local,
            recipe.source_role,
            class_owner,
            name_owner,
            claim,
        ))
        .map_err(|_| {
            collection_error(ProfilerCollectorError::Allocation(
                HostAllocationError::Numeric(
                    runmat_value::ExactHostNumericAllocationError::AllocationFailed,
                ),
            ))
        })?;
        if cancellation.is_cancelled() {
            return Err(collection_error(ProfilerCollectorError::Cancelled));
        }
        if let Some(owner) = &owner {
            owner
                .checkpoint(self)
                .map_err(ProfilerCollectorError::Allocation)
                .map_err(collection_error)?;
        }
        // Selected admission may reenter. A winning immutable payload is valid
        // only if it describes this exact same recipe; never retry effects.
        let _ = definition
            .owner_arc()
            .publish_observation_metadata(metadata);
        if definition
            .observation_metadata()
            .is_some_and(|metadata| recipe.matches(metadata))
        {
            Ok(())
        } else {
            Err(invalid())
        }
    }
}
