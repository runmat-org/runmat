//! Read selected declaration labels without following a later global name.
use super::{FunctionBytecode, FunctionRegistry};
use runmat_hir::FunctionId;
use runmat_runtime::context::ProfilerNameOwnerRecipe;
use runmat_types::FunctionSourceRole;
use runmat_value::FunctionObservationNameOwnerKind;

fn same_unit_source(body: &FunctionBytecode, owner: &FunctionBytecode) -> bool {
    let (Some(body_origin), Some(owner_origin)) = (body.binding_origin, owner.binding_origin)
    else {
        return false;
    };
    body_origin.program == owner_origin.program
        && body_origin.function == body.portable_function
        && owner_origin.function == owner.portable_function
        && body.source_id == owner.source_id
        && body.function != owner.function
        && !std::sync::Arc::ptr_eq(&body.definition_owner, &owner.definition_owner)
        && match (&body.selected_source_owner, &owner.selected_source_owner) {
            (Some(body), Some(owner)) => body.same_issuance(owner),
            (None, None) => true,
            _ => false,
        }
}
impl FunctionRegistry {
    /// Allocation-free exact local portion of the canonical retained resolver.
    pub(super) fn get_owned_local(
        &self,
        function: FunctionId,
        lease: &runmat_value::FunctionDefinitionLease,
    ) -> Option<&FunctionBytecode> {
        if lease.function() != function.0 {
            return None;
        }
        self.functions
            .get(&function)
            .filter(|body| lease.matches(&body.definition_owner))
            .or_else(|| {
                self.retired.get(&function).and_then(|bodies| {
                    bodies
                        .iter()
                        .find(|body| lease.matches(&body.definition_owner))
                })
            })
    }
    fn observation_selected_body(&self, function: FunctionId) -> Option<&FunctionBytecode> {
        match &self.static_overlay {
            Some(overlay) => {
                self.get_owned_local(function, overlay.authority.local_lease(function.0)?)
            }
            None => self.functions.get(&function),
        }
    }
    /// The passed selected view owns every lookup. Captured-site DAG-only
    /// owners remain unavailable rather than allocate traversal scratch here.
    pub(crate) fn profiler_name_owner(
        &self,
        function: FunctionId,
    ) -> Option<(FunctionObservationNameOwnerKind, &FunctionBytecode)> {
        let body = self.observation_selected_body(function)?;
        if let Some(parent) = body.lexical_parent {
            let owner = self.observation_selected_body(parent)?;
            return (same_unit_source(body, owner)
                && body.portable_lexical_parent == Some(owner.portable_function))
            .then_some((FunctionObservationNameOwnerKind::LexicalParent, owner));
        }
        if body.source_role != FunctionSourceRole::Local {
            return None;
        }
        let source = body.source_id?;
        let mut primary = None;
        for &candidate in self.functions_for_source_ref(source) {
            let Some(owner) = self.observation_selected_body(candidate) else {
                continue;
            };
            if owner.source_role == FunctionSourceRole::Primary && same_unit_source(body, owner) {
                if primary.is_some() {
                    return None;
                }
                primary = Some(owner);
            }
        }
        primary.map(|owner| (FunctionObservationNameOwnerKind::SourcePrimary, owner))
    }

    /// Use admitted script provenance when a local function has no callable
    /// primary owner. The script is not in the function registry, and it may
    /// already be running by the time the profiler starts.
    pub(crate) fn profiler_script_name_owner(
        &self,
        function: FunctionId,
    ) -> Option<ProfilerNameOwnerRecipe<'_>> {
        let body = self.observation_selected_body(function)?;
        if body.source_role != FunctionSourceRole::Local
            || body.lexical_parent.is_some()
            || body.portable_lexical_parent.is_some()
            || body.class_method_owner.is_some()
        {
            return None;
        }
        let product = body.selected_executable_product.as_ref()?;
        let source_owner = body.selected_source_owner.as_ref()?;
        let source = body.source_id?.runtime()?;
        let origin = body.binding_origin?;
        let script = product.code().script_entrypoint?;
        let primary = product.code().source_map().entries.first()?;
        // Script admission checks that its entry body owns the first source
        // record. The function must belong to that same issued product and
        // that same source, not just share a path or ordinal with it.
        if origin.program != script.program
            || origin.function != body.portable_function
            || origin == script
            || !source_owner.same_issuance(product.source_owner())
            || source_owner.source_ordinal_for(source) != Some(primary.source_id)
            || product.body_digest(origin).is_none()
        {
            return None;
        }
        Some(ProfilerNameOwnerRecipe {
            display_name: &primary.display_name,
            source_role: FunctionSourceRole::Synthetic,
            origin: script,
            kind: FunctionObservationNameOwnerKind::SourceScript,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_execution::{Digest, FunctionBindingOrigin};
    use runmat_types::{ProgramFunctionId, ProgramSourceId};
    fn body(id: usize, name: &str, role: FunctionSourceRole) -> FunctionBytecode {
        FunctionBytecode {
            function: FunctionId(id),
            display_name: name.into(),
            source_role: role,
            portable_function: ProgramFunctionId(id as u32),
            binding_origin: Some(FunctionBindingOrigin {
                program: Digest::sha256("selected name fixture"),
                function: ProgramFunctionId(id as u32),
            }),
            source_id: Some(crate::BytecodeSourceRef::Program(ProgramSourceId(0))),
            ..FunctionBytecode::default()
        }
    }
    #[test]
    fn selected_parent_and_primary_labels_require_exact_unit_and_source_facts() {
        let primary = body(1, "pkg.main", FunctionSourceRole::Primary);
        let local = body(2, "local", FunctionSourceRole::Local);
        let mut nested = body(3, "nested", FunctionSourceRole::Nested);
        nested.lexical_parent = Some(FunctionId(2));
        nested.portable_lexical_parent = Some(ProgramFunctionId(2));
        let registry = FunctionRegistry::new(std::collections::HashMap::from([
            (primary.function, primary.clone()),
            (local.function, local.clone()),
            (nested.function, nested.clone()),
        ]));
        let (kind, owner) = registry.profiler_name_owner(local.function).unwrap();
        assert_eq!(kind, FunctionObservationNameOwnerKind::SourcePrimary);
        assert!(registry
            .profiler_script_name_owner(local.function)
            .is_none());
        assert!(std::sync::Arc::ptr_eq(
            &owner.definition_owner,
            &primary.definition_owner
        ));
        let (kind, owner) = registry.profiler_name_owner(nested.function).unwrap();
        assert_eq!(kind, FunctionObservationNameOwnerKind::LexicalParent);
        assert!(std::sync::Arc::ptr_eq(
            &owner.definition_owner,
            &local.definition_owner
        ));
        let mut foreign_parent = local.clone();
        foreign_parent.binding_origin.as_mut().unwrap().program = Digest::sha256("later unit");
        let registry = FunctionRegistry::new(std::collections::HashMap::from([
            (foreign_parent.function, foreign_parent),
            (nested.function, nested.clone()),
        ]));
        assert!(registry.profiler_name_owner(nested.function).is_none());
        let mut missing_origin = local.clone();
        missing_origin.binding_origin = None;
        let registry = FunctionRegistry::new(std::collections::HashMap::from([
            (primary.function, primary.clone()),
            (missing_origin.function, missing_origin),
        ]));
        assert!(registry.profiler_name_owner(local.function).is_none());
        let other_primary = body(4, "other", FunctionSourceRole::Primary);
        let registry = FunctionRegistry::new(std::collections::HashMap::from([
            (primary.function, primary),
            (local.function, local.clone()),
            (other_primary.function, other_primary),
        ]));
        assert!(
            registry.profiler_name_owner(local.function).is_none(),
            "ambiguous primary labels are not inferred from a path"
        );
    }
}
