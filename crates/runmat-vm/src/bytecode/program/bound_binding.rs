use runmat_hir::FunctionId;
use runmat_value::{
    BoundFunctionAuthority, BoundFunctionBinding, FunctionDefinitionOwner, LocalExport,
};

use super::FunctionRegistry;

#[path = "bound_binding/selected_sites.rs"]
mod selected_sites;

impl FunctionRegistry {
    /// A source-admitted constructor enters the canonical bound constructor
    /// policy even when its compiler call site carries a local function ID.
    /// Bare VM embeddings retain their separate unselected metadata path.
    pub fn requires_selected_constructor_admission(&self, function: FunctionId) -> bool {
        self.get(function).is_some_and(|body| {
            body.class_method_owner
                .as_ref()
                .is_some_and(|owner| owner.role == runmat_types::ClassMethodRole::Constructor)
                && (body.selected_source_owner.is_some()
                    || body.selected_executable_product.is_some()
                    || body.selected_class_product.is_some())
        })
    }

    /// Bind a selected body's proved imports once at frame admission. The
    /// resulting invocation map retains only code/source/definition leases.
    pub fn bind_selected_body_sites(
        &self,
        runtime: runmat_runtime::context::RuntimeContext,
        binding: &BoundFunctionBinding,
        body: &super::FunctionBytecode,
    ) -> Result<runmat_runtime::context::RuntimeContext, runmat_runtime::RuntimeError> {
        selected_sites::bind_selected_body_sites(runtime, binding, body, self)
    }

    /// Issue one local callable only from the exact selected definition and
    /// its complete retained dependency graph. A reused numeric function ID
    /// or matching display name is never sufficient to select this binding.
    pub fn exact_bound_binding(&self, function: FunctionId) -> Option<BoundFunctionBinding> {
        self.try_exact_bound_binding(function).ok()
    }

    pub(crate) fn try_exact_bound_binding(
        &self,
        function: FunctionId,
    ) -> Result<BoundFunctionBinding, &'static str> {
        let body = self
            .get(function)
            .ok_or("the function body is absent from the selected registry")?;
        let origin = body
            .binding_origin
            .ok_or("the function body has no immutable origin")?;
        let owner = body
            .selected_source_owner
            .as_ref()
            .ok_or("the function body has no issued source owner")?;
        if !owner.is_live() {
            return Err("the function body's source issuer has retired");
        }
        let source = body
            .source_id
            .and_then(super::BytecodeSourceRef::runtime)
            .ok_or("the function body lacks a runtime-issued source reference")?;
        owner
            .source_ordinal_for(source)
            .ok_or("the runtime source reference is outside its original source issuance")?;
        let static_sites = self
            .static_site_leases_for_body(body)
            .ok_or("the function's sealed static-site target leases could not be authenticated")?;
        let mut dependencies = self.definition_dependency_owners_checked(function).map_err(|error|
            match error {
                super::SuperConstructorDependencyError::MissingOrigin => "the exact local dependency graph contains an unavailable body, origin, or import",
                _ => "the exact local dependency graph rejected superclass provenance",
            })?;
        let position = dependencies
            .iter()
            .position(|(id, selected)| {
                *id == function && std::sync::Arc::ptr_eq(selected, &body.definition_owner)
            })
            .ok_or("the dependency graph did not retain the entered definition")?;
        let (_, selected) = dependencies.remove(position);
        let definition = FunctionDefinitionOwner::issue(&selected, function.0);
        let dependencies = dependencies
            .into_iter()
            .map(|(id, selected)| FunctionDefinitionOwner::issue(&selected, id.0))
            .collect();
        Ok(BoundFunctionBinding {
            function: function.0,
            authority: BoundFunctionAuthority::local_with_static_sites(
                owner.session_lease(),
                definition,
                dependencies,
                static_sites,
                LocalExport::Exact(origin),
            ),
        })
    }
}
