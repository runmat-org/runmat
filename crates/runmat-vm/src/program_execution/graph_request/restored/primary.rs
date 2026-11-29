//! Unit 0 of an admitted graph as a worker session's primary code. A job
//! worker that opens its own pool submits parfor/spmd regions and parfeval
//! calls from this exact code, with the static targets the client sealed.

use super::*;
use runmat_execution::value::{GraphBoundOwner, GraphProgramUnitId, GraphStaticCaller};
use runmat_runtime::source_context::SelectedProgramSourceOwner;
use runmat_value::BoundFunctionBinding;

/// One sealed static site of unit 0 and the exact admitted target it binds.
pub struct SelectedGraphPrimaryStaticTarget {
    pub import: runmat_execution::executable::ExecutableStaticImport,
    pub binding: BoundFunctionBinding,
    pub view: crate::FunctionRegistry,
    pub product: Rc<crate::SelectedExecutableProduct>,
    pub source_owner: SelectedProgramSourceOwner,
}

/// Unit 0's canonical V3 bytes, issued source owner, definitions and sealed
/// static targets, in the unit's own static-import order.
pub struct SelectedGraphPrimaryUnit {
    pub canonical: Arc<[u8]>,
    pub revision: runmat_execution::ProgramRevision,
    pub source_owner: SelectedProgramSourceOwner,
    pub registry: crate::FunctionRegistry,
    pub static_targets: Vec<SelectedGraphPrimaryStaticTarget>,
}

impl RestoredSelectedGraph {
    pub fn primary_unit(&self) -> Result<SelectedGraphPrimaryUnit, RuntimeError> {
        let unit = self
            .code
            .units
            .first()
            .ok_or_else(|| rejected("admitted graph has no primary unit"))?;
        let canonical = Arc::clone(
            unit.canonical_v3()
                .ok_or_else(|| rejected("primary unit has no canonical V3"))?,
        );
        let source_owner = unit
            .selected_source_owner()
            .ok_or_else(|| rejected("primary unit has no issued source owner"))?
            .clone();
        let admitted = crate::admit_executable_unit(&canonical)
            .map_err(|error| rejected(error.to_string()))?;
        let primary = GraphProgramUnitId(0);
        let static_targets = admitted
            .static_imports()
            .iter()
            .map(|import| {
                let caller = match import.caller {
                    runmat_execution::executable::ExecutableStaticCaller::Script => {
                        GraphStaticCaller::Script(primary)
                    }
                    runmat_execution::executable::ExecutableStaticCaller::Function(origin) => {
                        GraphStaticCaller::Function(GraphBoundOwner {
                            unit: primary,
                            origin,
                        })
                    }
                };
                let binding = self
                    .code
                    .static_bindings
                    .get(&(caller, import.site))
                    .cloned()
                    .ok_or("primary static site has no admitted target")?;
                let owner = self.code.owner_for_binding(&binding)?;
                let target = self.code.unit(owner)?;
                let function = runmat_hir::FunctionId(binding.function);
                let view = target
                    .registry()
                    .owned_view(function, &binding.authority)
                    .ok_or("primary static target has no owned view")?;
                let body =
                    super::super::selected::selected_bound_body(target.registry(), &binding)?;
                let product = body
                    .selected_executable_product
                    .clone()
                    .ok_or("primary static target has no selected product")?;
                let source_owner = target
                    .selected_source_owner()
                    .ok_or("primary static target has no issued source owner")?
                    .clone();
                Ok(SelectedGraphPrimaryStaticTarget {
                    import: *import,
                    binding,
                    view,
                    product,
                    source_owner,
                })
            })
            .collect::<Result<Vec<_>, String>>()
            .map_err(rejected)?;
        Ok(SelectedGraphPrimaryUnit {
            canonical,
            revision: unit.revision().clone(),
            source_owner,
            registry: unit.registry().clone(),
            static_targets,
        })
    }
}
