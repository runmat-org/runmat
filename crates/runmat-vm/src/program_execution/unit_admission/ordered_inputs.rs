//! Hydrate the ordered frame only from the selected compiler product. A
//! retained function body does not own its own portable input declaration.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::{BytecodeSourceRef, FunctionRegistry, VmAssemblyLayout};
use runmat_execution::{ExecutableSourceMapV2, ExecutableUnitManifest, FunctionBindingOrigin};
use runmat_mir::{analysis::AnalysisStore, MirAssembly};
use runmat_types::{CallableIdentity, ProgramFunctionId};

#[cfg(test)]
#[path = "ordered_inputs/fixture.rs"]
pub(crate) mod fixture;

pub(super) fn verify_encoding(
    component: &'static str,
    value: &impl serde::Serialize,
    bytes: &[u8],
) -> Result<(), String> {
    // Reject extra or alternate wire facts before assigning this MIR to a
    // definition. Match Core's canonical component encoding.
    let value = serde_json::to_value(value).map_err(|error| error.to_string())?;
    let canonical = serde_json::to_vec(&value).map_err(|error| error.to_string())?;
    if canonical != bytes {
        return Err(format!(
            "ordered product {component} component is not canonically encoded"
        ));
    }
    Ok(())
}

pub(super) fn hydrate(
    manifest: &ExecutableUnitManifest,
    source_map: &ExecutableSourceMapV2,
    mir: &MirAssembly,
    analysis: &AnalysisStore,
    layout: &VmAssemblyLayout,
    registry: &mut FunctionRegistry,
) -> Result<(), String> {
    let program = manifest
        .identity
        .program
        .identity_digest()
        .map_err(|error| error.to_string())?;
    let mut origins = HashMap::new();
    for (&function, body) in &registry.functions {
        let origin = body
            .binding_origin
            .ok_or("ordered product body lacks its origin")?;
        let expected = FunctionBindingOrigin {
            program,
            function: body.portable_function,
        };
        if body.function != function
            || origin != expected
            || origins.insert(origin.function, function).is_some()
        {
            return Err(
                "ordered product registry does not uniquely own its original bodies".into(),
            );
        }
    }
    let claims = claimed_functions(manifest);
    let mut analysis_owners = HashMap::new();
    let mut analysis_ordinals = HashSet::new();
    let mut repeated_ordinals = HashSet::new();
    for facts in &analysis.functions {
        if !analysis_ordinals.insert(facts.function) {
            repeated_ordinals.insert(facts.function);
        }
        if let Some(CallableIdentity::BoundFunction(function)) = facts.callable.identity.as_ref() {
            analysis_owners
                .entry(*function)
                .and_modify(|owner| *owner = None)
                .or_insert(Some(facts.function));
        }
    }
    let mut prepared = Vec::new();
    for (&function, mir_body) in &mir.bodies {
        if mir_body.abi.ordered_inputs.is_none() {
            continue;
        }
        let selected = mir
            .retained_ordered_function_inputs(function)?
            .ok_or("ordered declaration was absent from its selected MIR body")?;
        let portable = analysis_owners
            .get(&function)
            .copied()
            .flatten()
            .filter(|ordinal| !repeated_ordinals.contains(ordinal))
            .ok_or("ordered declaration has no exact analysis owner")?;
        let metadata = selected.metadata();
        let vm_layout = layout
            .functions
            .get(&function)
            .ok_or("ordered declaration has no exact VM frame layout")?;
        if !source_map.contains_source(metadata.source)
            || origins
                .get(&portable)
                .is_some_and(|local| *local != function)
        {
            return Err(
                "ordered declaration does not have its exact source and body identity".into(),
            );
        }
        let Some(body) = registry.functions.get(&function) else {
            if claims.contains(&portable) {
                return Err(format!(
                    "manifest selects ordered function {portable:?} absent from the executable registry"
                ));
            }
            vm_layout.validate_ordered_input_layout(&selected)?;
            continue;
        };
        if body.portable_function != portable
            || body.source_id != Some(BytecodeSourceRef::Program(metadata.source))
            || body.source_role != metadata.source_role
            || body.class_method_owner != metadata.class_method_owner
            || body.display_name != vm_layout.display_name
        {
            return Err("ordered declaration differs from its selected definition owner".into());
        }
        let checked = vm_layout.project_ordered_function_inputs(&selected, body)?;
        prepared.push((function, Arc::new(checked)));
    }
    for (function, inputs) in prepared {
        let body = registry
            .functions
            .get_mut(&function)
            .expect("exact registry owner was verified before publication");
        body.ordered_inputs = Some(inputs);
    }
    Ok(())
}

/// The manifest can name executable owners independently of the registry.
/// Local instruction edges and outbound static sites are checked by the
/// common static-import validator; imported targets are not local claims.
fn claimed_functions(manifest: &ExecutableUnitManifest) -> HashSet<ProgramFunctionId> {
    manifest
        .identity
        .entrypoint_function
        .into_iter()
        .chain(manifest.regions.iter().map(|region| region.id.function))
        .chain(
            manifest
                .parallel
                .parfor_regions
                .iter()
                .map(|region| region.id.0.function),
        )
        .chain(
            manifest
                .parallel
                .spmd_regions
                .iter()
                .map(|region| region.id.0.function),
        )
        .chain(
            manifest
                .parallel
                .distributed_values
                .iter()
                .map(|value| value.id.function),
        )
        .chain(
            manifest
                .parallel
                .collectives
                .iter()
                .map(|value| value.id.region.0.function),
        )
        .collect()
}
