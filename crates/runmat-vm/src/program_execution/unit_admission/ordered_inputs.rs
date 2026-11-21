//! Hydrate the ordered frame only from the selected compiler product. A
//! retained function body does not own its own portable input declaration.

use std::collections::HashSet;
use std::sync::Arc;

use crate::{BytecodeSourceRef, FunctionRegistry, VmAssemblyLayout};
use runmat_execution::{ExecutableSourceMapV2, FunctionBindingOrigin, ProgramRevision};
use runmat_mir::{analysis::AnalysisStore, MirAssembly};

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
    program: &ProgramRevision,
    source_map: &ExecutableSourceMapV2,
    mir: &MirAssembly,
    analysis: &AnalysisStore,
    layout: &VmAssemblyLayout,
    registry: &mut FunctionRegistry,
) -> Result<(), String> {
    let mut origins = HashSet::new();
    for (&function, body) in &registry.functions {
        let origin = body
            .binding_origin
            .ok_or("ordered product body lacks its origin")?;
        let expected = FunctionBindingOrigin::from_revision(program, body.portable_function)
            .map_err(|error| error.to_string())?;
        if body.function != function || origin != expected || !origins.insert(origin) {
            return Err(
                "ordered product registry does not uniquely own its original bodies".into(),
            );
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
        let facts = analysis
            .function_for_local(function)
            .ok_or("ordered declaration has no exact analysis owner")?;
        let metadata = selected.metadata();
        let body = registry
            .functions
            .get(&function)
            .ok_or("ordered declaration has no exact selected registry body")?;
        let vm_layout = layout
            .functions
            .get(&function)
            .ok_or("ordered declaration has no exact VM frame layout")?;
        if body.portable_function != facts.function
            || body.source_id != Some(BytecodeSourceRef::Program(metadata.source))
            || !source_map.contains_source(metadata.source)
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
