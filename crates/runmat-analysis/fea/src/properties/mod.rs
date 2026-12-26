//! Compilation of authored property assignments onto canonical formulation elements.

mod beam_stress;
mod compile;
mod contract;
mod identity;
mod preparation;
mod realize;
mod selection;

pub(crate) use preparation::PreparedProperties;

pub(crate) use beam_stress::step_with_determined_outputs;
pub use beam_stress::{
    reads_beam_stress, undetermined_beam_stresses, undetermined_beam_stresses_of_study,
    BEAM_STRESS_UNDETERMINED_CODE,
};
pub use compile::{
    compile_property_map, compile_solid_property_map, compile_structural_property_map,
    compile_thermal_property_map, PropertyCompilationError,
};
pub use contract::{
    CompiledBeamProperty, CompiledElementMaterial, CompiledLaminatePly, CompiledPropertyAudit,
    CompiledPropertyAuditOwner, CompiledPropertyMap, CompiledPropertyMapIdentity,
    CompiledShellProperty, CompiledShellPropertyOwner,
};
pub(crate) use realize::element_cad_entities;
pub use realize::{realize_formulation_properties, PropertyRealizationError};

#[cfg(test)]
mod realize_tests;
#[cfg(test)]
mod tests;
