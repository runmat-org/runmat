//! The temperature that solid elements read their elastic coefficients at.
//!
//! It exists only when a material's modulus changes with temperature. The assembly that applies
//! a temperature forms it, and a preload hands it to the steps that follow, so stiffness, load,
//! recovery and the perturbation operators all use the same modulus.
use runmat_analysis_core::{
    MaterialMechanicalModel, TemperatureElasticity, TemperaturePropertyError,
};
use runmat_meshing_core::{SolverMeshArtifact, SolverVolumeElement};
use runmat_types::physical::{MassDensity, Temperature};
use serde::{Deserialize, Serialize};

use super::{
    elements::solid::SolidMaterial,
    solver_solid::{resolve_element_material, solid_material, SolverSolidAssemblyError},
    thermoelastic_load,
};
use crate::{
    execution::SolvedTemperatureField, physics::structural::material::StructuralElementMaterial,
    properties::CompiledPropertyMap, FeaThermoMechanicalContext,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElementTemperature {
    /// One temperature over the element, in kelvin.
    Uniform(f64),
    /// One temperature per element node, in kelvin and element node order.
    Nodal(Vec<f64>),
}

/// One entry per volume element, in mesh order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SolidTemperature(Vec<ElementTemperature>);

/// The elastic coefficients of one element whose modulus follows a nodal temperature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VaryingElasticity {
    pub law: TemperatureElasticity,
    /// In element node order.
    pub nodal_temperature_k: Vec<f64>,
}

impl VaryingElasticity {
    /// Operations of one [`Self::material`]: interpolation over the nodes and the law.
    pub(crate) fn operations(nodes: u64) -> u64 {
        2 * nodes + TemperatureElasticity::OPERATIONS
    }

    pub(crate) fn mechanical(
        &self,
        shapes: &[f64],
    ) -> Result<MaterialMechanicalModel, TemperaturePropertyError> {
        let temperature_k = self
            .nodal_temperature_k
            .iter()
            .zip(shapes)
            .map(|(value, shape)| value * shape)
            .sum::<f64>();
        self.law.at(Temperature::new(temperature_k))
    }

    pub(crate) fn material(
        &self,
        shapes: &[f64],
        density: MassDensity,
    ) -> Result<SolidMaterial, TemperaturePropertyError> {
        self.mechanical(shapes)
            .map(|mechanical| solid(mechanical, density))
    }
}

/// The elastic coefficients of one element.
pub(crate) enum ElementElasticity {
    Constant(SolidMaterial),
    Varying(VaryingElasticity),
}

fn solid(mechanical: MaterialMechanicalModel, density: MassDensity) -> SolidMaterial {
    SolidMaterial {
        youngs_modulus_pa: mechanical.youngs_modulus_pa,
        poisson_ratio: mechanical.poisson_ratio,
        density_kg_per_m3: density,
    }
}

fn varies(mesh: &SolverMeshArtifact, properties: &CompiledPropertyMap) -> bool {
    mesh.topology.volume_elements.iter().any(|element| {
        properties
            .solid_material(element.stable_identity)
            .is_some_and(|owner| owner.material.temperature_elasticity().is_some())
    })
}

impl SolidTemperature {
    /// The prescribed element temperatures; `None` when no modulus depends on them.
    pub(crate) fn prescribed(
        mesh: &SolverMeshArtifact,
        properties: &CompiledPropertyMap,
        context: &FeaThermoMechanicalContext,
    ) -> Result<Option<Self>, SolverSolidAssemblyError> {
        if !varies(mesh, properties) {
            return Ok(None);
        }
        mesh.topology
            .volume_elements
            .iter()
            .map(|element| {
                thermoelastic_load::prescribed_temperature_k(
                    &element.region_id,
                    &element.provenance,
                    context,
                )
                .map(ElementTemperature::Uniform)
                .map_err(|error| {
                    SolverSolidAssemblyError::InvalidMaterialCoverage(error.to_string())
                })
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|elements| Some(Self(elements)))
    }

    /// The solved nodal temperatures; `None` when no modulus depends on them.
    pub(crate) fn solved(
        mesh: &SolverMeshArtifact,
        properties: &CompiledPropertyMap,
        field: &SolvedTemperatureField,
    ) -> Result<Option<Self>, SolverSolidAssemblyError> {
        if !varies(mesh, properties) {
            return Ok(None);
        }
        let nodes = &mesh.topology.nodes;
        if field.node_count() != nodes.len() || !field.all_positive_finite() {
            return Err(SolverSolidAssemblyError::InvalidMaterialCoverage(
                "solved thermal field does not cover every solver node".into(),
            ));
        }
        let index = nodes
            .iter()
            .enumerate()
            .map(|(index, node)| (node.node_id, index))
            .collect::<std::collections::BTreeMap<_, _>>();
        mesh.topology
            .volume_elements
            .iter()
            .enumerate()
            .map(|(position, element)| {
                element
                    .node_ids
                    .iter()
                    .map(|node_id| {
                        index
                            .get(node_id)
                            .map(|&node| field.at(position, node))
                            .ok_or(SolverSolidAssemblyError::UnknownElementNode {
                                element_id: element.element_id,
                                node_id: *node_id,
                            })
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map(ElementTemperature::Nodal)
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|elements| Some(Self(elements)))
    }

    pub(crate) fn elements(&self) -> &[ElementTemperature] {
        &self.0
    }

    pub(crate) fn is_valid(&self) -> bool {
        let valid = |value: &f64| value.is_finite() && *value > 0.0;
        self.0.iter().all(|element| match element {
            ElementTemperature::Uniform(value) => valid(value),
            ElementTemperature::Nodal(values) => !values.is_empty() && values.iter().all(valid),
        })
    }
}

/// The coefficients element `index` of the mesh is assembled and recovered with.
pub(crate) fn element_elasticity(
    index: usize,
    element: &SolverVolumeElement,
    properties: &CompiledPropertyMap,
    temperature: Option<&SolidTemperature>,
) -> Result<(StructuralElementMaterial, ElementElasticity), SolverSolidAssemblyError> {
    let material = resolve_element_material(element, properties)?;
    let declared = solid_material(material);
    let Some(temperature) = temperature else {
        return Ok((material, ElementElasticity::Constant(declared)));
    };
    let Some(law) = properties
        .solid_material(element.stable_identity)
        .and_then(|owner| owner.material.temperature_elasticity())
    else {
        return Ok((material, ElementElasticity::Constant(declared)));
    };
    let elasticity = match temperature.0.get(index) {
        Some(ElementTemperature::Uniform(value)) => ElementElasticity::Constant(solid(
            law.at(Temperature::new(*value)).map_err(property_error)?,
            declared.density_kg_per_m3,
        )),
        Some(ElementTemperature::Nodal(values)) if values.len() == element.node_ids.len() => {
            ElementElasticity::Varying(VaryingElasticity {
                law,
                nodal_temperature_k: values.clone(),
            })
        }
        _ => {
            return Err(SolverSolidAssemblyError::InvalidMaterialCoverage(format!(
                "element {} has no temperature for its elastic modulus",
                element.element_id
            )))
        }
    };
    Ok((material, elasticity))
}

pub(crate) fn property_error(error: TemperaturePropertyError) -> SolverSolidAssemblyError {
    SolverSolidAssemblyError::TemperatureProperty(error.to_string())
}
