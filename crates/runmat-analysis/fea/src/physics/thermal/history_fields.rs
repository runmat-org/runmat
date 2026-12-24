//! One definition inventory for thermal history planning and evaluation.
use crate::results::field::{
    RecoveredFieldDefinition, RecoveredFieldEntityDomain, RecoveredFieldError,
    RecoveredFieldNumericRepresentation, RecoveredFieldSupport,
};
use runmat_analysis_core::{FieldLocation, ObservationQuantity, ObservationValueShape};

/// A validated steady solve has one snapshot; transient schedules have at least two.
/// Preserve the shared final-field coordinate instead of inventing a time domain for steady heat.
pub(crate) fn sample(
    sample_count: usize,
    time: f64,
) -> crate::results::field::RecoveredFieldSample {
    if sample_count == 1 {
        crate::results::field::RecoveredFieldSample::Final
    } else {
        crate::results::field::RecoveredFieldSample::TimeSeconds(time)
    }
}

/// (snapshot index, entity count) of every published thermal history: nodal temperature, the
/// three element histories, then the second side's temperature (`interface_nodes` nodes of the
/// bodies on the second side of finite-conductance interfaces) when present.
pub(crate) fn snapshot_entities(
    nodes: usize,
    elements: usize,
    interface_nodes: usize,
) -> Vec<(usize, usize)> {
    let mut entities = vec![(0, nodes), (1, elements), (2, elements), (3, elements)];
    if interface_nodes > 0 {
        entities.push((INTERFACE, interface_nodes));
    }
    entities
}

/// Same ordinal-derived field definition used by publication and preassembly profiling.
/// `side` is the support of the second side's temperature; only that snapshot reads it.
pub(crate) fn snapshot_definition(
    index: usize,
    ordinal: usize,
    side: Option<&RecoveredFieldSupport>,
) -> Result<RecoveredFieldDefinition, RecoveredFieldError> {
    let template = TEMPLATES
        .get(index)
        .or((index == INTERFACE).then_some(&INTERFACE_TEMPLATE))
        .ok_or(RecoveredFieldError::StorageShapeMismatch)?;
    let ids = [
        crate::contracts::fea_thermal_temperature_field_id,
        crate::contracts::fea_thermal_temperature_gradient_field_id,
        crate::contracts::fea_thermal_heat_flux_field_id,
        crate::contracts::fea_thermal_energy_storage_rate_field_id,
        crate::contracts::fea_thermal_interface_temperature_field_id,
    ];
    let definition = RecoveredFieldDefinition::new_derived(
        ids[index](ordinal),
        template.1,
        template.2,
        template.3,
        template.4.clone(),
        RecoveredFieldNumericRepresentation::Real,
        crate::results::field::RecoveredFieldDerivation::Native,
    )?;
    if index != INTERFACE {
        return Ok(definition);
    }
    let side = side
        .filter(|side| side.is_interface_side())
        .ok_or_else(|| {
            RecoveredFieldError::InvalidArtifact(
                "the second side's temperature needs the bodies it belongs to".into(),
            )
        })?;
    definition.with_support(side.clone())
}

/// Upper bound of any second side on `mesh`, for profiles taken before the interfaces are
/// planned: every body, every shared face and `nodes` nodes.
pub(crate) fn side_bound(
    mesh: &runmat_meshing_core::SolverMeshArtifact,
    nodes: usize,
) -> Result<Option<RecoveredFieldSupport>, RecoveredFieldError> {
    if nodes == 0 {
        return Ok(None);
    }
    let regions = mesh
        .topology
        .volume_elements
        .iter()
        .map(|element| &element.region_id)
        .collect::<std::collections::BTreeSet<_>>();
    let interfaces = mesh
        .topology
        .boundary_faces
        .iter()
        .filter(|face| face.role == runmat_meshing_core::BoundaryFaceRole::ConformalInterface)
        .flat_map(|face| &face.provenance)
        .collect::<std::collections::BTreeSet<_>>();
    RecoveredFieldSupport::interface_side(
        regions.into_iter().cloned().collect(),
        interfaces.into_iter().cloned().collect(),
    )
    .map(Some)
}

/// Storage layout of a thermal history snapshot at `step`: its definition's layout at that step.
/// The producer stores values in it and the state-encoding profile charges it.
pub(crate) fn storage_layout(
    definition: &RecoveredFieldDefinition,
    step: usize,
) -> runmat_analysis_core::AnalysisFieldLayout {
    definition.layout().step(step)
}

/// Snapshot index of the second side's temperature, published after the four primary
/// histories when the study has a finite-conductance thermal interface.
pub(crate) const INTERFACE: usize = 4;

/// Temperature at every node, with the second side's value at the nodes of finite-conductance
/// interfaces. At a joint node `thermal.temperature` holds the other side's value.
static INTERFACE_TEMPLATE: (
    &str,
    ObservationQuantity,
    FieldLocation,
    RecoveredFieldEntityDomain,
    ObservationValueShape,
) = (
    "thermal.interface_second_side_temperature",
    ObservationQuantity::Temperature,
    FieldLocation::Node,
    RecoveredFieldEntityDomain::Nodes,
    ObservationValueShape::Scalar,
);

static TEMPLATES: [(
    &str,
    ObservationQuantity,
    FieldLocation,
    RecoveredFieldEntityDomain,
    ObservationValueShape,
); 4] = [
    (
        "thermal.temperature",
        ObservationQuantity::Temperature,
        FieldLocation::Node,
        RecoveredFieldEntityDomain::Nodes,
        ObservationValueShape::Scalar,
    ),
    (
        "thermal.temperature_gradient",
        ObservationQuantity::TemperatureGradient,
        FieldLocation::Element,
        RecoveredFieldEntityDomain::VolumeElements,
        ObservationValueShape::Vector3,
    ),
    (
        "thermal.heat_flux",
        ObservationQuantity::HeatFlux,
        FieldLocation::Element,
        RecoveredFieldEntityDomain::VolumeElements,
        ObservationValueShape::Vector3,
    ),
    (
        "thermal.energy_storage_rate",
        ObservationQuantity::ThermalEnergyStorageRateDensity,
        FieldLocation::Element,
        RecoveredFieldEntityDomain::VolumeElements,
        ObservationValueShape::Scalar,
    ),
];

pub(crate) fn definitions() -> Result<Vec<RecoveredFieldDefinition>, RecoveredFieldError> {
    TEMPLATES
        .iter()
        .map(|(id, quantity, location, domain, shape)| {
            RecoveredFieldDefinition::new(
                *id,
                *quantity,
                *location,
                *domain,
                shape.clone(),
                RecoveredFieldNumericRepresentation::Real,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn snapshot_matches_original_catalog_template_with_less_requested_heap() {
        let ids = [
            crate::contracts::fea_thermal_temperature_field_id,
            crate::contracts::fea_thermal_temperature_gradient_field_id,
            crate::contracts::fea_thermal_heat_flux_field_id,
            crate::contracts::fea_thermal_energy_storage_rate_field_id,
        ];
        for ordinal in [0, 16, usize::MAX] {
            for (index, id) in ids.iter().enumerate() {
                let (actual, _, peak) = crate::topology::measure_test_allocations(|| {
                    snapshot_definition(index, ordinal, None).unwrap()
                });
                let (expected, _, old_peak) = crate::topology::measure_test_allocations(|| {
                    let catalog = definitions().unwrap();
                    let template = &catalog[index];
                    RecoveredFieldDefinition::new_derived(
                        id(ordinal),
                        template.quantity(),
                        template.location(),
                        template.entity_domain(),
                        template.value_shape().clone(),
                        template.numeric_representation(),
                        template.derivation(),
                    )
                    .unwrap()
                });
                assert_eq!(actual, expected);
                assert!(peak < old_peak);
            }
        }
        let id = |name: &str| {
            runmat_meshing_core::PersistentEntityId::new(
                runmat_meshing_core::PersistentEntityKind::Face,
                name.into(),
                Vec::new(),
            )
        };
        let side =
            RecoveredFieldSupport::interface_side(vec![id("body")], vec![id("joint")]).unwrap();
        let second = snapshot_definition(INTERFACE, 0, Some(&side)).unwrap();
        let first = snapshot_definition(0, 0, Some(&side)).unwrap();
        assert_ne!(first.identity(), second.identity());
        assert_eq!(first, snapshot_definition(0, 0, None).unwrap());
        assert!(snapshot_definition(INTERFACE, 0, None).is_err());
        assert!(snapshot_definition(INTERFACE + 1, 0, Some(&side)).is_err());
    }
}
