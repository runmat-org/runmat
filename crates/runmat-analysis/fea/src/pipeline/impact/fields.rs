//! The fields an impact run publishes, one row per quantity.
use runmat_analysis_core::{FieldLocation, ObservationQuantity};

use crate::contracts::{
    FEA_FIELD_STRUCTURAL_DISPLACEMENT, FEA_FIELD_STRUCTURAL_REACTION_FORCE,
    FEA_FIELD_STRUCTURAL_STRAIN, FEA_FIELD_STRUCTURAL_STRESS, FEA_FIELD_STRUCTURAL_VON_MISES,
};
use crate::physics::structural::impact::ImpactSnapshot;
use crate::results::field::{
    RecoveredFieldDefinition, RecoveredFieldEntityDomain, RecoveredFieldError,
    RecoveredFieldNumericRepresentation,
};

/// One published quantity and how a snapshot stores it.
pub(super) struct PublishedField {
    pub quantity: ObservationQuantity,
    pub field_id: &'static str,
    pub nodal: bool,
    pub values: fn(&ImpactSnapshot) -> Vec<f64>,
}

impl PublishedField {
    pub fn location(&self) -> FieldLocation {
        if self.nodal {
            FieldLocation::Node
        } else {
            FieldLocation::Element
        }
    }

    pub fn definition(&self) -> Result<RecoveredFieldDefinition, RecoveredFieldError> {
        RecoveredFieldDefinition::new(
            self.field_id,
            self.quantity,
            self.location(),
            if self.nodal {
                RecoveredFieldEntityDomain::Nodes
            } else {
                RecoveredFieldEntityDomain::VolumeElements
            },
            self.quantity.canonical_value_shape(),
            RecoveredFieldNumericRepresentation::Real,
        )
    }
}

fn von_mises(stress: &[f64; 6]) -> f64 {
    let [xx, yy, zz, yz, xz, xy] = *stress;
    (0.5 * ((xx - yy).powi(2) + (yy - zz).powi(2) + (zz - xx).powi(2))
        + 3.0 * (yz * yz + xz * xz + xy * xy))
        .sqrt()
}

/// Published solid tensors hold xx, yy, zz, yz, xz, xy; strain has engineering shear.
fn engineering_strain(strain: &[f64; 6]) -> [f64; 6] {
    let [xx, yy, zz, yz, xz, xy] = *strain;
    [xx, yy, zz, 2.0 * yz, 2.0 * xz, 2.0 * xy]
}

pub(super) fn published_fields() -> [PublishedField; 7] {
    let row = |quantity, field_id, nodal, values| PublishedField {
        quantity,
        field_id,
        nodal,
        values,
    };
    [
        row(
            ObservationQuantity::Displacement,
            FEA_FIELD_STRUCTURAL_DISPLACEMENT,
            true,
            |s| s.displacement.as_flattened().to_vec(),
        ),
        row(
            ObservationQuantity::Velocity,
            "structural.velocity",
            true,
            |s| s.velocity.as_flattened().to_vec(),
        ),
        row(
            ObservationQuantity::Acceleration,
            "structural.acceleration",
            true,
            |s| s.acceleration.as_flattened().to_vec(),
        ),
        row(
            ObservationQuantity::ReactionForce,
            FEA_FIELD_STRUCTURAL_REACTION_FORCE,
            true,
            |s| s.support_force.as_flattened().to_vec(),
        ),
        row(
            ObservationQuantity::Strain,
            FEA_FIELD_STRUCTURAL_STRAIN,
            false,
            |s| s.strain.iter().flat_map(engineering_strain).collect(),
        ),
        row(
            ObservationQuantity::Stress,
            FEA_FIELD_STRUCTURAL_STRESS,
            false,
            |s| s.stress.as_flattened().to_vec(),
        ),
        row(
            ObservationQuantity::VonMisesStress,
            FEA_FIELD_STRUCTURAL_VON_MISES,
            false,
            |s| s.stress.iter().map(von_mises).collect(),
        ),
    ]
}

/// Definitions of the fields an impact run publishes, before any solve.
pub fn field_definition_inventory() -> Result<Vec<RecoveredFieldDefinition>, RecoveredFieldError> {
    published_fields()
        .iter()
        .map(PublishedField::definition)
        .collect()
}
