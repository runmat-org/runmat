//! Immutable initial-field admission shared by physical families.
//! Storage, field content identity and partition authority remain with recovered fields.
use runmat_analysis_core::{
    CoordinateFrame, FieldLocation, InitialCondition, InitialFieldArtifactRef, InitialValue,
    ObservationQuantity, ObservationValueShape,
};
use runmat_execution::Digest;
use serde::{Deserialize, Serialize};

use crate::results::field::{
    RecoveredField, RecoveredFieldArtifact, RecoveredFieldDefinition, RecoveredFieldEntityDomain,
    RecoveredFieldNumericRepresentation, RecoveredFieldSupport,
};

use super::{AnalysisExecutionError, AnalysisExecutionResult};
mod selection;
pub(crate) use selection::{
    validate_declarations as validate_initial_field_declarations,
    validate_inventory as validate_initial_field_inventory,
    validate_selection as validate_initial_field_selection,
};

/// A closed source artifact, not permission to execute a consuming initial condition.
/// The consumer must additionally admit its quantity, frame and target topology.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, try_from = "BindingWire")]
pub struct InitialFieldBinding {
    reference: InitialFieldArtifactRef,
    artifact: RecoveredFieldArtifact,
    /// The temperature on the second side of the source run's joints. A joint with a thermal
    /// resistance has two temperatures at a node, and the declared field holds the first side's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    second_side: Option<RecoveredFieldArtifact>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BindingWire {
    reference: InitialFieldArtifactRef,
    artifact: RecoveredFieldArtifact,
    #[serde(default)]
    second_side: Option<RecoveredFieldArtifact>,
}

impl TryFrom<BindingWire> for InitialFieldBinding {
    type Error = AnalysisExecutionError;

    fn try_from(wire: BindingWire) -> Result<Self, Self::Error> {
        let binding = Self::new(wire.reference, wire.artifact)?;
        match wire.second_side {
            Some(side) => binding.with_second_side(side),
            None => Ok(binding),
        }
    }
}

fn invalid(detail: &str) -> AnalysisExecutionError {
    AnalysisExecutionError::Invalid(format!("initial field: {detail}"))
}

impl InitialFieldBinding {
    pub fn new(
        reference: InitialFieldArtifactRef,
        artifact: RecoveredFieldArtifact,
    ) -> AnalysisExecutionResult<Self> {
        let binding = Self {
            reference,
            artifact,
            second_side: None,
        };
        binding.validate()?;
        Ok(binding)
    }

    /// Adds the second side's temperature that the same run saved at the same sample.
    pub fn with_second_side(
        mut self,
        side: RecoveredFieldArtifact,
    ) -> AnalysisExecutionResult<Self> {
        self.second_side = Some(side);
        self.validate()?;
        Ok(self)
    }

    pub fn reference(&self) -> &InitialFieldArtifactRef {
        &self.reference
    }

    pub fn artifact(&self) -> &RecoveredFieldArtifact {
        &self.artifact
    }

    /// The temperature on the second side of the source run's joints, when that run has joints.
    pub fn second_side(&self) -> Option<&RecoveredFieldArtifact> {
        self.second_side.as_ref()
    }

    pub fn validate(&self) -> AnalysisExecutionResult<()> {
        self.artifact
            .validate()
            .map_err(|error| invalid(&error.to_string()))?;
        let content = self
            .reference
            .content_digest
            .parse::<Digest>()
            .map_err(|_| invalid("declaration has no canonical content digest"))?;
        let topology = self
            .reference
            .topology_digest
            .parse::<Digest>()
            .map_err(|_| invalid("declaration has no canonical topology digest"))?;
        if self.reference.artifact_id.trim().is_empty()
            || content != self.artifact.identity().digest()
            || topology != self.artifact.topology_digest
        {
            return Err(invalid(
                "source content or topology differs from its declaration",
            ));
        }
        let field = self.selected_field()?;
        let Some(side) = &self.second_side else {
            return Ok(());
        };
        side.validate()
            .map_err(|error| invalid(&error.to_string()))?;
        if side.recovery_request != self.artifact.recovery_request
            || side.source != self.artifact.source
            || side.topology_digest != self.artifact.topology_digest
            || side.entity_counts != self.artifact.entity_counts
        {
            return Err(invalid(
                "the second side of the joint comes from another result",
            ));
        }
        match side.fields() {
            [second]
                if second.sample() == field.sample()
                    && is_second_side_of(second.definition(), field.definition()) =>
            {
                Ok(())
            }
            _ => Err(invalid(
                "the second side of the joint is not the declared temperature's",
            )),
        }
    }

    fn selected_field(&self) -> AnalysisExecutionResult<&RecoveredField> {
        let mut fields = self
            .artifact
            .fields()
            .iter()
            .filter(|field| field.definition().field_id() == self.reference.field_id);
        let field = fields
            .next()
            .ok_or_else(|| invalid("declared field is absent"))?;
        if fields.next().is_some() {
            // InitialFieldArtifactRef has no sample selector. Do not silently choose a
            // history sample, interpolate it, or use the last value.
            return Err(invalid("declared field has ambiguous samples"));
        }
        Ok(field)
    }

    /// Borrow real SI-valued nodal content in the canonical target storage order.
    /// No topology transfer, frame rotation, device readback or numerical solve occurs here.
    pub fn admit<'a>(
        &'a self,
        condition: &InitialCondition,
        topology_digest: Digest,
        node_count: usize,
    ) -> AnalysisExecutionResult<AdmittedInitialField<'a>> {
        self.validate()?;
        let (reference, frame, quantity, shape) = requirement(condition)?;
        if reference != &self.reference || !matches!(frame, CoordinateFrame::Global) {
            return Err(invalid(
                "condition source or frame differs from the admitted field",
            ));
        }
        if topology_digest != self.artifact.topology_digest
            || node_count == 0
            || node_count != self.artifact.entity_counts.nodes
        {
            return Err(invalid("consumer topology or complete node count differs"));
        }
        let field = self.selected_field()?;
        let definition = field.definition();
        if definition.quantity() != quantity || !is_nodal(definition, &shape) {
            return Err(invalid(
                "quantity, nodal location, shape or real representation differs",
            ));
        }
        // The second side of a joint is saved for its own bodies only.
        if !definition.support().is_complete() {
            return Err(invalid("the saved field covers only part of the mesh"));
        }
        let second_side = self
            .second_side
            .iter()
            .flat_map(RecoveredFieldArtifact::fields)
            .map(|side| {
                let values = physical_values(side)?;
                AnalysisExecutionResult::Ok((side.definition().support(), values))
            })
            .next()
            .transpose()?;
        Ok(AdmittedInitialField {
            binding: self,
            field,
            values: physical_values(field)?,
            second_side,
        })
    }
}

fn physical_values(field: &RecoveredField) -> AnalysisExecutionResult<&[f64]> {
    let values = field
        .storage()
        .as_host_f64()
        .ok_or_else(|| invalid("field must be explicitly materialized on the execution host"))?;
    let temperature = field.definition().quantity() == ObservationQuantity::Temperature;
    if values
        .iter()
        .any(|value| !value.is_finite() || (temperature && *value < 0.0))
    {
        return Err(invalid(
            "field has nonfinite or physically invalid initial values",
        ));
    }
    Ok(values)
}

/// Whether `side` is the temperature that a joint's second bodies have where `field` holds the
/// first bodies'.
pub fn is_second_side_of(
    side: &RecoveredFieldDefinition,
    field: &RecoveredFieldDefinition,
) -> bool {
    let nodal_temperature = |definition: &RecoveredFieldDefinition| {
        definition.quantity() == ObservationQuantity::Temperature
            && is_nodal(definition, &ObservationValueShape::Scalar)
    };
    nodal_temperature(side)
        && nodal_temperature(field)
        && matches!(side.support(), RecoveredFieldSupport::InterfaceSide { .. })
        && field.support().is_complete()
}

/// A validated borrow. The source field identity/sample is retained for consumer evidence.
#[derive(Clone, Copy, Debug)]
pub struct AdmittedInitialField<'a> {
    binding: &'a InitialFieldBinding,
    field: &'a RecoveredField,
    values: &'a [f64],
    second_side: Option<(&'a RecoveredFieldSupport, &'a [f64])>,
}

impl<'a> AdmittedInitialField<'a> {
    pub const fn binding(self) -> &'a InitialFieldBinding {
        self.binding
    }
    pub const fn field(self) -> &'a RecoveredField {
        self.field
    }
    pub const fn values(self) -> &'a [f64] {
        self.values
    }
    /// The bodies on the second side of the source run's joints and, per mesh node, their
    /// temperature.
    pub const fn second_side(self) -> Option<(&'a RecoveredFieldSupport, &'a [f64])> {
        self.second_side
    }
}

/// A saved field that `admit` can take for one of the starts a solver reads from a field.
pub fn can_start_a_study(definition: &RecoveredFieldDefinition) -> bool {
    let shape = match definition.quantity() {
        ObservationQuantity::Temperature | ObservationQuantity::FluidPressure => {
            ObservationValueShape::Scalar
        }
        ObservationQuantity::Displacement
        | ObservationQuantity::Velocity
        | ObservationQuantity::FluidVelocity => ObservationValueShape::Vector3,
        _ => return false,
    };
    is_nodal(definition, &shape) && definition.support().is_complete()
}

/// One real value of `shape` at mesh nodes.
fn is_nodal(definition: &RecoveredFieldDefinition, shape: &ObservationValueShape) -> bool {
    definition.location() == FieldLocation::Node
        && definition.entity_domain() == RecoveredFieldEntityDomain::Nodes
        && definition.value_shape().is_storage_equivalent_to(shape)
        && definition.numeric_representation() == RecoveredFieldNumericRepresentation::Real
}

fn requirement(
    condition: &InitialCondition,
) -> AnalysisExecutionResult<(
    &InitialFieldArtifactRef,
    &CoordinateFrame,
    ObservationQuantity,
    ObservationValueShape,
)> {
    fn source<Q>(
        value: &runmat_analysis_core::InitialConditionValue<Q>,
    ) -> AnalysisExecutionResult<(&InitialFieldArtifactRef, &CoordinateFrame)> {
        match &value.value {
            InitialValue::FieldArtifact(reference) => Ok((reference, &value.frame)),
            _ => Err(invalid("condition is not a field-artifact input")),
        }
    }
    use InitialCondition as C;
    use ObservationQuantity as Q;
    use ObservationValueShape as S;
    let ((reference, frame), quantity, shape) = match condition {
        C::Temperature(value) => (source(value)?, Q::Temperature, S::Scalar),
        C::Displacement(value) => (source(value)?, Q::Displacement, S::Vector3),
        C::Velocity(value) => (source(value)?, Q::Velocity, S::Vector3),
        C::ElectricPotential(value) => (source(value)?, Q::ElectricPotential, S::Scalar),
        C::MagneticVectorPotential(value) => {
            (source(value)?, Q::MagneticVectorPotential, S::Vector3)
        }
        C::AcousticPressure(value) => (source(value)?, Q::AcousticPressure, S::Scalar),
        C::FluidPressure(value) => (source(value)?, Q::FluidPressure, S::Scalar),
        C::FluidVelocity(value) => (source(value)?, Q::FluidVelocity, S::Vector3),
        C::AngularVelocity(_) => {
            return Err(invalid(
                "angular-velocity recovered-field quantity is not defined",
            ))
        }
    };
    Ok((reference, frame, quantity, shape))
}

#[cfg(test)]
mod tests;
