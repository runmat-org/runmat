//! The fields an analysis step publishes for `output <name> = analysis.<step>.field.<location>.<quantity>`.
//! [`step_field_admission`] is the one rule: the checker applies it to every authored field
//! reference ([`super::lower_outputs`]), and Simulation setup's `outputs` item offers exactly the
//! references it admits ([`step_published_fields`]). A reference is admitted when the quantity
//! and location are known, the step's physics produces the quantity
//! ([`runmat_analysis_core::family_produces_observation_quantity`]), and that physics publishes it
//! at the location ([`runmat_analysis_core::published_locations`]) for the step's procedure
//! ([`runmat_analysis_core::procedure_publishes_field`]: a response-spectrum step publishes no
//! nodal reactions, and mode-located fields come from `modal` and `prestressed_modal` steps).
use runmat_analysis_core::{AnalysisProcedure, FieldLocation, PhysicsFamily};

use super::fields::{location_name, FIELD_LOCATIONS};
use super::{field_location, field_reference_type};

/// The diagnostic code of a field reference at a location its step doesn't publish.
pub const FIELD_LOCATION_CODE: &str = "fea.semantic.output.field_location";

/// Why a step can't publish a field reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepFieldRefusal {
    /// The text isn't `field.<location>.<quantity>` with a known location and quantity.
    Unknown,
    /// The step doesn't produce the quantity. Holds the references it publishes.
    NotProduced(Vec<String>),
    /// The step's physics publishes the quantity, at these locations only (`.fea` spellings).
    Location(Vec<&'static str>),
}

impl StepFieldRefusal {
    /// The checker's message for `reference` on step `step`.
    pub fn message(&self, step: &str, reference: &str) -> String {
        match self {
            Self::Unknown => format!("`{reference}` is not a known field reference"),
            Self::NotProduced(published) => {
                let quantity = reference
                    .rsplit('.')
                    .next()
                    .and_then(runmat_analysis_core::ObservationQuantity::from_source_name)
                    .map_or_else(|| reference.to_owned(), |quantity| format!("{quantity:?}"));
                let mut message = format!("analysis step `{step}` does not produce `{quantity}`");
                if !published.is_empty() {
                    message.push_str(&format!(
                        ", so `{reference}` is not available; this kind of step provides {}",
                        published
                            .iter()
                            .map(|name| format!("`{name}`"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                }
                message
            }
            Self::Location(published) => {
                let quantity = reference.rsplit('.').next().unwrap_or(reference);
                format!(
                    "step `{step}` doesn't publish `{quantity}` at this location; it publishes it at {}",
                    published.iter().map(|name| format!("`{name}`")).collect::<Vec<_>>().join(", ")
                )
            }
        }
    }
}

/// Whether a step of `family` running `procedure` publishes `reference`
/// (`field.<location>.<quantity>`).
pub fn step_field_admission(
    family: PhysicsFamily,
    procedure: AnalysisProcedure,
    reference: &str,
) -> Result<(), StepFieldRefusal> {
    let mut parts = reference.split('.');
    let (Some("field"), Some(location), Some(quantity), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(StepFieldRefusal::Unknown);
    };
    let location = field_location(location).ok_or(StepFieldRefusal::Unknown)?;
    let (quantity_kind, _) = field_reference_type(quantity).ok_or(StepFieldRefusal::Unknown)?;
    if !runmat_analysis_core::family_produces_observation_quantity(family, procedure, quantity_kind)
    {
        return Err(not_produced(family, procedure));
    }
    let published = step_locations(family, procedure, quantity_kind);
    if published.is_empty() {
        return Err(not_produced(family, procedure));
    }
    if !published.contains(&location) {
        return Err(StepFieldRefusal::Location(
            published.into_iter().filter_map(location_name).collect(),
        ));
    }
    Ok(())
}

fn not_produced(family: PhysicsFamily, procedure: AnalysisProcedure) -> StepFieldRefusal {
    StepFieldRefusal::NotProduced(step_published_fields(family, procedure))
}

/// The locations a step of `family` running `procedure` publishes `quantity` at.
fn step_locations(
    family: PhysicsFamily,
    procedure: AnalysisProcedure,
    quantity: runmat_analysis_core::ObservationQuantity,
) -> Vec<FieldLocation> {
    runmat_analysis_core::published_locations(family, quantity)
        .into_iter()
        .filter(|location| {
            runmat_analysis_core::procedure_publishes_field(family, procedure, quantity, *location)
        })
        .collect()
}

/// Every field reference a step of `family` running `procedure` publishes today: each
/// source-language quantity at each location [`step_field_admission`] admits it at. In the source-name table's order, locations in
/// [`FIELD_LOCATIONS`] order; a host that offers them in another order keeps only the order.
pub fn step_published_fields(family: PhysicsFamily, procedure: AnalysisProcedure) -> Vec<String> {
    runmat_analysis_core::SOURCE_QUANTITIES
        .iter()
        .filter(|row| {
            runmat_analysis_core::family_produces_observation_quantity(
                family,
                procedure,
                row.quantity,
            ) && field_reference_type(row.name).is_some()
        })
        .flat_map(|row| {
            let published = step_locations(family, procedure, row.quantity);
            FIELD_LOCATIONS
                .iter()
                .filter(move |(_, location)| published.contains(location))
                .map(move |(location, _)| format!("field.{location}.{}", row.name))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_analysis_core::CoupledPhysicsFamily;

    fn fields(family: PhysicsFamily, procedure: AnalysisProcedure) -> Vec<String> {
        step_published_fields(family, procedure)
    }

    #[test]
    fn a_step_publishes_its_physics_fields_and_a_modal_step_its_per_mode_values() {
        let static_fields = fields(PhysicsFamily::Structural, AnalysisProcedure::Static);
        for expected in [
            "field.node.displacement",
            "field.element.von_mises_stress",
            "field.node.von_mises_stress",
            "field.element.stress",
            "field.node.reaction_force",
        ] {
            assert!(
                static_fields.iter().any(|field| field == expected),
                "{expected}: {static_fields:?}"
            );
        }
        assert!(!static_fields
            .iter()
            .any(|field| field == "field.cell.displacement" || field.contains("temperature")));
        // A static step extracts no modes, so it publishes nothing per mode.
        assert!(!static_fields
            .iter()
            .any(|field| field.starts_with("field.mode.")));
        assert_eq!(
            step_field_admission(
                PhysicsFamily::Structural,
                AnalysisProcedure::Static,
                "field.mode.modal_frequency"
            ),
            Err(not_produced(
                PhysicsFamily::Structural,
                AnalysisProcedure::Static
            ))
        );
        // Modal and prestressed modal steps publish their mode shapes and one value per mode.
        for procedure in [
            AnalysisProcedure::ModalExtraction,
            AnalysisProcedure::PrestressedModalExtraction,
        ] {
            let modes = fields(PhysicsFamily::Structural, procedure);
            for expected in [
                "field.node.displacement",
                "field.mode.modal_frequency",
                "field.mode.backward_error",
                "field.mode.eigenvalue",
                "field.mode.modal_participation",
                "field.mode.residual",
            ] {
                assert!(
                    modes.iter().any(|field| field == expected),
                    "{procedure:?} {expected}: {modes:?}"
                );
            }
        }
        // A whole-step residual is a run figure, never an output.
        for family in [
            PhysicsFamily::Structural,
            PhysicsFamily::Thermal,
            PhysicsFamily::Fluid,
        ] {
            assert!(step_field_admission(
                family,
                AnalysisProcedure::Static,
                "field.global.residual"
            )
            .is_err());
        }
        // An acoustic modal step publishes no mode-located outputs.
        assert!(
            !fields(PhysicsFamily::Acoustic, AnalysisProcedure::ModalExtraction)
                .iter()
                .any(|field| field.starts_with("field.mode."))
        );
        let thermal = fields(PhysicsFamily::Thermal, AnalysisProcedure::Static);
        assert!(thermal
            .iter()
            .any(|field| field == "field.node.temperature"));
        assert!(thermal
            .iter()
            .any(|field| field == "field.element.heat_flux"));
        assert!(!thermal.iter().any(|field| field.contains("displacement")));
        let coupled = fields(
            PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical),
            AnalysisProcedure::Static,
        );
        assert!(
            coupled
                .iter()
                .any(|field| field == "field.node.temperature")
                && coupled
                    .iter()
                    .any(|field| field == "field.node.displacement")
        );
        let fluid = fields(PhysicsFamily::Fluid, AnalysisProcedure::Static);
        assert!(
            fluid
                .iter()
                .any(|field| field == "field.cell.fluid_velocity")
                && fluid
                    .iter()
                    .any(|field| field == "field.node.fluid_velocity")
        );
        assert_eq!(
            step_field_admission(
                PhysicsFamily::Thermal,
                AnalysisProcedure::Static,
                "field.node.displacement"
            ),
            Err(not_produced(
                PhysicsFamily::Thermal,
                AnalysisProcedure::Static
            ))
        );
        assert_eq!(
            step_field_admission(
                PhysicsFamily::Thermal,
                AnalysisProcedure::Static,
                "field.node.warmth"
            ),
            Err(StepFieldRefusal::Unknown)
        );
    }

    #[test]
    fn a_statistical_step_publishes_only_the_statistics_its_solver_recovers() {
        for procedure in [
            AnalysisProcedure::ModalResponseSpectrum,
            AnalysisProcedure::RandomResponse,
        ] {
            let published = fields(PhysicsFamily::Structural, procedure);
            assert_eq!(
                published.len(),
                runmat_analysis_core::STATISTICAL_STEP_FIELDS.len(),
                "{published:?}"
            );
            for reference in &published {
                assert_eq!(
                    step_field_admission(PhysicsFamily::Structural, procedure, reference),
                    Ok(())
                );
            }
            let reference = "field.node.velocity";
            let message = step_field_admission(PhysicsFamily::Structural, procedure, reference)
                .unwrap_err()
                .message("shock", reference);
            assert!(message.contains(reference), "{message}");
            for reference in &published {
                assert!(message.contains(reference.as_str()), "{message}");
            }
        }
    }

    #[test]
    fn a_harmonic_step_publishes_no_quadratic_stress_measure() {
        for procedure in [
            AnalysisProcedure::HarmonicResponse,
            AnalysisProcedure::PrestressedHarmonicResponse,
        ] {
            let published = fields(PhysicsFamily::Structural, procedure);
            assert!(published.contains(&"field.element.stress".to_owned()));
            assert!(!published
                .iter()
                .any(|field| field.contains("von_mises") || field.contains("strain_energy")));
        }
    }

    #[test]
    fn a_location_the_physics_does_not_publish_is_refused_naming_the_published_ones() {
        let refusal = step_field_admission(
            PhysicsFamily::Structural,
            AnalysisProcedure::Static,
            "field.cell.displacement",
        );
        assert_eq!(refusal, Err(StepFieldRefusal::Location(vec!["node"])));
        let message = refusal
            .unwrap_err()
            .message("load", "field.cell.displacement");
        assert!(message.contains("`node`"), "{message}");
        // Every published reference passes the admission, and every one parses back.
        for family in [
            PhysicsFamily::Structural,
            PhysicsFamily::Thermal,
            PhysicsFamily::Electromagnetic,
            PhysicsFamily::Acoustic,
            PhysicsFamily::Fluid,
        ] {
            for reference in fields(family, AnalysisProcedure::Static) {
                assert_eq!(
                    step_field_admission(family, AnalysisProcedure::Static, &reference),
                    Ok(()),
                    "{reference}"
                );
            }
        }
    }
}
