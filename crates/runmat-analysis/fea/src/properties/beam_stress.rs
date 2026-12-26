//! Which stresses the numbers of a beam section determine.
//!
//! A `general_beam` section states numbers instead of a shape. A bending stress needs the distance
//! to the outermost material, which the study may leave at 0. The recovered field then holds 0,
//! because a stored value must be a number; an output in which every value would be such a 0 is
//! left out of the result, and a limit on it stays undecided. The normal stress is left out as soon
//! as one beam it reads has no value, because the largest value could be there. A torsion stress is torsion moment times
//! `torsion_outer_radius` divided by the torsion constant, which is the largest stress of a round
//! section, or of any section whose radius was chosen for it. In both cases the study carries a
//! warning that names the output and the section. `runmat check` and the run give the same one.

use std::{borrow::Cow, collections::BTreeSet};

use runmat_analysis_core::{
    AnalysisModel, AuthoredPropertyAssignment, AuthoredPropertyTarget, AuthoredRegionSource,
    AuthoredSectionDefinition, AuthoredSectionSource, BeamSectionModel, ExcitationTarget,
    ObservationQuantity, ObservationRequest, ObservationSpec, ObservationTarget, ProcedureStep,
    RealizedStudy, RegionTarget, StructuralElementKind,
};
use runmat_meshing_core::{PersistentEntityId, SolverMeshArtifact};

use super::realize::{beam_section, element_cad_entities, rectangle_torsion_modulus};
use crate::assembly::{elements::beam::same_shape as same, section_from_model};
use crate::diagnostics::{FeaDiagnostic, FeaDiagnosticSeverity};

/// Code of the warning that a beam section's numbers don't determine a stress an output asks for.
pub const BEAM_STRESS_UNDETERMINED_CODE: &str = "FEA_BEAM_STRESS_UNDETERMINED";

/// A beam section the study uses, with what it is assigned to.
struct UsedSection<'a> {
    /// The region the section is assigned to by name. A region that isn't known counts as read by
    /// every output.
    region: Option<&'a str>,
    /// The CAD edges of the beams with this section, for a solved model with a mesh.
    edges: &'a [PersistentEntityId],
    section: &'a BeamSectionModel,
}

/// Whether the region of an output holds beams with this section. Two regions can name the same
/// edges.
type Reads<'a> = dyn Fn(&RegionTarget, &UsedSection<'_>) -> bool + 'a;

/// Whether an output of the step can get one of these warnings at all.
pub fn reads_beam_stress(step: &ProcedureStep) -> bool {
    step.observations
        .iter()
        .filter_map(|request| request.spec())
        .any(|spec| {
            matches!(
                spec.quantity,
                ObservationQuantity::BeamBendingStress
                    | ObservationQuantity::BeamTorsionStress
                    | ObservationQuantity::BeamNormalStress
            )
        })
}

/// The warnings of one solved step: one per output and section. `mesh` is the one the model was
/// solved on; it tells which CAD edge each beam lies on.
pub fn undetermined_beam_stresses(
    model: &AnalysisModel,
    mesh: Option<&SolverMeshArtifact>,
    step: &ProcedureStep,
) -> Vec<FeaDiagnostic> {
    warnings(step, &used_sections(model, mesh), &reads_solved)
}

/// The same rule that selects the elements of the output.
fn reads_solved(target: &RegionTarget, beams: &UsedSection<'_>) -> bool {
    beams.region == Some(target.region_id.as_str())
        || beams
            .edges
            .iter()
            .any(|edge| target.matches_persistent_entity(edge))
}

/// The step without the outputs that have no value to store.
pub(crate) fn step_with_determined_outputs<'a>(
    model: &AnalysisModel,
    mesh: Option<&SolverMeshArtifact>,
    step: &'a ProcedureStep,
) -> Cow<'a, ProcedureStep> {
    if !reads_beam_stress(step) {
        return Cow::Borrowed(step);
    }
    let beams = used_sections(model, mesh);
    let left_out = |request: &ObservationRequest| {
        request
            .spec()
            .is_some_and(|spec| is_left_out(spec, &beams, &reads_solved))
    };
    if !step.observations.iter().any(left_out) {
        return Cow::Borrowed(step);
    }
    let mut step = step.clone();
    step.observations.retain(|request| !left_out(request));
    Cow::Owned(step)
}

fn used_sections<'a>(
    model: &'a AnalysisModel,
    mesh: Option<&'a SolverMeshArtifact>,
) -> Vec<UsedSection<'a>> {
    let Some(structural) = &model.structural else {
        return Vec::new();
    };
    let used = structural
        .elements
        .iter()
        .filter_map(|element| match &element.kind {
            StructuralElementKind::Beam(beam) => Some((
                element.region_id.as_str(),
                beam.section_id.as_str(),
                mesh.and_then(|mesh| element_cad_entities(mesh, &element.element_id))
                    .unwrap_or_default(),
            )),
            StructuralElementKind::Shell(_) => None,
        })
        .collect::<BTreeSet<_>>();
    used.into_iter()
        .filter_map(|(region, id, edges)| {
            let section = structural
                .beam_sections
                .iter()
                .find(|section| section.section_id == id)?;
            Some(UsedSection {
                region: Some(region),
                edges,
                section,
            })
        })
        .collect()
}

/// The same warnings before the solve, from the sections the study assigns. `may_share` tells
/// whether two regions can hold the same edge. Where the study alone doesn't answer that, the
/// section counts as read. With several steps a warning names its step, as in the result.
pub fn undetermined_beam_stresses_of_study(
    realized: &RealizedStudy,
    may_share: &dyn Fn(&str, &str) -> bool,
) -> Vec<FeaDiagnostic> {
    let models = || std::iter::once(&realized.model).chain(&realized.included_models);
    let sections = models()
        .flat_map(|model| &model.property_assignments)
        .filter_map(|assignment| {
            let AuthoredPropertyAssignment::Section {
                section: AuthoredSectionSource::Definition(id),
                target: AuthoredPropertyTarget::Beam(target),
            } = assignment
            else {
                return None;
            };
            let definition = models()
                .filter(|model| {
                    model.module_path == id.module_path && model.model_id == id.model_id
                })
                .flat_map(|model| &model.sections)
                .find(|section| section.id() == id.property_id)
                .filter(|section| {
                    !matches!(section, AuthoredSectionDefinition::HomogeneousShell(_))
                })?;
            let region = match target {
                AuthoredRegionSource::Geometry(region) => Some(region.region_id.as_str()),
                AuthoredRegionSource::ModelInput(_) => None,
            };
            Some((region, beam_section(id, definition)))
        })
        .collect::<Vec<_>>();
    let mut beams = sections
        .iter()
        .map(|(region, section)| UsedSection {
            region: *region,
            edges: &[],
            section,
        })
        .collect::<Vec<_>>();
    // The order of the solved model, so that both places give the same list.
    beams.sort_by(|a, b| (a.region, &a.section.section_id).cmp(&(b.region, &b.section.section_id)));
    let reads = |target: &RegionTarget, beams: &UsedSection<'_>| {
        beams
            .region
            .is_none_or(|region| may_share(&target.region_id, region))
    };
    let steps = &realized.sequence.steps;
    let mut found = Vec::new();
    for step in steps {
        for mut warning in warnings(step, &beams, &reads) {
            if steps.len() > 1 {
                warning = warning.in_step(step.step_id.as_str());
            }
            if !found.contains(&warning) {
                found.push(warning);
            }
        }
    }
    found
}

fn warnings(
    step: &ProcedureStep,
    beams: &[UsedSection<'_>],
    reads: &Reads<'_>,
) -> Vec<FeaDiagnostic> {
    let mut found = Vec::new();
    for spec in step
        .observations
        .iter()
        .filter_map(|request| request.spec())
    {
        let left_out = is_left_out(spec, beams, reads);
        let mut named = BTreeSet::new();
        for section in read_sections(spec, beams, reads) {
            if !named.insert(section.section_id.as_str()) {
                continue;
            }
            let name = section
                .section_id
                .rsplit("::")
                .next()
                .unwrap_or(&section.section_id);
            let Some(reason) = reason(section, name, spec.quantity, left_out) else {
                continue;
            };
            found.push(FeaDiagnostic {
                code: BEAM_STRESS_UNDETERMINED_CODE.into(),
                severity: FeaDiagnosticSeverity::Warning,
                message: format!(
                    "Output `{}`{}: {reason}",
                    spec.observation_id.0,
                    if left_out { " isn't in the result" } else { "" }
                ),
            });
        }
    }
    found
}

/// Whether the output has no value that could be used.
fn is_left_out(spec: &ObservationSpec, beams: &[UsedSection<'_>], reads: &Reads<'_>) -> bool {
    let mut read = read_sections(spec, beams, reads).peekable();
    let none = |distance: runmat_types::physical::Length| distance.canonical_value() <= 0.0;
    read.peek().is_some()
        && match spec.quantity {
            ObservationQuantity::BeamBendingStress => {
                read.all(|section| none(section.outer_fiber_y_m) && none(section.outer_fiber_z_m))
            }
            ObservationQuantity::BeamTorsionStress => {
                read.all(|section| none(section.torsion_outer_radius_m))
            }
            // The largest value could be the one that can't be calculated.
            ObservationQuantity::BeamNormalStress => {
                read.any(|section| none(section.outer_fiber_y_m) || none(section.outer_fiber_z_m))
            }
            _ => false,
        }
}

/// The sections of the beams the output reads.
fn read_sections<'a, 'b>(
    spec: &'b ObservationSpec,
    beams: &'b [UsedSection<'a>],
    reads: &'b Reads<'_>,
) -> impl Iterator<Item = &'a BeamSectionModel> + 'b {
    let region = match &spec.target {
        ObservationTarget::Spatial(ExcitationTarget::Region(target)) => Some(target),
        _ => None,
    };
    beams
        .iter()
        .filter(move |beams| region.is_none_or(|target| reads(target, beams)))
        .map(|beams| beams.section)
}

/// Why `quantity` of a beam with this section isn't, or may not be, its largest stress.
fn reason(
    section: &BeamSectionModel,
    name: &str,
    quantity: ObservationQuantity,
    left_out: bool,
) -> Option<String> {
    let stored = if left_out {
        ""
    } else {
        "The 0 stored for it isn't a result. "
    };
    match quantity {
        ObservationQuantity::BeamBendingStress | ObservationQuantity::BeamNormalStress => {
            let missing = missing_outer_distance(section)?;
            let (stress, instead) = if quantity == ObservationQuantity::BeamBendingStress {
                ("bending", "the bending moment")
            } else {
                ("normal", "the axial force and the bending moment")
            };
            Some(format!(
                "the {stress} stress of section `{name}` can't be calculated because its outer \
                 {missing} 0. {stored}Give the distance, or use {instead}."
            ))
        }
        ObservationQuantity::BeamTorsionStress => {
            let radius = section.torsion_outer_radius_m.canonical_value();
            if radius <= 0.0 {
                return Some(format!(
                    "the torsion stress of section `{name}` can't be calculated because its \
                     `torsion_outer_radius` is 0. {stored}Give the radius, or use the torsion moment."
                ));
            }
            (!section_from_model(section).is_round(radius)
                && !has_rectangle_torsion_radius(section))
            .then(|| {
                format!(
                    "the torsion stress of section `{name}` is torsion moment × \
                     `torsion_outer_radius` / torsion constant. That's the largest stress only \
                     for round sections, or if the radius was chosen for this section. \
                     Otherwise, use the torsion moment with the formula for your section."
                )
            })
        }
        _ => None,
    }
}

/// The outer distances that are 0, although a bending stress needs them.
fn missing_outer_distance(section: &BeamSectionModel) -> Option<&'static str> {
    let absent = |distance: runmat_types::physical::Length| distance.canonical_value() <= 0.0;
    match (
        absent(section.outer_fiber_y_m),
        absent(section.outer_fiber_z_m),
    ) {
        (true, true) => Some("distances `outer_fiber_y` and `outer_fiber_z` are"),
        (true, false) => Some("distance `outer_fiber_y` is"),
        (false, true) => Some("distance `outer_fiber_z` is"),
        (false, false) => None,
    }
}

/// Whether the numbers are those of a full rectangle and the torsion radius is the one that gives
/// its largest torsion stress, as it does for every `rectangular_beam`.
fn has_rectangle_torsion_radius(section: &BeamSectionModel) -> bool {
    let (y, z) = (
        section.outer_fiber_y_m.canonical_value(),
        section.outer_fiber_z_m.canonical_value(),
    );
    let area = section.area_m2.canonical_value();
    if y <= 0.0 || z <= 0.0 {
        return false;
    }
    let modulus = rectangle_torsion_modulus(2.0 * y.max(z), 2.0 * y.min(z));
    same(area, 4.0 * y * z)
        && same(section.iy_m4.canonical_value(), area * z * z / 3.0)
        && same(section.iz_m4.canonical_value(), area * y * y / 3.0)
        && same(
            section.torsion_outer_radius_m.canonical_value() * modulus,
            section.torsion_j_m4.canonical_value(),
        )
}

#[cfg(test)]
#[path = "beam_stress_tests.rs"]
mod tests;
