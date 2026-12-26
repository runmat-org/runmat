//! Which stresses the numbers of a beam section determine.
//!
//! A `general_beam` section states numbers instead of a shape. A bending stress needs the distance
//! to the outermost material, which the study may leave at 0. The recovered field then holds 0,
//! because a stored value must be a number; an output in which every value would be such a 0 is
//! left out of the result, and a limit on it stays undecided. A torsion stress is torsion moment times
//! `torsion_outer_radius` divided by the torsion constant, which is the largest stress of a round
//! section, or of any section whose radius was chosen for it. In both cases the study carries a
//! warning that names the output and the section. `runmat check` and the run give the same one.

use std::{borrow::Cow, collections::BTreeSet};

use runmat_analysis_core::{
    AnalysisModel, AuthoredPropertyAssignment, AuthoredPropertyTarget, AuthoredRegionSource,
    AuthoredSectionDefinition, AuthoredSectionSource, BeamSectionModel, ExcitationTarget,
    ObservationQuantity, ObservationRequest, ObservationSpec, ObservationTarget, ProcedureStep,
    RealizedStudy, StructuralElementKind,
};

use super::realize::{beam_section, rectangle_torsion_modulus};
use crate::diagnostics::{FeaDiagnostic, FeaDiagnosticSeverity};

/// Code of the warning that a beam section's numbers don't determine a stress an output asks for.
pub const BEAM_STRESS_UNDETERMINED_CODE: &str = "FEA_BEAM_STRESS_UNDETERMINED";

/// Relative difference up to which numbers given for a section count as those of a round bar, a
/// round tube or a rectangle. It allows for numbers rounded to four digits.
const SAME_SHAPE: f64 = 1.0e-3;

/// A beam section the study uses, with the region it is assigned to. A region that isn't known
/// counts as read by every output.
type UsedSection<'a> = (Option<&'a str>, &'a BeamSectionModel);

/// The warnings of one solved step: one per output and section.
pub fn undetermined_beam_stresses(
    model: &AnalysisModel,
    step: &ProcedureStep,
) -> Vec<FeaDiagnostic> {
    warnings(step, &used_sections(model))
}

/// The step without the outputs that have no value to store.
pub(crate) fn step_with_determined_outputs<'a>(
    model: &AnalysisModel,
    step: &'a ProcedureStep,
) -> Cow<'a, ProcedureStep> {
    let beams = used_sections(model);
    let left_out =
        |request: &ObservationRequest| request.spec().is_some_and(|spec| is_left_out(spec, &beams));
    if !step.observations.iter().any(left_out) {
        return Cow::Borrowed(step);
    }
    let mut step = step.clone();
    step.observations.retain(|request| !left_out(request));
    Cow::Owned(step)
}

fn used_sections(model: &AnalysisModel) -> Vec<UsedSection<'_>> {
    let Some(structural) = &model.structural else {
        return Vec::new();
    };
    let used = structural
        .elements
        .iter()
        .filter_map(|element| match &element.kind {
            StructuralElementKind::Beam(beam) => {
                Some((element.region_id.as_str(), beam.section_id.as_str()))
            }
            StructuralElementKind::Shell(_) => None,
        })
        .collect::<BTreeSet<_>>();
    used.into_iter()
        .filter_map(|(region, id)| {
            let section = structural
                .beam_sections
                .iter()
                .find(|section| section.section_id == id)?;
            Some((Some(region), section))
        })
        .collect()
}

/// The same warnings before the solve, from the sections the study assigns.
pub fn undetermined_beam_stresses_of_study(realized: &RealizedStudy) -> Vec<FeaDiagnostic> {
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
        .map(|(region, section)| (*region, section))
        .collect::<Vec<_>>();
    // The order of the solved model, so that both places give the same list.
    beams.sort_by(|(a, first), (b, second)| (a, &first.section_id).cmp(&(b, &second.section_id)));
    let mut found = Vec::new();
    for step in &realized.sequence.steps {
        for warning in warnings(step, &beams) {
            if !found.contains(&warning) {
                found.push(warning);
            }
        }
    }
    found
}

fn warnings(step: &ProcedureStep, beams: &[UsedSection<'_>]) -> Vec<FeaDiagnostic> {
    let mut found = Vec::new();
    for spec in step
        .observations
        .iter()
        .filter_map(|request| request.spec())
    {
        let left_out = is_left_out(spec, beams);
        let mut named = BTreeSet::new();
        for section in read_sections(spec, beams) {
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

/// Whether the output has no value to store: every value it would hold is one that can't be
/// calculated.
fn is_left_out(spec: &ObservationSpec, beams: &[UsedSection<'_>]) -> bool {
    let mut read = read_sections(spec, beams).peekable();
    let none = |distance: runmat_types::physical::Length| distance.canonical_value() <= 0.0;
    read.peek().is_some()
        && match spec.quantity {
            ObservationQuantity::BeamBendingStress => {
                read.all(|section| none(section.outer_fiber_y_m) && none(section.outer_fiber_z_m))
            }
            ObservationQuantity::BeamTorsionStress => {
                read.all(|section| none(section.torsion_outer_radius_m))
            }
            _ => false,
        }
}

/// The sections of the beams the output reads. A region that no section was assigned to by its own
/// name can be a second name for any of them, so it counts as reading all.
fn read_sections<'a, 'b>(
    spec: &'b ObservationSpec,
    beams: &'b [UsedSection<'a>],
) -> impl Iterator<Item = &'a BeamSectionModel> + 'b {
    let region = match &spec.target {
        ObservationTarget::Spatial(ExcitationTarget::Region(target)) => {
            Some(target.region_id.as_str())
                .filter(|region| beams.iter().any(|(assigned, _)| *assigned == Some(*region)))
        }
        _ => None,
    };
    beams
        .iter()
        .filter(move |(assigned, _)| region.is_none() || assigned.is_none() || *assigned == region)
        .map(|(_, section)| *section)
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
        ObservationQuantity::BeamBendingStress => {
            let missing = missing_outer_distance(section)?;
            Some(format!(
                "the bending stress of section `{name}` can't be calculated because its outer \
                 {missing} 0. {stored}Give the distance, or use the bending moment."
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
            (!is_round(section, radius) && !has_rectangle_torsion_radius(section)).then(|| {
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

/// The outer distances that are 0, although the bending stress needs them.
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

fn same(a: f64, b: f64) -> bool {
    (a - b).abs() <= SAME_SHAPE * a.abs().max(b.abs())
}

/// Whether the numbers are those of a round bar or tube with this outer radius. Only round
/// sections have a torsion constant equal to the sum of both second moments of area; the area
/// then fixes the inner radius, and the second moment must agree with it.
fn is_round(section: &BeamSectionModel, radius: f64) -> bool {
    let (iy, iz) = (
        section.iy_m4.canonical_value(),
        section.iz_m4.canonical_value(),
    );
    let area = section.area_m2.canonical_value();
    let outer = radius * radius;
    let inner = outer - area / std::f64::consts::PI;
    same(iy, iz)
        && same(section.torsion_j_m4.canonical_value(), iy + iz)
        && inner >= -SAME_SHAPE * outer
        && same(iy, area * (outer + inner) / 4.0)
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
