//! Beam members whose section bends differently about its two axes and that have no orientation.
//!
//! The run then turns the section itself: its local y axis, along which the width of a rectangle
//! lies, follows the global axis least in line with the member. The check says so. It stays
//! silent where the turn changes nothing and where another region might orient the same edge.

use runmat_analysis_core::{
    AuthoredModel, AuthoredPropertyAssignment, AuthoredPropertyDefinitionRef,
    AuthoredSectionDefinition, AuthoredSectionSource, PhysicsFamily,
};
use runmat_geometry_core::GeometryRegionRole;
use runmat_meshing_core::MeshDimension;

use super::member_properties::{assigned_region, distinct, listed, may_overlap, MeshedStudy};
use crate::semantic::CheckedFeaDeclaration;
use crate::{FeaDiagnostic, FeaDiagnosticLocation, FeaDiagnosticPhase, FeaDiagnosticSeverity};

/// Relative difference up to which two dimensions or two second moments count as equal.
const EQUAL_RELATIVE: f64 = 1.0e-6;

/// What the run lines up with a global axis, as the message names it.
#[derive(Clone, Copy, PartialEq)]
enum Turned {
    Width,
    LocalY,
}

pub(super) fn advise(
    study: &MeshedStudy<'_>,
    declaration: &CheckedFeaDeclaration,
    span: runmat_types::Span,
    diagnostics: &mut Vec<FeaDiagnostic>,
) {
    if study.mesh.settings.dimension != MeshDimension::Curve
        || !study
            .steps
            .iter()
            .any(|step| step.family == PhysicsFamily::Structural)
    {
        return;
    }
    let Some((members, oriented)) = members(study) else {
        return;
    };
    for turned in [Turned::Width, Turned::LocalY] {
        let names = distinct(
            members
                .iter()
                .filter(|(member, kind)| {
                    *kind == turned
                        && !oriented
                            .iter()
                            .any(|other| may_overlap(study.geometry, member, other))
                })
                .map(|(member, _)| member),
        );
        if !names.is_empty() {
            diagnostics.push(FeaDiagnostic {
                severity: FeaDiagnosticSeverity::Warning,
                ..FeaDiagnostic::error(
                    "fea.semantic.member_orientation",
                    message(&names, turned),
                    FeaDiagnosticPhase::Lowering,
                    Some(FeaDiagnosticLocation {
                        path: declaration.module.clone(),
                        span,
                    }),
                )
            });
        }
    }
}

type Region<'a> = &'a runmat_geometry_core::GeometryRegionDefinition;

type TurnedMember<'a> = (Region<'a>, Turned);

/// The members whose turn matters, and the edges that have an orientation. `None` when an
/// assignment targets a model input, whose region the study binds elsewhere.
fn members<'a>(study: &MeshedStudy<'a>) -> Option<(Vec<TurnedMember<'a>>, Vec<Region<'a>>)> {
    let mut members = Vec::new();
    let mut oriented = Vec::new();
    for model in study.models {
        for assignment in &model.property_assignments {
            match assignment {
                AuthoredPropertyAssignment::Section {
                    section: AuthoredSectionSource::Definition(section),
                    target,
                } => {
                    let region = assigned_region(study, GeometryRegionRole::Edge, target)?;
                    let turned = definition(study.models, section).and_then(turn_that_matters);
                    members.extend(region.zip(turned));
                }
                AuthoredPropertyAssignment::Orientation { target, .. } => {
                    oriented.extend(assigned_region(study, GeometryRegionRole::Edge, target)?);
                }
                AuthoredPropertyAssignment::Layup { .. } => {}
            }
        }
    }
    Some((members, oriented))
}

fn definition<'a>(
    models: &[&'a AuthoredModel],
    section: &AuthoredPropertyDefinitionRef,
) -> Option<&'a AuthoredSectionDefinition> {
    models
        .iter()
        .find(|model| {
            model.module_path == section.module_path && model.model_id == section.model_id
        })?
        .sections
        .iter()
        .find(|definition| definition.id() == section.property_id)
}

fn turn_that_matters(section: &AuthoredSectionDefinition) -> Option<Turned> {
    let (first, second, turned) = match section {
        AuthoredSectionDefinition::RectangularBeam(section) => (
            section.width_m.canonical_value(),
            section.height_m.canonical_value(),
            Turned::Width,
        ),
        AuthoredSectionDefinition::GeneralBeam(section) => (
            section.iy_m4.canonical_value(),
            section.iz_m4.canonical_value(),
            Turned::LocalY,
        ),
        AuthoredSectionDefinition::CircularBeam(_)
        | AuthoredSectionDefinition::TubularBeam(_)
        | AuthoredSectionDefinition::HomogeneousShell(_) => return None,
    };
    ((first - second).abs() > EQUAL_RELATIVE * first.abs().max(second.abs())).then_some(turned)
}

fn message(names: &[&str], turned: Turned) -> String {
    let (subject, their) = if names.len() == 1 {
        (format!("The member {} has", listed(names)), "its")
    } else {
        (format!("The members {} have", listed(names)), "their")
    };
    let turned = match turned {
        Turned::Width => "width",
        Turned::LocalY => "local y axis",
    };
    format!(
        "{subject} no orientation, so RunMat chose how {their} section is turned: its {turned} lies along the global axis that is least in line with the member, for example x for a member along z. If the section should be turned another way, set the orientation."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_member_several_and_more_than_five_read_as_sentences() {
        const REST: &str = "lies along the global axis that is least in line with the member, for example x for a member along z. If the section should be turned another way, set the orientation.";
        assert_eq!(
            message(&["a"], Turned::Width),
            format!("The member `a` has no orientation, so RunMat chose how its section is turned: its width {REST}")
        );
        assert_eq!(
            message(&["a", "b", "c", "d", "e", "f", "g"], Turned::LocalY),
            format!("The members `a`, `b`, `c`, `d`, `e` and 2 others have no orientation, so RunMat chose how their section is turned: its local y axis {REST}")
        );
    }
}
