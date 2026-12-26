//! Which beams and shells the region of an output holds, as far as the check knows.
//!
//! The run selects beam and shell elements by the CAD edge or face they lie on, so an output can
//! name another region than the one the section is assigned to. The check has the names in the CAD
//! file but no mesh. Two regions that select by name are compared by those names. Where a region
//! selects by anything else and the selectors differ, the check leaves the decision to the run.

use runmat_analysis_core::{
    AuthoredPropertyAssignment, AuthoredPropertyTarget, AuthoredRegionSource, ExcitationTarget,
    LineOrSurfaceElement, ObservationTarget, RealizedStudy, SOURCE_QUANTITIES,
};
use runmat_analysis_fea::admission::{AdmissionIssue, OBSERVATION_CODE};
use runmat_analysis_language::{GeometryInspection, GeometryInspectionCapability};
use runmat_geometry_core::{GeometryRegionDefinition, GeometryRegionSelector};

/// The regions of a study's geometry with what the check knows about the CAD file.
pub(super) struct Regions<'a> {
    pub definitions: &'a [GeometryRegionDefinition],
    pub inspection: Option<&'a GeometryInspection>,
}

impl Regions<'_> {
    /// Whether two regions hold a common edge or face. `None` if only the run can tell.
    pub(super) fn share_an_entity(&self, first: &str, second: &str) -> Option<bool> {
        if first == second {
            return Some(true);
        }
        let find = |id: &str| {
            self.definitions
                .iter()
                .find(|region| region.region_id == id)
        };
        let (first, second) = (find(first)?, find(second)?);
        if first.role != second.role {
            return Some(false);
        }
        if first.selector == second.selector {
            return Some(true);
        }
        match (&first.selector, &second.selector) {
            (GeometryRegionSelector::Name(first), GeometryRegionSelector::Name(second)) => {
                let inspection = self.inspection.filter(|inspection| {
                    inspection
                        .capabilities
                        .contains(&GeometryInspectionCapability::AuthoredNames)
                })?;
                Some(
                    inspection
                        .shared_names
                        .iter()
                        .any(|names| names.contains(first) && names.contains(second)),
                )
            }
            (
                GeometryRegionSelector::PersistentId(first),
                GeometryRegionSelector::PersistentId(second),
            ) if first.iter().any(|id| second.contains(id)) => Some(true),
            _ => None,
        }
    }
}

/// Outputs of beam or shell results over a region that certainly holds no beam or shell.
pub(super) fn outputs_without_elements(
    realized: &RealizedStudy,
    regions: &Regions<'_>,
) -> Vec<AdmissionIssue> {
    let assigned = |element: LineOrSurfaceElement| {
        let mut assigned = std::iter::once(&realized.model)
            .chain(&realized.included_models)
            .flat_map(|model| &model.property_assignments)
            .filter_map(|assignment| match (assignment, element) {
                (
                    AuthoredPropertyAssignment::Section {
                        target: AuthoredPropertyTarget::Beam(source),
                        ..
                    },
                    LineOrSurfaceElement::Beam,
                )
                | (
                    AuthoredPropertyAssignment::Section {
                        target: AuthoredPropertyTarget::Shell(source),
                        ..
                    },
                    LineOrSurfaceElement::Shell,
                ) => Some(source),
                _ => None,
            })
            .map(|source| match source {
                AuthoredRegionSource::Geometry(region) => Some(region.region_id.as_str()),
                AuthoredRegionSource::ModelInput(_) => None,
            })
            .collect::<Vec<_>>();
        assigned.sort_unstable();
        assigned.dedup();
        assigned
    };
    let mut issues = Vec::new();
    for spec in realized
        .sequence
        .steps
        .iter()
        .flat_map(|step| &step.observations)
        .filter_map(|request| request.spec())
    {
        let ObservationTarget::Spatial(ExcitationTarget::Region(target)) = &spec.target else {
            continue;
        };
        let Some(element) = spec.quantity.line_or_surface_element() else {
            continue;
        };
        // Without any section, another rule reports the missing one.
        let Some(assigned) = assigned(element)
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .filter(|assigned| !assigned.is_empty())
        else {
            continue;
        };
        if assigned
            .iter()
            .any(|region| regions.share_an_entity(&target.region_id, region) != Some(false))
        {
            continue;
        }
        let quantity = SOURCE_QUANTITIES
            .iter()
            .find(|row| row.quantity == spec.quantity)
            .map_or_else(|| format!("{:?}", spec.quantity), |row| row.name.to_owned());
        let element = element.name();
        let issue = AdmissionIssue {
            code: OBSERVATION_CODE,
            pending: None,
            message: format!(
                "Output `{}` reads `{quantity}` over the region `{}`, which has no {element} \
                 section. Use a region with a {element} section: {}.",
                spec.observation_id.0,
                target.region_id,
                assigned
                    .iter()
                    .map(|region| format!("`{region}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        };
        if !issues.contains(&issue) {
            issues.push(issue);
        }
    }
    issues
}

#[cfg(test)]
#[path = "beam_and_shell_regions_tests.rs"]
mod tests;
