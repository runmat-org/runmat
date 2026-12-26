//! Beam members and shell faces that a structural study meshes without a section or a material.
//!
//! A `lines` mesh covers every edge of the geometry, so a member with no properties leaves mesh
//! nodes that nothing holds, and the solve cannot start. A section without a material stops the
//! same way. The check names those members before anything is meshed. It reports only what it can
//! tell for certain: two regions that might select the same edge or face count as one.

use std::collections::{BTreeMap, BTreeSet};

use runmat_analysis_core::{
    AuthoredModel, AuthoredPropertyAssignment, AuthoredPropertyTarget, AuthoredRegionSource,
    PhysicsFamily, ProcedureStep,
};
use runmat_geometry_core::{
    GeometryDefinition, GeometryDefinitionSource, GeometryRegionDefinition, GeometryRegionRole,
    GeometryRegionSelector,
};
use runmat_meshing_core::{MeshDefinition, MeshDimension};

use crate::semantic::{CheckedFeaDeclaration, CheckedGeometryInspection};
use crate::FeaDiagnostic;

/// Members one message names before it counts the others.
const NAMED_MEMBERS: usize = 5;

#[derive(Clone, Copy)]
pub(super) enum Missing {
    Section,
    Material,
    Both,
}

pub(super) struct MeshedStudy<'a> {
    pub geometry: &'a GeometryDefinition,
    pub mesh: &'a MeshDefinition,
    pub inspection: Option<&'a CheckedGeometryInspection>,
    pub models: &'a [&'a AuthoredModel],
    pub steps: &'a [ProcedureStep],
}

pub(super) fn require(
    study: &MeshedStudy<'_>,
    declaration: &CheckedFeaDeclaration,
    span: runmat_types::Span,
    diagnostics: &mut Vec<FeaDiagnostic>,
) {
    if !study
        .steps
        .iter()
        .any(|step| step.family == PhysicsFamily::Structural)
    {
        return;
    }
    let mut report = |noun: &str, names: &[&str], missing: Missing| {
        if !names.is_empty() {
            super::lower::error(
                declaration,
                span,
                message(noun, names, missing),
                diagnostics,
            );
        }
    };
    match study.mesh.settings.dimension {
        MeshDimension::Curve => {
            let Some(assigned) = AssignedRegions::of(study, GeometryRegionRole::Edge) else {
                return;
            };
            report(
                "member",
                &assigned.without_material(study),
                Missing::Material,
            );
            report("member", &assigned.bare_edges(study), Missing::Both);
        }
        MeshDimension::Surface => {
            let Some(assigned) = AssignedRegions::of(study, GeometryRegionRole::Face) else {
                return;
            };
            report("face", &assigned.without_material(study), Missing::Material);
        }
        MeshDimension::Solid => {}
    }
}

/// The regions of one role that a model gives a section or a material.
struct AssignedRegions<'a> {
    sections: Vec<&'a GeometryRegionDefinition>,
    materials: Vec<&'a GeometryRegionDefinition>,
}

impl<'a> AssignedRegions<'a> {
    /// `None` when an assignment targets a model input, whose region the study binds elsewhere.
    fn of(study: &MeshedStudy<'a>, role: GeometryRegionRole) -> Option<Self> {
        let mut assigned = Self {
            sections: Vec::new(),
            materials: Vec::new(),
        };
        for model in study.models {
            for assignment in &model.property_assignments {
                if let AuthoredPropertyAssignment::Section { target, .. } = assignment {
                    assigned
                        .sections
                        .extend(assigned_region(study, role, target)?);
                }
            }
            for assignment in &model.material_assignments {
                assigned
                    .materials
                    .extend(assigned_region(study, role, &assignment.target)?);
            }
        }
        Some(assigned)
    }

    fn without_material(&self, study: &MeshedStudy<'_>) -> Vec<&'a str> {
        distinct(self.sections.iter().filter(|section| {
            !self
                .materials
                .iter()
                .any(|material| may_overlap(study.geometry, section, material))
        }))
    }

    /// Edges with neither, by region where the study declares one and by CAD name otherwise.
    fn bare_edges(&self, study: &MeshedStudy<'a>) -> Vec<&'a str> {
        let assigned = || self.sections.iter().chain(&self.materials);
        let mut regions = BTreeMap::new();
        for region in &study.geometry.regions {
            if region.role != GeometryRegionRole::Edge {
                continue;
            }
            if let GeometryRegionSelector::Name(name) = &region.selector {
                regions.entry(name.as_str()).or_insert(region);
            }
        }
        let mut bare = regions
            .values()
            .filter(|region| !assigned().any(|other| may_overlap(study.geometry, region, other)))
            .map(|region| region.region_id.as_str())
            .collect::<Vec<_>>();
        // An edge that no region selects is known only by its name in an imported file.
        let by_name = assigned()
            .map(|region| match &region.selector {
                GeometryRegionSelector::Name(name) => Some(name.as_str()),
                _ => None,
            })
            .collect::<Option<BTreeSet<_>>>();
        if let (GeometryDefinitionSource::Imported(_), Some(by_name), Some(inspection)) =
            (&study.geometry.source, by_name, study.inspection)
        {
            let named = inspection
                .facts
                .authored_names
                .get("edge")
                .into_iter()
                .flatten()
                .map(String::as_str)
                .collect::<BTreeSet<_>>();
            bare.extend(
                named
                    .into_iter()
                    .filter(|name| !by_name.contains(name) && !regions.contains_key(name)),
            );
        }
        bare
    }
}

/// The region of `role` that an assignment targets: `Some(None)` for a target of another role,
/// `None` for a target the check cannot resolve to a region of the geometry.
pub(super) fn assigned_region<'a>(
    study: &MeshedStudy<'a>,
    role: GeometryRegionRole,
    target: &AuthoredPropertyTarget,
) -> Option<Option<&'a GeometryRegionDefinition>> {
    let source = match (role, target) {
        (GeometryRegionRole::Edge, AuthoredPropertyTarget::Beam(source))
        | (GeometryRegionRole::Face, AuthoredPropertyTarget::Shell(source)) => source,
        _ => return Some(None),
    };
    let AuthoredRegionSource::Geometry(reference) = source else {
        return None;
    };
    study
        .geometry
        .regions
        .iter()
        .find(|region| region.region_id == reference.region_id)
        .map(Some)
}

/// Whether two regions of one role can hold the same edge or face. An entity of an imported file
/// carries one name, so two different names there are two different entities.
pub(super) fn may_overlap(
    geometry: &GeometryDefinition,
    first: &GeometryRegionDefinition,
    second: &GeometryRegionDefinition,
) -> bool {
    first.region_id == second.region_id
        || match (&geometry.source, &first.selector, &second.selector) {
            (
                GeometryDefinitionSource::Imported(_),
                GeometryRegionSelector::Name(first),
                GeometryRegionSelector::Name(second),
            ) => first == second,
            _ => true,
        }
}

pub(super) fn distinct<'a, 'b>(
    regions: impl Iterator<Item = &'b &'a GeometryRegionDefinition>,
) -> Vec<&'a str>
where
    'a: 'b,
{
    let mut seen = BTreeSet::new();
    regions
        .map(|region| region.region_id.as_str())
        .filter(|name| seen.insert(*name))
        .collect()
}

/// The names in a sentence: the first five, then how many others there are.
pub(super) fn listed(names: &[&str]) -> String {
    let mut listed = names
        .iter()
        .take(NAMED_MEMBERS)
        .map(|name| format!("`{name}`"))
        .collect::<Vec<_>>();
    match names.len().saturating_sub(NAMED_MEMBERS) {
        0 => {}
        1 => listed.push("1 other".into()),
        others => listed.push(format!("{others} others")),
    }
    let last = listed.pop().unwrap_or_default();
    if listed.is_empty() {
        last
    } else {
        format!("{} and {last}", listed.join(", "))
    }
}

pub(super) fn message(noun: &str, names: &[&str], missing: Missing) -> String {
    let one = names.len() == 1;
    let subject = if one {
        format!("The {noun} {} has", listed(names))
    } else {
        format!("The {noun}s {} have", listed(names))
    };
    let (lacks, give) = match missing {
        Missing::Section => ("no section", "a section"),
        Missing::Material => ("no material", "a material"),
        Missing::Both => ("no section and no material", "both"),
    };
    let (whom, them) = if one { ("it", "it") } else { ("each", "them") };
    format!("{subject} {lacks}. Give {whom} {give}, or delete {them} from the geometry file.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_member_several_and_more_than_five_read_as_sentences() {
        assert_eq!(
            message("member", &["a"], Missing::Section),
            "The member `a` has no section. Give it a section, or delete it from the geometry file."
        );
        assert_eq!(
            message("member", &["a", "b", "c"], Missing::Material),
            "The members `a`, `b` and `c` have no material. Give each a material, or delete them from the geometry file."
        );
        assert_eq!(
            message("member", &["a", "b", "c", "d", "e", "f", "g"], Missing::Both),
            "The members `a`, `b`, `c`, `d`, `e` and 2 others have no section and no material. Give each both, or delete them from the geometry file."
        );
        assert_eq!(
            message("face", &["a", "b", "c", "d", "e", "f"], Missing::Material),
            "The faces `a`, `b`, `c`, `d`, `e` and 1 other have no material. Give each a material, or delete them from the geometry file."
        );
    }
}
