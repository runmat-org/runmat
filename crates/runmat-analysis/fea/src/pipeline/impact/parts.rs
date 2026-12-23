//! Parts of the model: which elements form each part, its name, and which parts are bonded.
use std::collections::{BTreeMap, BTreeSet};

use runmat_analysis_core::AnalysisModel;
use runmat_meshing_core::PersistentEntityId;

use crate::topology::AnalysisProjection;

pub(super) struct Parts {
    /// Part of each element.
    pub of_element: Vec<u32>,
    pub names: Vec<String>,
}

/// One part per mesh region. A part takes the name of the region its material was assigned to;
/// parts that share a name are numbered.
pub(super) fn parts(model: &AnalysisModel, projection: &AnalysisProjection) -> Parts {
    let mut index: BTreeMap<&PersistentEntityId, u32> = BTreeMap::new();
    let mut labels: Vec<Option<String>> = Vec::new();
    let mut of_element = Vec::with_capacity(projection.elements.len());
    for element in &projection.elements {
        let next = index.len() as u32;
        let part = *index.entry(&element.region_id).or_insert(next);
        if part == next {
            labels.push(
                model
                    .material_assignments
                    .iter()
                    .filter_map(|assignment| match assignment.target.scope() {
                        runmat_analysis_core::PropertyRegionScope::Region(selection) => {
                            Some(selection)
                        }
                        runmat_analysis_core::PropertyRegionScope::All => None,
                    })
                    .find(|selection| {
                        selection.matches_persistent_entity(&element.region_id)
                            || element
                                .provenance
                                .iter()
                                .any(|entity| selection.matches_persistent_entity(entity))
                    })
                    .map(|selection| selection.region_id().to_owned()),
            );
        }
        of_element.push(part);
    }
    let base: Vec<String> = labels
        .into_iter()
        .map(|label| label.unwrap_or_else(|| "part".into()))
        .collect();
    let names = base
        .iter()
        .enumerate()
        .map(|(part, name)| {
            if base.len() > 1 && base.iter().filter(|other| *other == name).count() > 1 {
                let number = base[..=part].iter().filter(|other| *other == name).count();
                format!("{name} {number}")
            } else {
                name.clone()
            }
        })
        .collect();
    Parts { of_element, names }
}

/// Pairs of parts joined directly: they share mesh nodes or a tie holds them.
pub(super) fn sharing_nodes(
    projection: &AnalysisProjection,
    of_element: &[u32],
) -> BTreeSet<[u32; 2]> {
    let mut owners: Vec<(usize, u32)> = projection
        .elements
        .iter()
        .zip(of_element)
        .flat_map(|(element, &part)| element.node_indices.iter().map(move |&node| (node, part)))
        .collect();
    owners.sort_unstable();
    owners.dedup();
    let mut pairs = BTreeSet::new();
    for at_node in owners.chunk_by(|a, b| a.0 == b.0) {
        for (index, a) in at_node.iter().enumerate() {
            pairs.extend(at_node[index + 1..].iter().map(|b| [a.1, b.1]));
        }
    }
    pairs
}
