use runmat_meshing_size::metric::{
    MetricCombinationRule, MetricContribution, MetricContributionScope, MetricSourceKind,
};

use super::*;
use crate::cdt::DelaunayFacetProvenance;

const TARGET_M: f64 = 4.0;
const COVER_M: f64 = 0.5;

fn entity(kind: PersistentEntityKind, value: &str) -> PersistentEntityId {
    PersistentEntityId::new(kind, value.to_owned(), Vec::new())
}

fn region(value: &str) -> PersistentEntityId {
    entity(PersistentEntityKind::Region, value)
}

fn node(index: u8, point: [f64; 3]) -> DelaunayVolumeNode {
    DelaunayVolumeNode::explicit(StableDigest::from_bytes([index; 32]), point)
}

fn facet(face: &str, nodes: [u8; 3], regions: &[&str]) -> DelaunayFacetProvenance {
    DelaunayFacetProvenance {
        node_identities: nodes.map(|index| StableDigest::from_bytes([index; 32])),
        chart_id: StableDigest::from_bytes([90; 32]),
        entity_ids: vec![entity(PersistentEntityKind::Face, face)],
        region_ids: regions.iter().map(|value| region(value)).collect(),
    }
}

/// The size at a point 0.1 below the plane z = 0, inside the frame. The cover's underside lies
/// in that plane with a fine face size; `interface` lists the regions its facet bounds.
fn frame_size(interface: &[&str]) -> f64 {
    let nodes = [
        node(1, [0.0, 0.0, 0.0]),
        node(2, [10.0, 0.0, 0.0]),
        node(3, [0.0, 10.0, 0.0]),
        node(4, [0.0, 0.0, -10.0]),
        node(5, [10.0, 0.0, -10.0]),
        node(6, [0.0, 10.0, -10.0]),
    ];
    let provenance = DelaunayVolumeProvenance {
        nodes: Vec::new(),
        segments: Vec::new(),
        facets: vec![
            facet("cover-underside", [1, 2, 3], interface),
            facet("frame-floor", [4, 5, 6], &["frame"]),
        ],
    };
    let request = MetricFieldRequest {
        wall_layers: Vec::new(),
        entity_supports: Vec::new(),
        located_sources: Vec::new(),
        combination: MetricCombinationRule::MostRestrictiveIntersection,
        global_metric: MetricTensor3::isotropic_length_m(TARGET_M).unwrap(),
        maximum_grading_ratio: 1.3,
        contributions: vec![MetricContribution {
            source: MetricSourceKind::Proximity,
            scope: MetricContributionScope::Entity {
                entity_id: entity(PersistentEntityKind::Face, "cover-underside"),
            },
            metric: MetricTensor3::isotropic_length_m(COVER_M).unwrap(),
        }],
        cells_across_gap: None,
    };
    NodeSizeField::new(&request, &provenance)
        .unwrap()
        .interior_metric(&nodes, [2.0, 2.0, -0.1], &region("frame"))
        .unwrap()
        .xx
        .sqrt()
        .recip()
}

/// A thin cover seated on a thick frame is meshed apart from it. Measuring the assembled mesh
/// must not grade the cover's fine faces into the frame: its cells were never asked for that
/// size, and the finished mesh was rejected.
#[test]
fn a_face_sizes_only_the_body_it_bounds() {
    assert!((frame_size(&["cover"]) - TARGET_M).abs() < 1.0e-9);
    // Joined by a shared face, the two regions are one body and one sizing field.
    assert!((frame_size(&["cover", "frame"]) - COVER_M).abs() < 1.0e-9);
}

#[test]
fn regions_joined_through_a_third_form_one_body() {
    let provenance = |facets: Vec<DelaunayFacetProvenance>| DelaunayVolumeProvenance {
        nodes: Vec::new(),
        segments: Vec::new(),
        facets,
    };
    let bodies = Bodies::new(&provenance(vec![
        facet("a", [1, 2, 3], &["a"]),
        facet("b", [4, 5, 6], &["b"]),
        facet("c", [7, 8, 9], &["c"]),
        facet("a-c", [1, 2, 9], &["a", "c"]),
    ]));
    let of = |name| bodies.of_region(&region(name)).unwrap();
    assert_eq!(of("a"), of("c"));
    assert_ne!(of("a"), of("b"));
}
