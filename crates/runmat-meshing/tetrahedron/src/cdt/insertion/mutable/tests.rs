use std::collections::BTreeSet;

use runmat_meshing_core::{quality::predicate::PredicateSign, NeverCancelled, StableDigest};

use super::*;
use crate::cdt::insertion::topology_access::TetrahedralTopology;
use crate::cdt::{build_delaunay_volume_point_set, DelaunayPointSetOptions};

fn pseudo_random_nodes(count: u32) -> Vec<DelaunayVolumeNode> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64) / ((1_u64 << 53) as f64)
    };
    (0..count)
        .map(|index| {
            let mut identity = [0_u8; 32];
            identity[..4].copy_from_slice(&(index + 1).to_be_bytes());
            DelaunayVolumeNode::explicit(
                StableDigest::from_bytes(identity),
                [next(), next(), next()],
            )
        })
        .collect()
}

/// The first cell whose circumsphere strictly contains another node, if any.
fn delaunay_violation(topology: &TopologyMutation) -> Option<u32> {
    for index in 0..topology.tetrahedron_slot_count() as u32 {
        let Some(cell) = topology.tetrahedron(index) else {
            continue;
        };
        let mut points = cell
            .vertex_indices
            .map(|vertex| topology.nodes[vertex as usize]);
        if orient_volume_nodes(points).unwrap() == PredicateSign::Negative {
            points.swap(0, 1);
        }
        for (query, node) in topology.nodes.iter().enumerate() {
            if cell.vertex_indices.contains(&(query as u32)) {
                continue;
            }
            if topology
                .insphere_nodes([points[0], points[1], points[2], points[3], *node])
                .unwrap()
                == PredicateSign::Positive
            {
                return Some(index);
            }
        }
    }
    None
}

/// Splits interior edge `edge` at its midpoint through the edge star and runs the link flips.
fn split_and_legalize(
    topology: &mut TopologyMutation,
    edge: [u32; 2],
    identity: StableDigest,
    flips: LinkFlips<'_>,
) -> u32 {
    let [x, y] = edge;
    let star = topology.vertex_stars[x as usize]
        .iter()
        .copied()
        .filter(|index| {
            topology
                .tetrahedron(*index)
                .unwrap()
                .vertex_indices
                .contains(&y)
        })
        .collect::<BTreeSet<_>>();
    let midpoint = std::array::from_fn(|axis| {
        0.5 * (topology.nodes[x as usize].coordinates_m.canonical_value()[axis]
            + topology.nodes[y as usize].coordinates_m.canonical_value()[axis])
    });
    let inserted = topology
        .append_node(DelaunayVolumeNode::explicit(identity, midpoint))
        .unwrap();
    let mut created = Vec::new();
    for index in &star {
        let cell = topology.tetrahedron(*index).unwrap();
        for replaced in [x, y] {
            created.push((
                cell.vertex_indices
                    .map(|vertex| if vertex == replaced { inserted } else { vertex }),
                cell.region_id.clone(),
            ));
        }
    }
    topology.replace_cavity(&star, created).unwrap();
    let mut work = InsertionWork::new(DelaunayInsertionOptions::default(), &NeverCancelled);
    let empty = BTreeSet::new();
    legalize_inserted_node(
        topology,
        inserted,
        &mut Protection::new(&empty),
        true,
        flips,
        &mut work,
    )
    .unwrap();
    inserted
}

fn interior_edges(topology: &TopologyMutation, limit: usize) -> Vec<[u32; 2]> {
    let mut edges = BTreeSet::new();
    for index in 0..topology.tetrahedron_slot_count() as u32 {
        let Some(cell) = topology.tetrahedron(index) else {
            continue;
        };
        if cell.neighbors.iter().any(Option::is_none) {
            continue;
        }
        for first in 0..4 {
            for second in first + 1..4 {
                let mut edge = [cell.vertex_indices[first], cell.vertex_indices[second]];
                edge.sort_unstable();
                edges.insert(edge);
            }
        }
    }
    edges
        .into_iter()
        .filter(|edge| {
            topology.vertex_stars[edge[0] as usize].iter().all(|index| {
                let cell = topology.tetrahedron(*index).unwrap();
                !cell.vertex_indices.contains(&edge[1])
                    || cell.neighbors.iter().all(Option::is_some)
            })
        })
        .take(limit)
        .collect()
}

#[test]
fn complete_link_flips_restore_delaunay_after_edge_star_splits() {
    let canonical = build_delaunay_volume_point_set(
        pseudo_random_nodes(48),
        DelaunayPointSetOptions::default(),
        &NeverCancelled,
    )
    .unwrap();
    let base = TopologyMutation::from_canonical(canonical);
    assert_eq!(delaunay_violation(&base), None);
    let kept = BTreeSet::new();
    let mut two_to_three_stalls = 0;
    let edges = interior_edges(&base, 40);
    assert!(
        edges.len() >= 20,
        "fixture has {} interior edges",
        edges.len()
    );
    for (rank, edge) in edges.into_iter().enumerate() {
        let identity = StableDigest::from_bytes([0xa0 + (rank % 32) as u8; 32]);
        let mut complete = base.clone();
        split_and_legalize(
            &mut complete,
            edge,
            identity,
            LinkFlips::Complete {
                kept_edges: &kept,
                facet_flips: false,
            },
        );
        assert_eq!(
            delaunay_violation(&complete),
            None,
            "complete link flips left an illegal cell after splitting edge {edge:?}"
        );
        let mut partial = base.clone();
        split_and_legalize(&mut partial, edge, identity, LinkFlips::TwoToThree);
        if delaunay_violation(&partial).is_some() {
            two_to_three_stalls += 1;
        }
    }
    // The fixture must exercise link faces that 2-3 flips alone cannot repair.
    assert!(two_to_three_stalls > 0);
}

#[test]
fn complete_link_flips_keep_listed_edges() {
    let canonical = build_delaunay_volume_point_set(
        pseudo_random_nodes(48),
        DelaunayPointSetOptions::default(),
        &NeverCancelled,
    )
    .unwrap();
    let base = TopologyMutation::from_canonical(canonical);
    let edges = interior_edges(&base, 40);
    let all_edges = {
        let mut keys = BTreeSet::new();
        for index in 0..base.tetrahedron_slot_count() as u32 {
            let Some(cell) = base.tetrahedron(index) else {
                continue;
            };
            for first in 0..4 {
                for second in first + 1..4 {
                    let mut key = [
                        base.nodes[cell.vertex_indices[first] as usize].identity,
                        base.nodes[cell.vertex_indices[second] as usize].identity,
                    ];
                    key.sort_unstable();
                    keys.insert(key);
                }
            }
        }
        keys
    };
    for (rank, edge) in edges.into_iter().enumerate() {
        let mut topology = base.clone();
        split_and_legalize(
            &mut topology,
            edge,
            StableDigest::from_bytes([0xa0 + (rank % 32) as u8; 32]),
            LinkFlips::Complete {
                kept_edges: &all_edges,
                facet_flips: false,
            },
        );
        let split = {
            let mut key = edge.map(|vertex| base.nodes[vertex as usize].identity);
            key.sort_unstable();
            key
        };
        for key in all_edges.iter().filter(|key| **key != split) {
            let indices = key.map(|identity| topology.node_index(identity).unwrap());
            assert!(
                topology.has_edge(indices),
                "a 3-2 or 4-4 flip removed kept edge {key:?}"
            );
        }
    }
}

/// A pyramid over the planar quadrilateral A-B-C-E (a protected boundary facet), apex Z the
/// inserted node, with the base triangulated through A-C. E lies inside the circumcircle of the
/// sliver A-B-C, so the face A-C-Z between the two cells is illegal. That face runs through Z,
/// so no link flip reaches it; the boundary facet flip A-C -> B-E repairs it.
#[test]
fn boundary_facet_flip_repairs_an_illegal_face_through_the_inserted_node() {
    let node = |tag: u8, coordinates: [f64; 3]| {
        DelaunayVolumeNode::explicit(StableDigest::from_bytes([tag; 32]), coordinates)
    };
    let nodes = vec![
        node(1, [0.0, 1.0, 0.0]),
        node(2, [-0.05, 0.0, 0.0]),
        node(3, [0.0, -1.0, 0.0]),
        node(4, [0.9, 0.0, 0.0]),
        node(5, [0.2, 0.05, -0.6]),
    ];
    let identities = nodes.iter().map(|node| node.identity).collect::<Vec<_>>();
    let canonical =
        build_delaunay_volume_point_set(nodes, DelaunayPointSetOptions::default(), &NeverCancelled)
            .unwrap();
    let mut topology = TopologyMutation::from_canonical(canonical);
    let index = |slot: usize| topology.node_index(identities[slot]).unwrap();
    let [a, b, c, e, z] = [0, 1, 2, 3, 4].map(index);
    let cells = (0..topology.tetrahedron_slot_count() as u32)
        .filter(|cell| topology.tetrahedron(*cell).is_some())
        .collect::<BTreeSet<_>>();
    assert_eq!(cells.len(), 2, "the pyramid has two cells");
    let region = topology
        .tetrahedron(*cells.first().unwrap())
        .unwrap()
        .region_id
        .clone();
    topology
        .replace_cavity(
            &cells,
            vec![([a, b, c, z], region.clone()), ([a, c, e, z], region)],
        )
        .unwrap();
    assert!(delaunay_violation(&topology).is_some());
    let face = |vertices: [usize; 3]| {
        let mut key = vertices.map(|slot| identities[slot]);
        key.sort_unstable();
        key
    };
    let protected = BTreeSet::from([face([0, 1, 2]), face([0, 2, 3])]);
    let kept = BTreeSet::new();
    let options = DelaunayInsertionOptions::default();

    let mut without = topology.clone();
    let (legal, flips) = legalize_inserted_node_and_check_star_with_facet_flips(
        &mut without,
        z,
        &protected,
        &kept,
        false,
        options,
        &NeverCancelled,
    )
    .unwrap();
    assert!(!legal && flips.is_empty());

    let (legal, flips) = legalize_inserted_node_and_check_star_with_facet_flips(
        &mut topology,
        z,
        &protected,
        &kept,
        true,
        options,
        &NeverCancelled,
    )
    .unwrap();
    assert!(legal);
    assert_eq!(flips.len(), 1);
    let [flip] = flips[..] else { unreachable!() };
    assert_eq!(
        BTreeSet::from(flip.removed),
        BTreeSet::from([face([0, 1, 2]), face([0, 2, 3])])
    );
    assert_eq!(
        BTreeSet::from(flip.created),
        BTreeSet::from([face([1, 3, 0]), face([1, 3, 2])])
    );
    assert_eq!(flip.off_plane, identities[4]);
    assert_eq!(delaunay_violation(&topology), None);
}

/// Insertions whose cavity leaves out one cell whose circumsphere holds the new node, as a
/// cavity cut to stay star-shaped in a non-Delaunay mesh does: legalization then flips link faces.
/// Every exact plan, including those that follow the flips, reads every slot exactly as the
/// applied insertion leaves it.
#[test]
fn planned_insertions_with_link_flips_equal_applied_insertions() {
    let canonical = build_delaunay_volume_point_set(
        pseudo_random_nodes(48),
        DelaunayPointSetOptions::default(),
        &NeverCancelled,
    )
    .unwrap();
    let base = TopologyMutation::from_canonical(canonical);
    let protected = base
        .boundary_faces
        .keys()
        .map(|face| {
            let mut stable = face.map(|vertex| base.nodes[vertex as usize].identity);
            stable.sort_unstable();
            stable
        })
        .collect::<BTreeSet<_>>();
    let options = DelaunayInsertionOptions::default();
    let (mut planned_count, mut flipped) = (0, 0);
    super::planned_flips::take();
    for (rank, mut node) in pseudo_random_nodes(160).into_iter().enumerate().skip(48) {
        let mut identity = [0xee_u8; 32];
        identity[..4].copy_from_slice(&(rank as u32).to_be_bytes());
        node.identity = StableDigest::from_bytes(identity);
        let Ok(full) = crate::cdt::insertion::prepare_delaunay_volume_node_insertion_with_prepared_barriers_from_hint(
            &base, node, &protected, true, None, options, &NeverCancelled,
        ) else {
            continue;
        };
        for dropped in full.removed.iter().copied() {
            let mut removed = full.removed.clone();
            removed.remove(&dropped);
            let mut work = InsertionWork::new(options, &NeverCancelled);
            if removed.is_empty()
                || !super::super::cavity_is_star_shaped(&base, &removed, node, &mut work).unwrap()
            {
                continue;
            }
            let Ok(boundary) = super::super::cavity_boundary(&base, &removed, node, &mut work)
            else {
                continue;
            };
            let prepared = PreparedInsertion {
                node,
                removed,
                boundary,
                region_id: full.region_id.clone(),
            };
            let mut probe = base.clone();
            let inserted = probe.append_node(node).unwrap();
            let Ok(Some(planned)) = plan_prepared_delaunay_volume_node_insertion(
                &probe,
                &prepared,
                inserted,
                &protected,
                true,
                options,
                &NeverCancelled,
            ) else {
                super::planned_flips::take();
                continue;
            };
            let flips = super::planned_flips::take();
            let mut applied = base.clone();
            apply_prepared_delaunay_volume_node_insertion(
                &mut applied,
                prepared,
                &protected,
                true,
                options,
                &NeverCancelled,
            )
            .unwrap();
            let view = crate::cdt::mutation::PlannedTopology::new(&probe, &planned);
            assert_eq!(
                view.tetrahedron_slot_count(),
                applied.tetrahedron_slot_count()
            );
            for slot in 0..applied.tetrahedron_slot_count() as u32 {
                let expected = TetrahedralTopology::tetrahedron(&applied, slot)
                    .map(|cell| (cell.vertex_indices, cell.neighbors, cell.region_id.clone()));
                let actual = view
                    .tetrahedron(slot)
                    .map(|cell| (cell.vertex_indices, cell.neighbors, cell.region_id.clone()));
                assert_eq!(
                    actual, expected,
                    "slot {slot} differs after {flips} planned flips"
                );
            }
            assert_eq!(view.vertex_star(inserted), applied.vertex_star(inserted));
            planned_count += 1;
            flipped += usize::from(flips > 0);
        }
    }
    assert!(
        planned_count > 50 && flipped > 10,
        "{planned_count} plans, {flipped} with flips"
    );
}
