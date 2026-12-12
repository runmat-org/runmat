//! The in-place facet cavity reports when the canonical provider declines the same facet, so
//! facet recovery skips the whole-complex rebuild that would end in the same decline.
use super::*;
use std::collections::BTreeSet;

/// The bipyramid around edge pq plus one cell `abpr` outside face abp. The refill of facet abc
/// creates cell abcp, whose circumsphere (radius 5 about the origin) strictly contains r.
fn recovery_with_outside_apex() -> (DelaunayConstraints, DelaunaySegmentRecovery) {
    let mut constraints = constraints(false);
    let segments = segment_recovery(true, &constraints).segments;
    constraints.nodes.push(DelaunayConstraintNode {
        identity: StableDigest::from_bytes([60; 32]),
        source_vertex_id: None,
        coordinates_m:
            runmat_types::physical::Quantity::<runmat_types::physical::kind::Position, _>::new([
                2.0, 2.0, 2.0,
            ]),
    });
    let topology = build_delaunay_volume_topology(
        constraints.volume_nodes(),
        vec![[3, 4, 0, 1], [3, 4, 1, 2], [3, 4, 2, 0], [1, 0, 3, 5]],
        DelaunayTopologyOptions::default(),
        &NeverCancelled,
    )
    .unwrap();
    let recovery = DelaunaySegmentRecovery {
        topology,
        segments,
        steiner_node_identities: Vec::new(),
        recovery_passes: 0,
    };
    (constraints, recovery)
}

#[test]
fn in_place_cavity_reports_a_decline_the_canonical_provider_shares() {
    let (constraints, recovery) = recovery_with_outside_apex();
    let facet = constraints.facets[0]
        .vertex_indices
        .map(|index| constraints.nodes[index as usize].identity);
    let protected_edges = recovered_segment_edges(&recovery);
    let mut working = FacetRecoveryWorking::new(&recovery);
    let mut work = FacetRecoveryWork::new(DelaunayFacetRecoveryOptions::default(), &NeverCancelled);
    let mut protected_faces = BTreeSet::new();
    let outcome = working
        .atomic(|working| {
            let outcome = try_recover_facet_with_cavity_in_place(
                working,
                facet,
                &mut protected_faces,
                &protected_edges,
                0,
                &mut work,
            )?;
            let changed = matches!(outcome, InPlaceCavity::Recovered(_));
            Ok((outcome, changed))
        })
        .unwrap();
    let reason = work.last_rejection().unwrap_or_default().to_owned();
    assert!(
        matches!(outcome, InPlaceCavity::CanonicalDeclines),
        "in-place outcome was not a shared decline: {reason}"
    );
    assert!(
        reason.contains("strictly inside its circumsphere"),
        "{reason}"
    );
    // The facet was protected only while the step ran.
    assert!(protected_faces.is_empty());

    let mut work = FacetRecoveryWork::new(DelaunayFacetRecoveryOptions::default(), &NeverCancelled);
    let canonical =
        super::cavity::try_recover_facet_with_cavity(&recovery, facet, &[], 0, &mut work).unwrap();
    assert!(
        canonical.is_none(),
        "the canonical provider recovered a facet the in-place path reported as declined"
    );
}
