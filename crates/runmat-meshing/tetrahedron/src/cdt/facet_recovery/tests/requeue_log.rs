//! The requeue after a segment split reads the split log instead of rebuilding the segment
//! intervals and the node set from every segment, with the same nodes and intervals.
use super::super::execution::{
    logged_segment_split_nodes, segment_split_nodes, update_protected_edges,
};
use super::super::support_refinement::recovered_segment_edges_of;
use super::*;

fn split_node(index: u8) -> crate::cdt::DelaunayRecoveredSegmentNode {
    crate::cdt::DelaunayRecoveredSegmentNode {
        identity: StableDigest::from_bytes([200 + index; 32]),
        parameter_numerator: 1,
        parameter_exponent: 1,
    }
}

#[test]
fn logged_splits_give_the_rebuilt_nodes_and_intervals() {
    let constraints = constraints(false);
    let recovery = segment_recovery(true, &constraints);
    assert!(recovery.segments.len() >= 2);
    let mut working = FacetRecoveryWorking::new(&recovery);
    let mut protected_edges = recovered_segment_edges(&recovery);
    // Committed splits on two segments, two of them in one interval.
    working.record_segment_split(0, 0, split_node(0)).unwrap();
    working.record_segment_split(0, 0, split_node(1)).unwrap();
    working.record_segment_split(1, 0, split_node(2)).unwrap();
    // A rolled-back scope leaves neither its split nor its log entry.
    working
        .atomic(|working| {
            working.record_segment_split(1, 1, split_node(3))?;
            Ok(((), false))
        })
        .unwrap();
    // A kept scope keeps both.
    working
        .atomic(|working| {
            working.record_segment_split(1, 1, split_node(4))?;
            Ok(((), true))
        })
        .unwrap();
    let rebuilt_nodes = segment_split_nodes(&working, &protected_edges);
    let rebuilt_edges = recovered_segment_edges_of(&working.segments);
    let splits = working
        .drain_segment_splits()
        .expect("no provider replaced the segments");
    // The log holds exactly the four kept splits, not one entry per segment or interval.
    assert_eq!(splits.len(), 4);
    let logged_nodes = logged_segment_split_nodes(&working, &splits).expect("all nodes new");
    assert_eq!(logged_nodes, rebuilt_nodes);
    assert_eq!(logged_nodes.len(), 4);
    update_protected_edges(&working, &mut protected_edges, &splits);
    assert_eq!(protected_edges, rebuilt_edges);
    // The next drain starts empty.
    assert_eq!(
        working.drain_segment_splits().map(|splits| splits.len()),
        Some(0)
    );
}

#[test]
fn a_node_already_on_a_chain_or_a_drain_in_a_scope_rebuilds() {
    let constraints = constraints(false);
    let recovery = segment_recovery(true, &constraints);
    let mut working = FacetRecoveryWorking::new(&recovery);
    // A split by a node that another chain already holds: the log cannot tell old from new.
    let shared = recovery.segments[1].nodes[0];
    working.record_segment_split(0, 0, shared).unwrap();
    let splits = working.drain_segment_splits().unwrap();
    assert!(logged_segment_split_nodes(&working, &splits).is_none());
    // A drain inside an atomic scope asks for a rebuild, and so does the next one.
    working
        .atomic(|working| {
            working.record_segment_split(1, 0, split_node(5))?;
            assert!(working.drain_segment_splits().is_none());
            Ok(((), true))
        })
        .unwrap();
    assert!(working.drain_segment_splits().is_none());
}
