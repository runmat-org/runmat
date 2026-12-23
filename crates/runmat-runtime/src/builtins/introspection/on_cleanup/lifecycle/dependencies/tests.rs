use super::*;

fn identities(count: usize) -> Vec<ActiveCleanupIdentity> {
    (0..count)
        .map(|ordinal| ActiveCleanupIdentity {
            ordinal: ordinal as u64,
        })
        .collect()
}

#[test]
fn dependency_precedes_captured_target_regardless_of_registration_order() {
    // B has the lower ordinal, but A's callback captures B.
    let active = identities(2);
    let graph = RegisteredRootReachability::from_rows(
        vec![false, false],
        vec![vec![false, false], vec![true, false]],
    )
    .unwrap();
    let mut selected = vec![false; 2];
    assert!(mark_admissible_batch(&active, &graph, &mut selected));
    assert_eq!(selected, vec![false, true]);
}

#[test]
fn source_cycle_precedes_downstream_cycle() {
    let active = identities(4);
    // 2<->3 is a source cycle and reaches the earlier-ordinal 0<->1 cycle.
    let graph = RegisteredRootReachability::from_rows(
        vec![false; 4],
        vec![
            vec![true, true, false, false],
            vec![true, true, false, false],
            vec![true, true, true, true],
            vec![true, true, true, true],
        ],
    )
    .unwrap();
    let mut selected = vec![false; 4];
    assert!(mark_admissible_batch(&active, &graph, &mut selected));
    assert_eq!(selected, vec![false, false, true, false]);
}

#[test]
fn external_alias_defers_target_even_with_no_active_dependency() {
    let active = identities(2);
    let graph = RegisteredRootReachability::from_rows(
        vec![true, false],
        vec![vec![false; 2], vec![false; 2]],
    )
    .unwrap();
    let mut selected = vec![false; 2];
    assert!(mark_admissible_batch(&active, &graph, &mut selected));
    assert_eq!(selected, vec![false, true]);
}

#[test]
fn independent_sources_share_one_admission_snapshot() {
    let active = identities(4);
    let graph =
        RegisteredRootReachability::from_rows(vec![false; 4], vec![vec![false; 4]; 4]).unwrap();
    let mut selected = vec![false; 4];
    assert!(mark_admissible_batch(&active, &graph, &mut selected));
    assert_eq!(selected, vec![true; 4]);
}

#[test]
fn externally_owned_callback_capture_blocks_unowned_peer() {
    let active = identities(2);
    let graph = RegisteredRootReachability::from_rows(
        vec![false, true],
        vec![vec![false, false], vec![true, false]],
    )
    .unwrap();
    let mut selected = vec![false; 2];
    assert!(!mark_admissible_batch(&active, &graph, &mut selected));
    assert_eq!(selected, vec![false; 2]);
}

#[test]
fn externally_owned_cycle_blocks_every_member() {
    let active = identities(2);
    let graph = RegisteredRootReachability::from_rows(
        vec![false, true],
        vec![vec![true, true], vec![true, true]],
    )
    .unwrap();
    let mut selected = vec![false; 2];
    assert!(!mark_admissible_batch(&active, &graph, &mut selected));
    assert_eq!(selected, vec![false; 2]);
}
