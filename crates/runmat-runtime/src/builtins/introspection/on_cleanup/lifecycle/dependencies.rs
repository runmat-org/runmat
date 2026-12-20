//! Order cleanup admission by actual callback-to-cleanup-target reachability.

use runmat_gc::RegisteredRootReachability;

/// One Active registration in the same order as the GC graph source and target
/// vectors. The ordinal is issued by the owning session, not a handle address.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ActiveCleanupIdentity {
    pub(crate) ordinal: u64,
}

/// Mark independently admissible source components without allocation during
/// the GC root-publication guard. A callback's registered
/// root is artificial ownership of its own target but captures of *other*
/// cleanup targets impose an execution dependency. Queuing just one target
/// causes its root to become real pending work before the next audit.
///
/// Mutual capture cycles have no total peer-live order. Choose one member of
/// a source strongly connected component deterministically; its queued root
/// keeps the remaining members alive until it completes or is abandoned.
pub(crate) fn mark_admissible_batch(
    active: &[ActiveCleanupIdentity],
    graph: &RegisteredRootReachability,
    selected: &mut [bool],
) -> bool {
    if active.len() != graph.target_count()
        || active.len() != graph.source_count()
        || active.len() != selected.len()
    {
        return false;
    }
    // The graph is transitively closed. A predecessor SCC blocks admission;
    // one deterministic member of each source SCC is selected. Independent
    // singleton components all enter Queued in this one guarded snapshot.
    let mut any = false;
    for candidate in 0..active.len() {
        let externally_owned_component = (0..active.len()).any(|source| {
            graph.outside_reaches(source)
                && (source == candidate
                    || (graph.source_reaches(source, candidate)
                        && graph.source_reaches(candidate, source)))
        });
        if externally_owned_component {
            continue;
        }
        let has_predecessor = (0..active.len()).any(|source| {
            source != candidate
                && graph.source_reaches(source, candidate)
                && !graph.source_reaches(candidate, source)
        });
        let earlier_cycle_member = (0..active.len()).any(|source| {
            source != candidate
                && active[source].ordinal < active[candidate].ordinal
                && graph.source_reaches(source, candidate)
                && graph.source_reaches(candidate, source)
        });
        if !has_predecessor && !earlier_cycle_member {
            selected[candidate] = true;
            any = true;
        }
    }
    any
}

#[cfg(test)]
mod tests;
