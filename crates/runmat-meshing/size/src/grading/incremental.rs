//! Exact cap updates after a graph edit. Invalidate the old shortest-path
//! dependency closure before propagating current raw caps over current edges.
//! The graph remains borrowed and unchanged; callers apply the plan atomically.
use super::invalid;
use crate::metric::MetricContractError;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

/// Before/after views of an already admitted symmetric graph. `changed` must
/// include every inserted/deleted vertex and every endpoint of a changed edge
/// or raw length. Stable handles must retain their identity across this edit.
/// A missing raw length denotes a vertex absent from the current graph.
pub trait MetricCapGraph<Key: Copy + Ord> {
    fn previous_cap(&self, key: Key) -> Option<f64>;
    fn raw_length(&self, key: Key) -> Result<Option<f64>, MetricContractError>;
    fn neighbors(&self, key: Key, previous: bool) -> Vec<Key>;
    /// `true` when a changed `key` names the same vertex before and after the edit with the same
    /// raw length, so only its edges changed. Such a vertex keeps its previous cap while a
    /// remaining support realizes it. The default treats every changed key as replaced.
    fn retained(&self, _key: Key) -> bool {
        false
    }
}

#[derive(Debug, PartialEq)]
pub enum MetricCapUpdateError {
    InvalidMetric(MetricContractError),
    Cancelled,
}
impl From<MetricContractError> for MetricCapUpdateError {
    fn from(value: MetricContractError) -> Self {
        Self::InvalidMetric(value)
    }
}

/// A complete update relative to the admitted previous caps. Entries can include
/// unchanged caps in the invalidated closure. Unlisted current vertices retain
/// their previous cap. Storage follows the affected closure, not total inventory.
#[derive(Debug)]
pub struct MetricCapUpdate<Key> {
    pub caps: BTreeMap<Key, f64>,
    pub invalidated_vertices: usize,
    pub neighbor_reads: usize,
}

pub fn plan_metric_cap_update<Key: Copy + Ord>(
    ratio: f64,
    graph: &impl MetricCapGraph<Key>,
    changed: impl IntoIterator<Item = Key>,
    mut is_cancelled: impl FnMut() -> bool,
) -> Result<MetricCapUpdate<Key>, MetricCapUpdateError> {
    if !ratio.is_finite() || ratio < 1.0 {
        return Err(invalid(
            "maximum metric grading ratio",
            "must be finite and at least one",
        )
        .into());
    }
    let mut neighbor_reads = 0;
    let (invalidated, kept) = if ratio > 1.0 {
        invalidate_unsupported(
            ratio,
            graph,
            changed,
            &mut is_cancelled,
            &mut neighbor_reads,
        )?
    } else {
        let invalidated = invalidate_descendants(
            ratio,
            graph,
            changed,
            &mut is_cancelled,
            &mut neighbor_reads,
        )?;
        (invalidated, Vec::new())
    };
    let mut caps = BTreeMap::new();
    let mut frontier = BinaryHeap::new();
    // A retained changed vertex keeps its cap, but a new edge can carry it lower to a neighbour:
    // it relaxes its current edges like a recomputed vertex.
    for (key, cap) in kept {
        caps.insert(key, cap);
        frontier.push(Frontier { key, cap });
    }
    for &key in &invalidated {
        if is_cancelled() {
            return Err(MetricCapUpdateError::Cancelled);
        }
        let Some(raw) = graph.raw_length(key)? else {
            continue;
        };
        valid(raw)?;
        let mut cap = raw;
        for neighbor in graph.neighbors(key, false) {
            neighbor_reads += 1;
            if !invalidated.contains(&neighbor) {
                let previous = graph.previous_cap(neighbor).ok_or_else(|| {
                    invalid(
                        "metric grading edit",
                        "new vertices and changed edges must be included in the edit",
                    )
                })?;
                valid(previous)?;
                cap = cap.min(previous * ratio);
            }
        }
        caps.insert(key, cap);
        frontier.push(Frontier { key, cap });
    }
    while let Some(current) = frontier.pop() {
        if is_cancelled() {
            return Err(MetricCapUpdateError::Cancelled);
        }
        if caps[&current.key] != current.cap {
            continue;
        }
        let candidate = current.cap * ratio;
        for neighbor in graph.neighbors(current.key, false) {
            neighbor_reads += 1;
            let previous = caps
                .get(&neighbor)
                .copied()
                .or_else(|| graph.previous_cap(neighbor))
                .ok_or_else(|| invalid("metric grading edit", "current neighbor has no cap"))?;
            valid(previous)?;
            if candidate < previous {
                caps.insert(neighbor, candidate);
                frontier.push(Frontier {
                    key: neighbor,
                    cap: candidate,
                });
            }
        }
    }
    Ok(MetricCapUpdate {
        caps,
        invalidated_vertices: invalidated.len(),
        neighbor_reads,
    })
}

/// Every changed vertex, and every previous descendant that shares a cap support with one.
/// Conservative for any ratio, including ratio-one cycles where equal caps support each other.
fn invalidate_descendants<Key: Copy + Ord>(
    ratio: f64,
    graph: &impl MetricCapGraph<Key>,
    changed: impl IntoIterator<Item = Key>,
    is_cancelled: &mut impl FnMut() -> bool,
    neighbor_reads: &mut usize,
) -> Result<BTreeSet<Key>, MetricCapUpdateError> {
    let mut invalidated = BTreeSet::new();
    let mut pending = Vec::new();
    for key in changed {
        if is_cancelled() {
            return Err(MetricCapUpdateError::Cancelled);
        }
        if invalidated.insert(key) {
            pending.push(key);
        }
    }
    // A cap may have multiple equally short supports. Invalidating all matching
    // descendants is conservative, including ratio-one cycles. Independent raw
    // sources are restored below; no stale support survives a deletion/increase.
    while let Some(key) = pending.pop() {
        if is_cancelled() {
            return Err(MetricCapUpdateError::Cancelled);
        }
        let Some(cap) = graph.previous_cap(key) else {
            continue;
        };
        valid(cap)?;
        for neighbor in graph.neighbors(key, true) {
            *neighbor_reads += 1;
            if graph
                .previous_cap(neighbor)
                .is_some_and(|next| next == cap * ratio)
                && invalidated.insert(neighbor)
            {
                pending.push(neighbor);
            }
        }
    }
    Ok(invalidated)
}

/// Every replaced changed vertex, and every other vertex whose previous cap lost all of its
/// supports.
///
/// With a ratio above one a support's cap is strictly below the cap it supports, so deciding
/// vertices in increasing previous cap decides every support first. An unchanged vertex keeps
/// its unchanged raw length and its edges (an edge change names both endpoints as changed), so
/// it keeps its previous cap whenever its raw length or one undecided-or-retained neighbor still
/// realizes it. Such a cap stays achievable and the propagation below can only lower it, so the
/// plan equals [`invalidate_descendants`]'s while reading far fewer vertices: an insertion near
/// a fine source no longer recomputes its whole graded shadow when other supports remain. A
/// product that does not exceed its operand (ratio barely above one) falls back to the
/// conservative closure.
fn invalidate_unsupported<Key: Copy + Ord>(
    ratio: f64,
    graph: &impl MetricCapGraph<Key>,
    changed: impl IntoIterator<Item = Key>,
    is_cancelled: &mut impl FnMut() -> bool,
    neighbor_reads: &mut usize,
) -> Result<Invalidation<Key>, MetricCapUpdateError> {
    let changed = changed.into_iter().collect::<Vec<_>>();
    let mut invalidated = BTreeSet::new();
    let mut pending = BinaryHeap::new();
    for &key in &changed {
        if is_cancelled() {
            return Err(MetricCapUpdateError::Cancelled);
        }
        match graph.previous_cap(key) {
            // A retained vertex is decided like any other: by its remaining supports.
            Some(cap) if graph.retained(key) => {
                valid(cap)?;
                pending.push(Frontier { key, cap });
            }
            _ => {
                invalidated.insert(key);
            }
        }
    }
    let mut decided = BTreeSet::new();
    let mut strictly_increasing = true;
    for &key in &invalidated {
        if is_cancelled() {
            return Err(MetricCapUpdateError::Cancelled);
        }
        strictly_increasing &= queue_dependents(
            ratio,
            graph,
            key,
            &invalidated,
            &mut pending,
            neighbor_reads,
        )?;
    }
    while let Some(current) = pending.pop() {
        if is_cancelled() {
            return Err(MetricCapUpdateError::Cancelled);
        }
        if !strictly_increasing {
            break;
        }
        if invalidated.contains(&current.key) || !decided.insert(current.key) {
            continue;
        }
        let raw = graph.raw_length(current.key)?;
        let mut supported = raw.is_some_and(|raw| raw == current.cap);
        if !supported {
            for neighbor in graph.neighbors(current.key, false) {
                *neighbor_reads += 1;
                if invalidated.contains(&neighbor) {
                    continue;
                }
                if graph
                    .previous_cap(neighbor)
                    .is_some_and(|cap| cap * ratio == current.cap)
                {
                    supported = true;
                    break;
                }
            }
        }
        if !supported {
            invalidated.insert(current.key);
            strictly_increasing &= queue_dependents(
                ratio,
                graph,
                current.key,
                &invalidated,
                &mut pending,
                neighbor_reads,
            )?;
        }
    }
    if !strictly_increasing {
        let invalidated =
            invalidate_descendants(ratio, graph, changed, is_cancelled, neighbor_reads)?;
        return Ok((invalidated, Vec::new()));
    }
    let kept = changed
        .iter()
        .filter(|key| !invalidated.contains(*key) && graph.retained(**key))
        .filter_map(|key| graph.previous_cap(*key).map(|cap| (*key, cap)))
        .collect();
    Ok((invalidated, kept))
}

/// Queue the previous dependents of one invalidated vertex. `false` when its cap times the
/// ratio does not exceed the cap, so increasing cap order would not decide supports first.
fn queue_dependents<Key: Copy + Ord>(
    ratio: f64,
    graph: &impl MetricCapGraph<Key>,
    key: Key,
    invalidated: &BTreeSet<Key>,
    pending: &mut BinaryHeap<Frontier<Key>>,
    neighbor_reads: &mut usize,
) -> Result<bool, MetricCapUpdateError> {
    let Some(cap) = graph.previous_cap(key) else {
        return Ok(true);
    };
    valid(cap)?;
    let supported = cap * ratio;
    if supported <= cap {
        return Ok(false);
    }
    for neighbor in graph.neighbors(key, true) {
        *neighbor_reads += 1;
        if invalidated.contains(&neighbor) {
            continue;
        }
        if let Some(next) = graph.previous_cap(neighbor) {
            if next == supported {
                pending.push(Frontier {
                    key: neighbor,
                    cap: next,
                });
            }
        }
    }
    Ok(true)
}

/// The invalidated vertices, and the retained changed vertices that kept their caps.
type Invalidation<Key> = (BTreeSet<Key>, Vec<(Key, f64)>);

fn valid(cap: f64) -> Result<(), MetricContractError> {
    if cap.is_finite() && cap > 0.0 {
        Ok(())
    } else {
        Err(invalid("metric grading cap", "must be finite and positive"))
    }
}
struct Frontier<Key> {
    key: Key,
    cap: f64,
}
impl<Key: Ord> PartialEq for Frontier<Key> {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key && self.cap == other.cap
    }
}
impl<Key: Ord> Eq for Frontier<Key> {}
impl<Key: Ord> PartialOrd for Frontier<Key> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl<Key: Ord> Ord for Frontier<Key> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .cap
            .total_cmp(&self.cap)
            .then_with(|| other.key.cmp(&self.key))
    }
}
#[cfg(test)]
mod tests;
