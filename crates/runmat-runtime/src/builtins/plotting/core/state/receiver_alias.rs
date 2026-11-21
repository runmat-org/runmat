//! Process-lifetime numeric aliases for the native graphics registry.
//!
//! The lower number space contains Figure numbers and old Axes coordinates.
//! Reserve disjoint exact-f64 ranges above it for the three live object kinds.
//! Once issued, an alias is never returned to the allocator, even on rollback.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

const DECORATIONS: Range<u64> = (1 << 52)..((1 << 52) + (1 << 51));
const AXES: Range<u64> = DECORATIONS.end..(DECORATIONS.end + (1 << 50));
const CHARTS: Range<u64> = AXES.end..(1 << 53);

static NEXT_DECORATION: AtomicU64 = AtomicU64::new(DECORATIONS.start);
static NEXT_AXES: AtomicU64 = AtomicU64::new(AXES.start);
static NEXT_CHART: AtomicU64 = AtomicU64::new(CHARTS.start);

fn reserve(next: &AtomicU64, end: u64, count: u64) -> Option<Range<u64>> {
    let first = next
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |id| {
            id.checked_add(count).filter(|last| *last <= end)
        })
        .ok()?;
    Some(first..first + count)
}

pub(super) fn is_decoration_alias(value: f64) -> bool {
    (DECORATIONS.start as f64..DECORATIONS.end as f64).contains(&value)
}

pub(super) fn next_decoration_alias() -> Option<u64> {
    reserve(&NEXT_DECORATION, DECORATIONS.end, 1).map(|ids| ids.start)
}

pub(super) fn is_chart_alias(id: u64) -> bool {
    CHARTS.contains(&id)
}

pub(super) fn is_axes_alias(id: u64) -> bool {
    AXES.contains(&id)
}

pub(super) fn next_axes_alias() -> Option<u64> {
    reserve(&NEXT_AXES, AXES.end, 1).map(|ids| ids.start)
}

pub(super) fn reserve_chart_aliases(count: u64) -> Option<Range<u64>> {
    reserve(&NEXT_CHART, CHARTS.end, count)
}

pub(super) fn next_chart_alias() -> u64 {
    reserve_chart_aliases(1)
        .expect("native chart identity space exhausted")
        .start
}

#[cfg(test)]
pub(super) fn next_chart_alias_for_test() -> u64 {
    NEXT_CHART.load(Ordering::Acquire)
}
