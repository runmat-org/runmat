//! Shared boundary rules for ordinal bins over validated ordered edges.

use std::cmp::Ordering;

/// Return a one-based bin index. Edges must be in nondecreasing order under
/// `compare` and must not contain missing values. Both outer edges are included.
pub(crate) fn assign<T: Copy>(
    value: T,
    edges: &[T],
    included_right: bool,
    compare: impl Fn(T, T) -> Option<Ordering>,
) -> Option<usize> {
    if edges.len() < 2 {
        return None;
    }
    match compare(value, edges[0])? {
        Ordering::Less => return None,
        Ordering::Equal if included_right => return Some(1),
        _ => {}
    }
    match compare(value, edges[edges.len() - 1])? {
        Ordering::Greater => return None,
        Ordering::Equal if !included_right => return Some(edges.len() - 1),
        _ => {}
    }
    Some(edges.partition_point(|&edge| match compare(edge, value) {
        Some(Ordering::Less) => true,
        Some(Ordering::Equal) => !included_right,
        _ => false,
    }))
}

pub(crate) fn label(
    lower: &str,
    upper: &str,
    index: usize,
    count: usize,
    included_right: bool,
) -> String {
    let open = if !included_right || index == 0 {
        '['
    } else {
        '('
    };
    let close = if included_right || index + 1 == count {
        ']'
    } else {
        ')'
    };
    format!("{open}{lower}, {upper}{close}")
}
