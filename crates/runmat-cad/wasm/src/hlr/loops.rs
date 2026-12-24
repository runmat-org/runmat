//! A section's cut through one body, as closed loops to hatch.
//!
//! The cut comes as loose segments, one per triangle the plane crosses. Chained end to end they
//! close into the body's outline there. A body whose faces don't meet exactly (a component's
//! simplified model, two faces meshed apart along their shared edge) leaves chains with small
//! gaps, which are joined. A chain that still doesn't close bounds no material: hatched, its
//! lines would run on through the empty space beyond it to the next outline.

use super::{sub, P3};
use std::collections::BTreeMap;

/// How far apart (mm) two chains' ends may be and still be one outline.
const GAP: f64 = 0.05;

fn far(a: P3, b: P3) -> f64 {
    let d = sub(a, b);
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// The end of a chain, to 1 µm.
fn key(p: P3) -> [i64; 3] {
    p.map(|x| (x * 1.0e3).round() as i64)
}

/// Cut segments chained into closed loops, projected. Each loop ends on its first point.
pub(super) fn closed(cut: &[(P3, P3)], project: &dyn Fn(P3) -> [f64; 2]) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<P3>> = Vec::new();
    let mut open: Vec<Vec<P3>> = Vec::new();
    for chain in chains(cut) {
        let (first, last) = (chain[0], chain[chain.len() - 1]);
        if chain.len() > 2 && key(first) == key(last) {
            out.push(chain);
        } else {
            open.push(chain);
        }
    }
    out.extend(joined(open));
    out.into_iter()
        .filter(|ring| ring.len() >= 4)
        .map(|mut ring| {
            let end = ring.len() - 1;
            ring[end] = ring[0];
            ring.into_iter().flat_map(project).collect()
        })
        .collect()
}

/// The segments joined where their ends meet, each used once.
fn chains(cut: &[(P3, P3)]) -> Vec<Vec<P3>> {
    let mut at: BTreeMap<[i64; 3], Vec<usize>> = BTreeMap::new();
    // A segment shorter than the key joins nothing.
    let segments = || {
        cut.iter()
            .enumerate()
            .filter(|(_, (a, b))| key(*a) != key(*b))
    };
    for (i, (a, b)) in segments() {
        at.entry(key(*a)).or_default().push(i);
        at.entry(key(*b)).or_default().push(i);
    }
    let mut used = vec![false; cut.len()];
    let mut out = Vec::new();
    for (start, (a, b)) in segments() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut chain = vec![*a, *b];
        // Forward from its end, then, when that didn't close it, back from its start.
        for _ in 0..2 {
            while key(chain[0]) != key(chain[chain.len() - 1]) {
                let end = key(chain[chain.len() - 1]);
                let next = at
                    .get(&end)
                    .and_then(|v| v.iter().copied().find(|i| !used[*i]));
                let Some(next) = next else { break };
                used[next] = true;
                let (a, b) = cut[next];
                chain.push(if key(a) == end { b } else { a });
            }
            chain.reverse();
        }
        out.push(chain);
    }
    out
}

/// Open chains joined across gaps of at most [`GAP`], nearest ends first; those that close.
fn joined(mut open: Vec<Vec<P3>>) -> Vec<Vec<P3>> {
    let mut out = Vec::new();
    while let Some(mut chain) = open.pop() {
        loop {
            let end = chain[chain.len() - 1];
            let home = far(end, chain[0]);
            let nearest = open
                .iter()
                .enumerate()
                .flat_map(|(i, c)| {
                    [
                        (far(end, c[0]), i, false),
                        (far(end, c[c.len() - 1]), i, true),
                    ]
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            match nearest {
                Some((gap, i, backward)) if gap <= GAP && (gap < home || chain.len() < 3) => {
                    let mut next = open.swap_remove(i);
                    if backward {
                        next.reverse();
                    }
                    chain.extend(next);
                }
                _ => {
                    if home <= GAP {
                        chain.push(chain[0]);
                        out.push(chain);
                    }
                    break;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(p: P3) -> [f64; 2] {
        [p[0], p[1]]
    }

    /// The outline through `points` as segments, each drawn the other way round from the last.
    fn segments(points: &[[f64; 2]]) -> Vec<(P3, P3)> {
        points
            .windows(2)
            .enumerate()
            .map(|(i, w)| {
                let [a, b] = [w[0], w[1]].map(|p| [p[0], p[1], 0.0]);
                if i % 2 == 0 {
                    (a, b)
                } else {
                    (b, a)
                }
            })
            .collect()
    }

    #[test]
    fn segments_in_any_order_close_into_one_loop() {
        let mut cut = segments(&[[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0], [0.0, 0.0]]);
        cut.swap(0, 2);
        let rings = closed(&cut, &flat);
        assert_eq!(rings.len(), 1, "{rings:?}");
        assert_eq!(rings[0].len(), 10);
        assert_eq!(rings[0][..2], rings[0][8..]);
    }

    #[test]
    fn a_small_gap_between_faces_closes() {
        let mut cut = segments(&[[0.0, 0.0], [4.0, 0.0], [4.0, 3.0]]);
        cut.extend(segments(&[[4.02, 3.0], [0.0, 3.0], [0.0, 0.02]]));
        let rings = closed(&cut, &flat);
        assert_eq!(rings.len(), 1, "{rings:?}");
        assert_eq!(rings[0][..2], rings[0][rings[0].len() - 2..]);
    }

    #[test]
    fn a_chain_that_does_not_close_bounds_nothing() {
        // A box with one side missing, beside a whole one.
        let mut cut = segments(&[[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]]);
        cut.extend(segments(&[
            [9.0, 0.0],
            [12.0, 0.0],
            [12.0, 3.0],
            [9.0, 3.0],
            [9.0, 0.0],
        ]));
        let rings = closed(&cut, &flat);
        assert_eq!(rings.len(), 1, "{rings:?}");
        assert!(rings[0].chunks(2).all(|p| p[0] >= 9.0), "{rings:?}");
    }
}
