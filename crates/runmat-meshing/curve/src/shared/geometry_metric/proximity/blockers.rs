//! The empty-ball test that keeps edge gap pairs to the gaps the mesh must resolve.
//!
//! Every pair of nonincident edges within the search radius is a candidate gap. In a field of
//! repeated features (a pin array, a row of fins, a perforated plate) nearly every edge lies
//! within the radius of nearly every other, so the candidates grow with the square of the edge
//! count: a 40-pin field with 2,966 edges at a 12 mm target had about a million of them. Most
//! of those pairs look across other features. The gap from a pin to the pin behind its
//! neighbour passes through the neighbour, and the neighbour's own gaps to both are narrower.
//!
//! A pair's gap runs between its closest samples `p` and `q`. When a sample `s` of a third edge
//! lies strictly inside the ball with diameter `pq`, then `|ps| < |pq|` and `|sq| < |pq|`: the
//! third edge splits the gap into two narrower ones, and each of those pairs is sized from its
//! own, smaller separation. The pair `pq` then adds no sizing that those two pairs do not
//! already demand, and it is not emitted. A pair whose ball holds no other sample is a gap
//! between facing features, and it keeps its sizing. This is the Gabriel neighbour rule; on
//! arrays of features it leaves a number of pairs proportional to the edge count.
//!
//! The test counts a sample as a blocker only when its edge's two pairs are sized by the gap
//! law: it shares no vertex and no face with either edge of the pair (so neither pair is
//! skipped as incident or sized by the coarser narrow-face law), it bounds a solid that both
//! edges bound (so neither pair is skipped as a void between separate bodies), and the segments
//! from `p` to `s` and from `s` to `q` run through meshed material (see
//! `edge_gap_holds_material`), so neither pair is skipped as a void slot. Sheet geometry, which
//! bounds no solid, counts sheet edges. Each sample tested consumes one unit of search work.
use std::collections::HashMap;

use runmat_geometry_core::GeometryEvaluationControl;

use super::{edge_gap_holds_material, EdgeWitness};

/// Relative shrink of the diametral ball, far above coordinate roundoff: a sample on the
/// sphere through `p` and `q` (or at `p` or `q` themselves) does not block.
const BALL_SLACK: f64 = 1.0e-9;

/// Storage per bucketed sample, for the caller's allocation charge.
pub(super) const SAMPLE_BYTES: usize = std::mem::size_of::<BucketedSample>();

/// One bucketed sample: witness index, sample index within the witness, and the sample.
type BucketedSample = (usize, usize, [f64; 3]);

/// The witness samples of every edge, bucketed on a uniform grid of cubes.
pub(super) struct GapBlockers {
    cell_m: f64,
    cells: HashMap<[i64; 3], Vec<BucketedSample>>,
}

impl GapBlockers {
    /// Buckets the samples of `witnesses` (indexed as the pair sweep indexes them). A ball's
    /// radius is below half the search radius, so a cell of a quarter of the search radius
    /// keeps each query within five cells along each axis.
    pub(super) fn new(witnesses: &[EdgeWitness], search_radius_m: f64) -> Self {
        let cell_m = search_radius_m / 4.0;
        let mut cells = HashMap::<[i64; 3], Vec<BucketedSample>>::new();
        for (index, witness) in witnesses.iter().enumerate() {
            for (sample, point) in witness.points_m.iter().enumerate() {
                cells
                    .entry(cell_of(*point, cell_m))
                    .or_default()
                    .push((index, sample, *point));
            }
        }
        Self { cell_m, cells }
    }

    /// Whether a sample of a third edge lies strictly inside the ball with diameter `p`-`q`
    /// and splits the gap between `witnesses[left]` and `witnesses[right]` (see the module
    /// notes).
    pub(super) fn blocks(
        &self,
        witnesses: &[EdgeWitness],
        (left, right): (usize, usize),
        closest: (usize, usize),
        control: &dyn GeometryEvaluationControl,
    ) -> Result<bool, runmat_geometry_core::GeometryEvaluationError> {
        let (left_witness, right_witness) = (&witnesses[left], &witnesses[right]);
        let (p, q) = (
            left_witness.points_m[closest.0],
            right_witness.points_m[closest.1],
        );
        let center: [f64; 3] = std::array::from_fn(|axis| 0.5 * (p[axis] + q[axis]));
        let radius_squared = 0.25 * distance_squared(p, q) * (1.0 - BALL_SLACK);
        if !(radius_squared > 0.0 && radius_squared.is_finite()) {
            return Ok(false);
        }
        let radius = radius_squared.sqrt();
        let low = cell_of(center.map(|value| value - radius), self.cell_m);
        let high = cell_of(center.map(|value| value + radius), self.cell_m);
        control.checkpoint()?;
        for x in low[0]..=high[0] {
            for y in low[1]..=high[1] {
                for z in low[2]..=high[2] {
                    let Some(samples) = self.cells.get(&[x, y, z]) else {
                        continue;
                    };
                    for &(index, sample, point) in samples {
                        if index == left || index == right {
                            continue;
                        }
                        control.consume_search_work(1)?;
                        let third = &witnesses[index];
                        if distance_squared(point, center) < radius_squared
                            && splits_gap(third, left_witness, right_witness)
                            && edge_gap_holds_material(
                                left_witness,
                                third,
                                (closest.0, sample),
                                difference(point, p),
                            )
                            && edge_gap_holds_material(
                                third,
                                right_witness,
                                (sample, closest.1),
                                difference(q, point),
                            )
                        {
                            return Ok(true);
                        }
                    }
                }
            }
        }
        Ok(false)
    }
}

/// Whether `third` sizes both of its pairs with `left` and `right` by the gap law.
fn splits_gap(third: &EdgeWitness, left: &EdgeWitness, right: &EdgeWitness) -> bool {
    let apart = |witness: &EdgeWitness| {
        third.endpoint_ids.is_disjoint(&witness.endpoint_ids)
            && third.face_ids.is_disjoint(&witness.face_ids)
    };
    if !apart(left) || !apart(right) {
        return false;
    }
    if third.solid_ids.is_empty() && left.solid_ids.is_empty() && right.solid_ids.is_empty() {
        return true;
    }
    third
        .solid_ids
        .iter()
        .any(|solid| left.solid_ids.contains(solid) && right.solid_ids.contains(solid))
}

fn cell_of(point: [f64; 3], cell_m: f64) -> [i64; 3] {
    // `as` saturates, so a point far outside the model still maps to a (shared) cell.
    point.map(|value| (value / cell_m).floor() as i64)
}

fn difference(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| left[axis] - right[axis])
}

fn distance_squared(left: [f64; 3], right: [f64; 3]) -> f64 {
    (0..3).map(|axis| (left[axis] - right[axis]).powi(2)).sum()
}
