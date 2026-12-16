//! Interior 7/15 Gauss–Kronrod evaluation for open endpoints.
//!
//! Abscissae and weights are the published QUADPACK QK15I rule. Mapping and
//! adaptive acceptance belong to the same quadrature service, not a builtin.

use super::adaptive::QuadratureEvaluator;
use super::algebra::AdaptiveEstimate;
use super::geometry::{midpoint, ScaledEstimate};
use super::mesh::{integrate_partition, MeshRule};
use super::open_algebra::{OpenRuleInputs, OpenSample};
use crate::BuiltinResult;
use num_complex::Complex;

// Positive half of the Kronrod abscissae on [-1, 1]. Even positions are the
// embedded seven-point Gauss rule; zero is evaluated once.
const NODES: [f64; 7] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_4,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_5,
];
const KRONROD: [f64; 8] = [
    0.022_935_322_010_529_22,
    0.063_092_092_629_978_55,
    0.104_790_010_322_250_2,
    0.140_653_259_715_525_9,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_4,
    0.204_432_940_075_298_9,
    0.209_482_141_084_727_8,
];
const GAUSS: [f64; 8] = [
    0.0,
    0.129_484_966_168_869_7,
    0.0,
    0.279_705_391_489_276_7,
    0.0,
    0.381_830_050_505_118_9,
    0.0,
    0.417_959_183_673_469_4,
];

/// Transforms an interior coordinate in (0,1) into the callback domain.
#[derive(Clone, Copy, Debug)]
pub(crate) enum OpenDomain {
    Finite,
    RightInfinite {
        bound: f64,
    },
    LeftInfinite {
        bound: f64,
    },
    Contour {
        start: Complex<f64>,
        end: Complex<f64>,
    },
}

impl OpenDomain {
    fn map<E: QuadratureEvaluator>(
        self,
        coordinate: f64,
        evaluator: &E,
    ) -> BuiltinResult<(f64, ScaledEstimate)> {
        match self {
            Self::Finite | Self::Contour { .. } => Ok((coordinate, ScaledEstimate::from_f64(1.0))),
            Self::RightInfinite { bound } | Self::LeftInfinite { bound } => {
                if !(0.0 < coordinate && coordinate < 1.0) {
                    return Err(evaluator.convergence_error());
                }
                let inverse = 1.0 / coordinate;
                let distance = (1.0 - coordinate) / coordinate;
                let argument = match self {
                    Self::RightInfinite { .. } => bound + distance,
                    Self::LeftInfinite { .. } => bound - distance,
                    Self::Finite | Self::Contour { .. } => unreachable!("handled above"),
                };
                if !argument.is_finite() || !inverse.is_finite() {
                    return Err(evaluator.nonrepresentable_error());
                }
                Ok((
                    argument,
                    ScaledEstimate::from_f64(inverse).multiply_f64(inverse),
                ))
            }
        }
    }
}

pub(crate) struct OpenIntervalEstimate<R, E> {
    pub(crate) result: R,
    pub(crate) error: E,
    pub(crate) magnitude: ScaledEstimate,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct OpenSegment {
    pub(crate) a: f64,
    pub(crate) b: f64,
    pub(crate) domain: OpenDomain,
}

struct OpenInterval<S: OpenSample> {
    segment: OpenSegment,
    result: S::Result,
    error: S::Error,
    magnitude: ScaledEstimate,
    depth: usize,
}

struct KronrodRule;

impl<E: QuadratureEvaluator> MeshRule<E> for KronrodRule {
    type Segment = OpenSegment;
    type Interval = OpenInterval<E::Sample>;

    const INITIAL_EVALUATIONS: usize = 15;
    const REFINEMENT_EVALUATIONS: usize = 30;

    async fn initial(
        evaluator: &mut E,
        segment: Self::Segment,
        depth: usize,
    ) -> BuiltinResult<Self::Interval> {
        let estimate = evaluate_interval(evaluator, segment.domain, segment.a, segment.b).await?;
        Ok(OpenInterval {
            segment,
            result: estimate.result,
            error: estimate.error,
            magnitude: estimate.magnitude,
            depth,
        })
    }

    fn result(interval: &Self::Interval) -> &<E::Sample as OpenSample>::Result {
        &interval.result
    }

    fn error(interval: &Self::Interval) -> &<E::Sample as OpenSample>::Error {
        &interval.error
    }

    fn magnitude(interval: &Self::Interval) -> ScaledEstimate {
        interval.magnitude
    }

    fn can_refine(_evaluator: &E, interval: &Self::Interval) -> bool {
        let middle = midpoint(interval.segment.a, interval.segment.b);
        interval.depth > 0
            && interval.segment.a < middle
            && middle < interval.segment.b
            && interior_nodes(interval.segment.a, middle).is_some()
            && interior_nodes(middle, interval.segment.b).is_some()
    }

    async fn refine(
        evaluator: &mut E,
        interval: Self::Interval,
    ) -> BuiltinResult<[Self::Interval; 2]> {
        let middle = midpoint(interval.segment.a, interval.segment.b);
        let left = <Self as MeshRule<E>>::initial(
            evaluator,
            OpenSegment {
                b: middle,
                ..interval.segment
            },
            interval.depth - 1,
        )
        .await?;
        let right = <Self as MeshRule<E>>::initial(
            evaluator,
            OpenSegment {
                a: middle,
                ..interval.segment
            },
            interval.depth - 1,
        )
        .await?;
        Ok([left, right])
    }
}

pub(crate) async fn integrate_open<E: QuadratureEvaluator>(
    evaluator: &mut E,
    segments: &[OpenSegment],
) -> BuiltinResult<<E::Sample as OpenSample>::Result> {
    integrate_partition::<E, KronrodRule>(evaluator, segments).await
}

/// Evaluates one interval without sampling its endpoints. All callback
/// evaluations, including transformation and its Jacobian, use the owning
/// evaluator and therefore its original cancellation/effect boundary.
pub(crate) async fn evaluate_interval<E: QuadratureEvaluator>(
    evaluator: &mut E,
    domain: OpenDomain,
    a: f64,
    b: f64,
) -> BuiltinResult<
    OpenIntervalEstimate<<E::Sample as OpenSample>::Result, <E::Sample as OpenSample>::Error>,
> {
    evaluator.checkpoint().await?;
    let (coordinates, half) = interior_nodes(a, b).ok_or_else(|| evaluator.convergence_error())?;
    let mut points = coordinates;
    let mut jacobians = [ScaledEstimate::from_f64(1.0); 15];
    for index in 0..15 {
        let (point, jacobian) = domain.map(coordinates[index], evaluator)?;
        points[index] = point;
        jacobians[index] = jacobian;
    }
    let samples = evaluator.evaluate_open_many(domain, points).await?;
    let half_width = ScaledEstimate::from_f64(half);
    let width = half_width.multiply_f64(2.0);
    let mut base_weights = [ScaledEstimate::from_f64(0.0); 15];
    let mut kronrod_weights = [ScaledEstimate::from_f64(0.0); 15];
    let mut gauss_weights = [ScaledEstimate::from_f64(0.0); 15];
    base_weights[0] = half_width.multiply_f64(KRONROD[7]);
    kronrod_weights[0] = base_weights[0].multiply(jacobians[0]);
    gauss_weights[0] = half_width.multiply_f64(GAUSS[7]).multiply(jacobians[0]);
    for index in 0..7 {
        for side in 0..2 {
            let slot = 1 + index * 2 + side;
            base_weights[slot] = half_width.multiply_f64(KRONROD[index]);
            kronrod_weights[slot] = base_weights[slot].multiply(jacobians[slot]);
            gauss_weights[slot] = half_width
                .multiply_f64(GAUSS[index])
                .multiply(jacobians[slot]);
        }
    }
    let result = <E::Sample as OpenSample>::weighted_sum(&samples, &kronrod_weights, evaluator)
        .await
        .map_err(|cause| evaluator.arithmetic_error(cause))?;
    let gauss = <E::Sample as OpenSample>::weighted_sum(&samples, &gauss_weights, evaluator)
        .await
        .map_err(|cause| evaluator.arithmetic_error(cause))?;
    let error = <E::Sample as OpenSample>::embedded_error(
        OpenRuleInputs {
            samples: &samples,
            base_weights: &base_weights,
            jacobians: &jacobians,
            width,
            kronrod: &result,
            gauss: &gauss,
        },
        evaluator,
    )
    .await
    .map_err(|cause| evaluator.arithmetic_error(cause))?;
    let magnitude = error
        .magnitude(evaluator)
        .await
        .map_err(|cause| evaluator.arithmetic_error(cause))?;
    Ok(OpenIntervalEstimate {
        result,
        error,
        magnitude,
    })
}

fn interior_nodes(a: f64, b: f64) -> Option<([f64; 15], f64)> {
    let center = midpoint(a, b);
    let half = if (b - a).is_finite() {
        (b - a) * 0.5
    } else {
        b * 0.5 - a * 0.5
    };
    if !(a < center && center < b && half.is_finite() && half > 0.0) {
        return None;
    }
    let mut coordinates = [center; 15];
    for (index, &node) in NODES.iter().enumerate() {
        let offset = half * node;
        let left = center - offset;
        let right = center + offset;
        if !(a < left && left < right && right < b) {
            return None;
        }
        coordinates[1 + index * 2] = left;
        coordinates[2 + index * 2] = right;
    }
    Some((coordinates, half))
}

#[cfg(test)]
mod tests;
