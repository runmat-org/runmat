//! Smooth slope limiter for the deferred linear-upwind convection reconstruction.
//!
//! The linear-upwind face value extrapolates a cell's least-squares gradient from the cell
//! centroid to the face centroid. On a skewed tetrahedral mesh that extrapolation can leave
//! the range of the values around the cell, and the deferred convection correction then
//! feeds the overshoot back into the next outer iteration. The limiter scales each cell's
//! gradient by a factor φ ∈ [0, 1] so that every face extrapolation of the cell stays within
//! the minimum and maximum of the cell and its face neighbors (boundary faces contribute
//! their prescribed values). The limiter acts only where the linear reconstruction misses the
//! neighbor values ([`consistency_weight`]): an oscillation, not an affine or smooth field.
//!
//! φ is a smooth (C¹) function of the ratio between the allowed change and the extrapolated
//! change ([`face_factor`]), so a steady outer iteration does not cycle on limiter switches.
//! It is exactly 1 when the extrapolation stays well inside the range. The threshold ε²
//! leaves φ ≈ 1 where the extrapolated change is small next to the typical cell-to-cell
//! change, so smooth extrema keep the second-order trace.
//!
//! Two face functions are available ([`ConvectionLimiter`]): the Michalak–Ollivier-Gooch
//! cubic ([`face_factor`]) and Venkatakrishnan's ([`venkatakrishnan_face_factor`]).
//!
//! The scalar form [`factors`] serves any transported cell field; [`convection`] applies it
//! to each velocity component and scales the result by the linear-upwind blend γ.
use super::{
    boundary::FaceBoundary, geometry_ops::*, CanonicalFluidError as Error, CanonicalFluidProblem,
    ConvectionLimiter,
};
use crate::topology::FiniteVolumeTopology;

/// Venkatakrishnan's threshold constant K in ε_c² = (K h_c / L)³ R² ([`Threshold`]).
pub(super) const THRESHOLD: f64 = 1.0;

/// Venkatakrishnan's threshold ε² of one field (J. Comput. Phys. 118, 1995), in the form
/// ε_c² = (K h_c / L)³ R². Here h_c = V_c^(1/3) is the cell's length, L = V_Ω^(1/3) the
/// domain's, R the field's range over the cells and K = [`THRESHOLD`]. With h_c³ = V_c and
/// L³ = V_Ω this is ε_c² = K³ R² V_c / V_Ω. It is the published (K Δx)³ in variables made
/// dimensionless by L and R, so the limiter does not depend on the units, the size of the
/// part or the scale of the field.
///
/// ε shrinks like h^(3/2) under refinement, faster than a cell's change at a discontinuity
/// (O(1)) and slower than a cell's change at a smooth extremum (O(h²)). Smooth extrema are
/// therefore left unlimited as the mesh is refined and the scheme keeps its second order,
/// while a jump stays limited. ε depends only on the cell's own volume and the field's range,
/// so adding low-gradient cells elsewhere (a longer outlet run) does not tighten the
/// limiter, as a threshold scaled by the mean gradient did.
#[derive(Clone, Copy, Debug)]
pub(super) struct Threshold {
    /// K³ R² / V_Ω.
    per_volume: f64,
}

impl Threshold {
    /// The threshold of a field with range `range` on the mesh `t`.
    pub(super) fn new(t: &FiniteVolumeTopology, range: f64) -> Self {
        // Domain volume, summed serially in cell order.
        let domain = t.cells.iter().map(|c| c.volume_m3).sum::<f64>();
        let per_volume = if domain > 0.0 {
            THRESHOLD.powi(3) * range * range / domain
        } else {
            0.0
        };
        Self { per_volume }
    }

    /// ε² of cell `c`.
    pub(super) fn squared(&self, t: &FiniteVolumeTopology, c: usize) -> f64 {
        self.per_volume * t.cells[c].volume_m3
    }
}

/// Ratio y_t of allowed to extrapolated change from which a face is left unlimited.
const UNLIMITED_RATIO: f64 = 1.5;

/// Limiter value for one face: the extrapolated change `extrapolated`, the allowed change
/// `allowed` on the same side of the cell value (≥ 0 for an increase, ≤ 0 for a decrease) and
/// the threshold `threshold_sq` = ε².
///
/// With y = allowed / extrapolated, the cubic of Michalak and Ollivier-Gooch (AIAA 2008-776)
/// φ(y) = y + (3 − 2y_t)/y_t² y² + (y_t − 2)/y_t³ y³ for y < y_t, and 1 above, is C¹,
/// increasing, and keeps φ ≤ y, so the limited extrapolation stays within the allowed change.
/// It is exactly 1 wherever the allowed change is at least y_t times the extrapolated one, so
/// the factor and its derivative vanish from well-resolved faces. The threshold blends towards 1 where the extrapolated change is small next to ε, as in
/// Venkatakrishnan's limiter (J. Comput. Phys. 118, 1995): σ = ε² / (ε² + e²), φ = σ + (1 − σ) φ(y).
pub(super) fn face_factor(extrapolated: f64, allowed: f64, threshold_sq: f64) -> f64 {
    if extrapolated == 0.0 {
        return 1.0;
    }
    let y = allowed / extrapolated;
    let t = UNLIMITED_RATIO;
    let cubic = if y >= t {
        1.0
    } else {
        let y = y.max(0.0);
        y + (3.0 - 2.0 * t) / (t * t) * y * y + (t - 2.0) / (t * t * t) * y * y * y
    };
    let e2 = extrapolated * extrapolated;
    let blend = threshold_sq / (threshold_sq + e2);
    (blend + (1.0 - blend) * cubic).clamp(0.0, 1.0)
}

/// Venkatakrishnan's face function (J. Comput. Phys. 118, 1995) of the extrapolated change
/// Δ₋ = `extrapolated` and the allowed change Δ₊ = `allowed`:
/// φ = (Δ₊² + ε² + 2Δ₋Δ₊) / (Δ₊² + 2Δ₋² + Δ₋Δ₊ + ε²). It is smooth, approaches 1 only as the
/// allowed change grows without bound, and so limits even well-resolved faces somewhat.
pub(super) fn venkatakrishnan_face_factor(
    extrapolated: f64,
    allowed: f64,
    threshold_sq: f64,
) -> f64 {
    if extrapolated == 0.0 {
        return 1.0;
    }
    let a2 = allowed * allowed;
    let numerator = a2 + threshold_sq + 2.0 * extrapolated * allowed;
    let denominator =
        a2 + 2.0 * extrapolated * extrapolated + allowed * extrapolated + threshold_sq;
    (numerator / denominator).clamp(0.0, 1.0)
}

/// Defect, relative to the largest extrapolated change, at which the smooth-range limiter
/// acts at half strength.
const CONSISTENCY_THRESHOLD: f64 = 0.1;

/// Defect, relative to the largest extrapolated change, below which the Venkatakrishnan
/// limiter treats the reconstruction as affine (rounding of an exactly affine field). Any
/// defect of a discretization-error size limits at full weight.
const AFFINE_THRESHOLD: f64 = 1e-8;

/// Face function and consistency threshold κ of a limiter.
fn law(limiter: ConvectionLimiter) -> (fn(f64, f64, f64) -> f64, f64) {
    match limiter {
        ConvectionLimiter::SmoothRange => (face_factor, CONSISTENCY_THRESHOLD),
        ConvectionLimiter::Venkatakrishnan => (venkatakrishnan_face_factor, AFFINE_THRESHOLD),
    }
}

/// Weight of the range limiter in a cell: w = δ² / (δ² + (κ e)²) with δ the reconstruction
/// defect, e the largest extrapolated change and κ the limiter's consistency threshold
/// ([`CONSISTENCY_THRESHOLD`] or [`AFFINE_THRESHOLD`]). A field the
/// linear reconstruction reproduces exactly (an affine field) has δ = 0 and stays unlimited,
/// with a zero derivative of the factor; a smooth field has δ/e = O(h) and is left unlimited
/// as the mesh is refined; an oscillation (δ comparable to e) is limited at nearly full weight.
/// On skewed or graded cells the face extrapolation of even an affine field can leave the
/// neighbor range, so the range test alone would degrade the scheme's affine exactness.
fn consistency_weight(defect: f64, extrapolated: f64, threshold: f64) -> f64 {
    let d2 = defect * defect;
    let scale = threshold * extrapolated;
    if d2 == 0.0 {
        0.0
    } else {
        d2 / (d2 + scale * scale)
    }
}

/// Per-cell limiter factors for a scalar cell field `values` with reconstructed gradients
/// `gradients`: the range factor of the `limiter`'s face function over the cell's faces, weighted by
/// [`consistency_weight`]. `bound(face, cell)` gives the value a boundary face of `cell` contributes to
/// the cell's range, or `None` when the face prescribes no value; such a face neither widens
/// the range nor limits the extrapolation. `threshold_sq(cell)` is ε².
/// Deterministic: each cell reads only its own faces, in incidence order.
pub(super) fn factors(
    t: &FiniteVolumeTopology,
    values: &[f64],
    gradients: &[V],
    bound: impl Fn(usize, usize) -> Option<f64> + Sync + Send,
    threshold_sq: impl Fn(usize) -> f64 + Sync + Send,
    limiter: ConvectionLimiter,
) -> Result<Vec<f64>, Error> {
    let (face_function, threshold) = law(limiter);
    if values.len() != t.cells.len() || gradients.len() != t.cells.len() {
        return Err(Error::Invalid("limiter field length"));
    }
    indexed(t.cells.len(), |c| {
        let cell = &t.cells[c];
        let value = values[c];
        let (mut lo, mut hi) = (value, value);
        // Largest miss of the linear reconstruction at the neighbor values: zero for an affine
        // field, O(h²) for a smooth one, O(amplitude) for an oscillation.
        let mut defect = 0.0f64;
        for incidence in &cell.faces {
            let f = &t.faces[incidence.face_index];
            let other = match (f.neighbor, c == f.owner) {
                (Some(n), true) => Some((values[n], t.cells[n].centroid_m)),
                (Some(_), false) => Some((values[f.owner], t.cells[f.owner].centroid_m)),
                (None, _) => bound(incidence.face_index, c).map(|v| (v, f.centroid_m)),
            };
            if let Some((v, x)) = other {
                lo = lo.min(v);
                hi = hi.max(v);
                let reconstructed = value + dot(gradients[c], sub(x, cell.centroid_m));
                defect = defect.max((v - reconstructed).abs());
            }
        }
        let eps2 = threshold_sq(c);
        let mut phi = 1.0f64;
        let mut largest = 0.0f64;
        for incidence in &cell.faces {
            let f = &t.faces[incidence.face_index];
            // A boundary face without a prescribed value (an outlet) carries the cell's own
            // extrapolation out of the domain: nothing downstream bounds it.
            if f.neighbor.is_none() && bound(incidence.face_index, c).is_none() {
                continue;
            }
            let extrapolated = dot(gradients[c], sub(f.centroid_m, cell.centroid_m));
            let allowed = if extrapolated > 0.0 {
                hi - value
            } else {
                lo - value
            };
            phi = phi.min(face_function(extrapolated, allowed, eps2));
            largest = largest.max(extrapolated.abs());
        }
        let phi = 1.0 - consistency_weight(defect, largest, threshold) * (1.0 - phi);
        if !phi.is_finite() {
            return Err(Error::Invalid("nonfinite limiter factor"));
        }
        Ok(phi)
    })
}

/// Limited velocity reconstruction for the deferred convection correction: per cell, the
/// gradient rows scaled by their component factors, and the factors themselves (the
/// coupled Jacobian holds them frozen). Each factor is γ φ: the linear-upwind blend
/// times the limiter value, so the trace u_c + γ φ ∇u·d is the one face law of every path.
pub(super) struct ConvectionGradients {
    pub gradients: Vec<[V; 3]>,
    pub factors: Vec<V>,
}

/// Value a boundary face contributes to component `k`'s range in cell `c`: the prescribed
/// velocity, or the mirror trace u − (u·n̂)n̂ on a symmetry plane. An outlet prescribes none
/// and does not limit the trace it carries out.
fn velocity_bound(
    p: &CanonicalFluidProblem<'_>,
    u: &[V],
    face: usize,
    c: usize,
    k: usize,
) -> Option<f64> {
    match p.boundaries[face] {
        FaceBoundary::Velocity { value, .. } => Some(value[k]),
        FaceBoundary::Symmetry { .. } => {
            let f = &p.topology.faces[face];
            let n = scale(f.owner_area_vector_m2, 1.0 / f.area_m2.canonical_value());
            Some(u[c][k] - dot(u[c], n) * n[k])
        }
        FaceBoundary::PressureOutlet { .. } | FaceBoundary::Interior => None,
    }
}

/// Limits the velocity gradients `gu` of `u` for the convection trace, component by component,
/// and scales them by the problem's linear-upwind blend γ (1 outside a [`BlendContinuation`]
/// stage).
///
/// [`BlendContinuation`]: super::BlendContinuation
pub(super) fn convection(
    p: &CanonicalFluidProblem<'_>,
    u: &[V],
    gu: &[[V; 3]],
) -> Result<ConvectionGradients, Error> {
    let t = p.topology;
    let n = t.cells.len();
    if let Some(frozen) = p.convection_blend.frozen() {
        return Ok(ConvectionGradients {
            gradients: scaled(gu, &frozen),
            factors: frozen.to_vec(),
        });
    }
    let limiter = p.policy.convection.limiter;
    let blend = p.convection_blend.get();
    // One threshold for the three components: R is the largest cell speed, so ε does not
    // change with the orientation of the axes.
    let speed = u.iter().map(|v| dot(*v, *v).sqrt()).fold(0.0f64, f64::max);
    let threshold = Threshold::new(t, speed);
    let threshold_sq = |c: usize| threshold.squared(t, c);
    let mut factors = vec![[1.0; 3]; n];
    for k in 0..3 {
        let values = u.iter().map(|v| v[k]).collect::<Vec<_>>();
        let rows = gu.iter().map(|g| g[k]).collect::<Vec<_>>();
        let phi = self::factors(
            t,
            &values,
            &rows,
            |face, c| velocity_bound(p, u, face, c, k),
            threshold_sq,
            limiter,
        )?;
        for (c, value) in phi.into_iter().enumerate() {
            factors[c][k] = blend * value;
        }
    }
    Ok(ConvectionGradients {
        gradients: scaled(gu, &factors),
        factors,
    })
}

/// Weight β with which the segregated outer iteration moves its convection factors towards
/// the limiter's value at the current velocity ([`relaxed_factors`]).
///
/// A cell whose value is the extreme of its range limits its own extrapolation, so its factor
/// responds to its own velocity. On the 52 281-cell tetrahedral manifold at γ = 1 that
/// response changed the cell's deferred convection by −1.58 of its relaxed momentum diagonal
/// per unit velocity (−0.15 with the factors held). With momentum relaxation 0.8 the outer
/// iteration's self-gain was 0.2 − 1.58 < −1: the iteration flipped between two states every
/// step, bounded only by the limiter's saturation, and stalled at a cell residual of 3e-2.
/// Moving the factors by β = 0.5 per step turns that flip into a damped mode (spectral radius
/// about 0.16 for the same gains). The converged factors are the limiter's own, so the
/// equations the iteration accepts are unchanged.
pub(super) const FACTOR_RELAXATION: f64 = 0.5;

/// Convection factors for the next segregated outer step: the limiter's factors at `u`
/// ([`convection`]), or, when the previous step's factors `previous` are given, those moved
/// by [`FACTOR_RELAXATION`] towards them. A fixed point of the iteration has
/// `previous == convection(u).factors`, so the factors it assembles are the ones recovery
/// evaluates.
pub(super) fn relaxed_factors(
    p: &CanonicalFluidProblem<'_>,
    u: &[V],
    previous: Option<&[V]>,
) -> Result<Vec<V>, Error> {
    let target = convection(p, u, &velocity_gradients(p, u)?)?.factors;
    if p.convection_blend.frozen().is_some() {
        return Ok(target);
    }
    Ok(match previous {
        Some(previous) if previous.len() == target.len() => relax(previous, &target),
        _ => target,
    })
}

/// `previous` moved by [`FACTOR_RELAXATION`] towards `target`, component by component.
pub(super) fn relax(previous: &[V], target: &[V]) -> Vec<V> {
    previous
        .iter()
        .zip(target)
        .map(|(a, b)| std::array::from_fn(|k| a[k] + FACTOR_RELAXATION * (b[k] - a[k])))
        .collect()
}

/// Largest difference, in any cell and component, that recovery admits between retained
/// frozen factors ([`super::ConvectionScheme::limiter_freeze_orders`]) and the limiter's own factors at the accepted velocity. The frozen trace
/// therefore differs from the live limited trace by at most this fraction of a cell's
/// linear-upwind correction.
pub(super) const FROZEN_DEVIATION: f64 = 0.05;

/// Gradient rows `gu` scaled by their component factors.
pub(super) fn scaled(gu: &[[V; 3]], factors: &[V]) -> Vec<[V; 3]> {
    gu.iter()
        .zip(factors)
        .map(|(g, phi)| std::array::from_fn(|k| scale(g[k], phi[k])))
        .collect()
}
