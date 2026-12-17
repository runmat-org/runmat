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
//! The scalar form [`factors`] serves any transported cell field; [`convection`] applies it
//! to each velocity component.
use super::{
    boundary::FaceBoundary, geometry_ops::*, CanonicalFluidError as Error, CanonicalFluidProblem,
};
use crate::topology::FiniteVolumeTopology;

/// Threshold constant K (Venkatakrishnan's): ε_c = K h_c Ḡ, with h_c the cube root of the cell
/// volume and Ḡ the mean gradient magnitude of the field. Changes around a cell below about
/// K typical cell-to-cell changes are left unlimited.
pub(super) const THRESHOLD: f64 = 1.0;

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

/// Defect, relative to the largest extrapolated change, at which the limiter acts at half
/// strength.
const CONSISTENCY_THRESHOLD: f64 = 0.1;

/// Weight of the range limiter in a cell: w = δ² / (δ² + (κ e)²) with δ the reconstruction
/// defect, e the largest extrapolated change and κ = [`CONSISTENCY_THRESHOLD`]. A field the
/// linear reconstruction reproduces exactly (an affine field) has δ = 0 and stays unlimited,
/// with a zero derivative of the factor; a smooth field has δ/e = O(h) and is left unlimited
/// as the mesh is refined; an oscillation (δ comparable to e) is limited at nearly full weight.
/// On skewed or graded cells the face extrapolation of even an affine field can leave the
/// neighbor range, so the range test alone would degrade the scheme's affine exactness.
pub(super) fn consistency_weight(defect: f64, extrapolated: f64) -> f64 {
    let d2 = defect * defect;
    let scale = CONSISTENCY_THRESHOLD * extrapolated;
    if d2 == 0.0 {
        0.0
    } else {
        d2 / (d2 + scale * scale)
    }
}

/// Per-cell limiter factors for a scalar cell field `values` with reconstructed gradients
/// `gradients`: the range factor of [`face_factor`] over the cell's faces, weighted by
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
) -> Result<Vec<f64>, Error> {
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
            phi = phi.min(face_factor(extrapolated, allowed, eps2));
            largest = largest.max(extrapolated.abs());
        }
        let phi = 1.0 - consistency_weight(defect, largest) * (1.0 - phi);
        if !phi.is_finite() {
            return Err(Error::Invalid("nonfinite limiter factor"));
        }
        Ok(phi)
    })
}

/// Limited velocity reconstruction for the deferred convection correction: per cell, the
/// gradient rows scaled by their component factors, and the factors themselves (the
/// coupled Jacobian holds them frozen).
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

/// Limits the velocity gradients `gu` of `u` for the convection trace, component by component.
pub(super) fn convection(
    p: &CanonicalFluidProblem<'_>,
    u: &[V],
    gu: &[[V; 3]],
) -> Result<ConvectionGradients, Error> {
    let t = p.topology;
    let n = t.cells.len();
    // Mean velocity-gradient magnitude over the cells, summed serially in cell order.
    let mean = gu
        .iter()
        .map(|g| g.iter().map(|row| dot(*row, *row)).sum::<f64>().sqrt())
        .sum::<f64>()
        / n.max(1) as f64;
    let threshold_sq = |c: usize| {
        let eps = THRESHOLD * t.cells[c].volume_m3.cbrt() * mean;
        eps * eps
    };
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
        )?;
        for (c, value) in phi.into_iter().enumerate() {
            factors[c][k] = value;
        }
    }
    Ok(ConvectionGradients {
        gradients: scaled(gu, &factors),
        factors,
    })
}

/// Gradient rows `gu` scaled by their component factors.
pub(super) fn scaled(gu: &[[V; 3]], factors: &[V]) -> Vec<[V; 3]> {
    gu.iter()
        .zip(factors)
        .map(|(g, phi)| std::array::from_fn(|k| scale(g[k], phi[k])))
        .collect()
}
