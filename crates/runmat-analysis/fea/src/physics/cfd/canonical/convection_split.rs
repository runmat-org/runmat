//! Implicit part of the linear-upwind convection correction for the segregated predictor.
//!
//! The linear-upwind face value of face f extrapolates the upwind cell U's limited gradient:
//! φ_f = φ_U + ψ_U ∇φ_U · d_Uf, with d_Uf from U's centroid to the face centroid. The face
//! carries the correction R_f = ṁ_f ψ_U ∇φ_U · d_Uf on top of the first-order upwind flux,
//! with + in U's equation and − in the other cell's. The least-squares gradient is linear in
//! the cell values (∇φ_U = Σ_m w_m φ_m), so with the limiter factors held at the current
//! iterate R is linear in φ and its Jacobian J has the entries ṁ_f ψ_U (w_m · d_Uf).
//!
//! The coefficients of J have either sign, and a downwind cell's column carries the wrong
//! one, so J itself does not belong in an M-matrix. Each row is split instead
//! (positive-coefficient splitting, as for higher-order schemes in deferred-correction form):
//! row r of R is written as Σ_{m≠r} J_rm (φ_m − φ_r) + s_r φ_r + c_r with the row sum s_r.
//! The implicit part keeps every negative off-diagonal J_rm whose column is a face neighbour
//! of r (the operator's pattern) together with its −J_rm on the diagonal, and the positive
//! part of s_r. It adds a non-positive off-diagonal and at least as much to the diagonal, so
//! the predictor operator stays a weakly diagonally dominant M-matrix. The rest, the wrong-sign
//! couplings and the cells outside the pattern, stays on the right-hand side.
//!
//! The predictor solves (A + J⁺) φ = b − R(φⁿ) + J⁺ φⁿ, so its fixed point satisfies
//! A φ = b − R(φ): the discrete equations, and the recovery residual that gates acceptance, are
//! those of the fully deferred form. Only the iteration's gain changes, from A⁻¹J to
//! (A + J⁺)⁻¹(J − J⁺).
use super::{boundary::FaceBoundary, geometry_ops::*, CanonicalFluidProblem};

/// One implicit entry `(row, column, value)`; the diagonal entries carry their row's
/// compensation, so the entries of a row sum to at least zero.
pub(super) type Entry = (usize, usize, f64);

/// Implicit entries of the limited linear-upwind correction at the transported face fluxes
/// `transported` (m³/s, convection's flux relative to a moving mesh) and the cell factors
/// `factors` (the blend γ included), in deterministic row-major order.
pub(super) fn implicit_entries(
    p: &CanonicalFluidProblem<'_>,
    transported: &[f64],
    factors: &[V],
) -> Vec<Entry> {
    #[cfg(test)]
    if DEFERRED_ONLY.get() {
        return Vec::new();
    }
    let t = p.topology;
    let gradient = p.momentum_jacobian.gradient_terms();
    let mut couplings: Vec<Entry> = Vec::with_capacity(12 * t.faces.len());
    for (i, f) in t.faces.iter().enumerate() {
        // Symmetry and velocity faces carry no reconstruction correction; an inflow through a
        // pressure outlet carries the outlet's inflow velocity.
        if matches!(
            p.boundaries[i],
            FaceBoundary::Symmetry { .. } | FaceBoundary::Velocity { .. }
        ) {
            continue;
        }
        let flux = transported[i];
        let (upwind, downwind) = if flux >= 0.0 {
            (f.owner, f.neighbor)
        } else {
            match f.neighbor {
                Some(n) => (n, Some(f.owner)),
                None => continue,
            }
        };
        let psi = factors[upwind].iter().sum::<f64>() / 3.0;
        if psi <= 0.0 {
            continue;
        }
        // R_f enters the owner's equation with + and the neighbour's with −; the face's
        // mass flux carries its orientation from the owner.
        let mass = p.density * flux;
        let d = sub(f.centroid_m, t.cells[upwind].centroid_m);
        let (upwind_sign, downwind_sign) = if upwind == f.owner {
            (1.0, -1.0)
        } else {
            (-1.0, 1.0)
        };
        for (m, term) in &gradient[upwind] {
            // ∂(∇φ_k · d)/∂φ_k(m), averaged over the components: only a symmetry plane's
            // mirror trace makes them differ, and the remainder stays deferred.
            let w = (0..3).map(|k| dot(term[k][k], d)).sum::<f64>() / 3.0;
            let g = mass * psi * w;
            if g == 0.0 || !g.is_finite() {
                continue;
            }
            couplings.push((upwind, *m, upwind_sign * g));
            if let Some(other) = downwind {
                couplings.push((other, *m, downwind_sign * g));
            }
        }
    }
    couplings.sort_by_key(|&(r, m, _)| (r, m));
    let mut entries = Vec::with_capacity(couplings.len());
    let mut at = 0;
    while at < couplings.len() {
        let r = couplings[at].0;
        let mut row_sum = 0.0;
        let mut diagonal = 0.0;
        let mut row = Vec::new();
        while at < couplings.len() && couplings[at].0 == r {
            let m = couplings[at].1;
            let mut value = 0.0;
            while at < couplings.len() && couplings[at].0 == r && couplings[at].1 == m {
                value += couplings[at].2;
                at += 1;
            }
            row_sum += value;
            if m != r && value < 0.0 && adjacent(p, r, m) {
                row.push((r, m, value));
                diagonal -= value;
            }
        }
        diagonal += row_sum.max(0.0);
        if diagonal > 0.0 {
            row.push((r, r, diagonal));
        }
        row.sort_by_key(|&(_, m, _)| m);
        entries.extend(row);
    }
    entries
}

/// Whether cells `r` and `m` share a face, so (r, m) is in the cell operator's pattern.
fn adjacent(p: &CanonicalFluidProblem<'_>, r: usize, m: usize) -> bool {
    p.topology.cells[r].faces.iter().any(|incidence| {
        let f = &p.topology.faces[incidence.face_index];
        f.owner == m || f.neighbor == Some(m)
    })
}

#[cfg(test)]
thread_local! {
    static DEFERRED_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test-only: while the guard lives, this thread's predictor leaves the whole correction on
/// the right-hand side, as the fully deferred form did.
#[cfg(test)]
pub(super) struct DeferredOnly;

#[cfg(test)]
impl DeferredOnly {
    pub(super) fn engage() -> Self {
        DEFERRED_ONLY.set(true);
        Self
    }
}

#[cfg(test)]
impl Drop for DeferredOnly {
    fn drop(&mut self) {
        DEFERRED_ONLY.set(false);
    }
}
