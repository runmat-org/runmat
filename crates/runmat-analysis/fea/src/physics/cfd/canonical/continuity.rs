//! Original oriented incidence and physical boundary flux, shared by initial
//! state admission and solve/recovery. No divergence repair or projection.
use super::{
    boundary::FaceBoundary, geometry_ops::dot, CanonicalFluidError as Error, CanonicalFluidProblem,
};

pub(super) struct Continuity {
    /// Net outward volume flux of each cell, m³/s.
    pub cell: Vec<f64>,
    /// Relative imbalance of each cell: `|Σ_f q_f| / max(Σ_f |q_f|, ε_c)`. The floor
    /// `ε_c = Q_in · V_c / V` is the cell's volume share of the domain's boundary inflow `Q_in`
    /// (`Σ max(0, −q_f)` over boundary faces). A cell that carries flux keeps its own flux as
    /// the scale, exactly as strict as `|net| / Σ|q|`. In a near-stagnant cell, such as one in
    /// a closed manifold end, `Σ|q|` falls toward round-off of the domain's flux and no
    /// iterate can meet a relative tolerance against it; the floor measures that cell's
    /// imbalance against the flux the cell would carry if the inflow were spread over the
    /// domain by volume. A domain without boundary inflow (closed, or driven only by moving
    /// walls or body forces) has `ε_c = 0` and keeps the plain ratio.
    pub relative: Vec<f64>,
    /// Net outward boundary volume flux of the domain, m³/s.
    pub global: f64,
}

pub(super) fn evaluate(p: &CanonicalFluidProblem<'_>, q: &[f64]) -> Result<Continuity, Error> {
    for (i, face) in p.topology.faces.iter().enumerate() {
        let Some(value) = q.get(i) else {
            return Err(Error::Invalid("original face flux shape/value"));
        };
        if face.neighbor.is_none() {
            match p.boundaries[i] {
                FaceBoundary::Velocity {
                    value: velocity, ..
                } if *value != dot(velocity, face.owner_area_vector_m2) => {
                    return Err(Error::Invalid("retained prescribed boundary flux"))
                }
                FaceBoundary::Symmetry { .. } if *value != 0.0 => {
                    return Err(Error::Invalid("retained symmetry-plane flux"))
                }
                _ => {}
            }
        }
    }
    incidence(p, q)
}

/// Previous boundary laws belong to the predecessor, not the receiving step.
pub(super) fn incidence(p: &CanonicalFluidProblem<'_>, q: &[f64]) -> Result<Continuity, Error> {
    if q.len() != p.topology.faces.len() || q.iter().any(|v| !v.is_finite()) {
        return Err(Error::Invalid("original face flux shape/value"));
    }
    let mut cell = vec![0.0; p.topology.cells.len()];
    let mut scale = vec![0.0; cell.len()];
    let mut global = 0.0;
    let mut inflow = 0.0;
    for (i, face) in p.topology.faces.iter().enumerate() {
        cell[face.owner] += q[i];
        scale[face.owner] += q[i].abs();
        if let Some(neighbor) = face.neighbor {
            cell[neighbor] -= q[i];
            scale[neighbor] += q[i].abs();
        } else {
            global += q[i];
            inflow += (-q[i]).max(0.0);
        }
    }
    let volume: f64 = p.topology.cells.iter().map(|c| c.volume_m3).sum();
    let floor_per_volume = if volume > 0.0 { inflow / volume } else { 0.0 };
    let relative = cell
        .iter()
        .zip(&scale)
        .zip(&p.topology.cells)
        .map(|((r, s), c)| {
            super::recovery::relative(r.abs(), s.max(floor_per_volume * c.volume_m3))
        })
        .collect();
    Ok(Continuity {
        cell,
        relative,
        global,
    })
}
