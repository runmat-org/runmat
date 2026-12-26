//! Reynolds-averaged turbulence of the steady flow solve: Menter's k–ω SST model (2003 form),
//! solved segregated once per outer flow step, with an automatic wall treatment.
//!
//! The flow equations see the closure only through the face viscosity μ + μ_t
//! ([`CanonicalFluidProblem::eddy_viscosity`]): interior and open faces carry the interpolated
//! cell eddy viscosity, wall faces the viscosity that makes the face's viscous traction equal to
//! the wall law's shear stress. Momentum assembly, the Newton Jacobian and the acceptance
//! residual all read the same face value, so the accepted state satisfies the
//! Reynolds-averaged equations with the eddy viscosity of the accepted k and ω.
mod sst;
#[cfg(test)]
mod step_tests;
#[cfg(test)]
mod tests;
mod wall;

use super::{boundary::FaceBoundary, CanonicalFluidError as Error, CanonicalFluidProblem};
use crate::topology::WallDistanceField;
use runmat_analysis_core::FluidTurbulence;
use std::sync::atomic::{AtomicU64, Ordering};

/// One wall face: the face, its owner cell and the owner centroid's normal distance to it.
#[derive(Clone, Copy, Debug)]
struct WallFace {
    face: usize,
    cell: usize,
    distance: f64,
    /// Wall velocity (zero on a stationary wall).
    velocity: [f64; 3],
}

/// Per face: the inlet (k, ω) entering through it, or `None` for a non-inlet face.
type FaceInletValues = Vec<Option<(f64, f64)>>;

/// Turbulence state of a problem: fixed geometry (wall distance, wall faces, inlet values) and
/// the iterate (k, ω, the face eddy viscosity the flow reads).
pub(super) struct Closure {
    wall_distance: Vec<f64>,
    walls: Vec<WallFace>,
    /// Per face: (k, ω) entering through it, for inlets; `None` elsewhere.
    inlet: FaceInletValues,
    /// (k, ω) carried in by outlet backflow: the area-weighted inlet values.
    backflow: (f64, f64),
    /// Lower bounds of k and ω: a fixed fraction of the inlet values.
    floor: (f64, f64),
    /// μ_t of every face, f64 bits. Written only between flow steps; read by every assembly.
    face_eddy_viscosity: Vec<AtomicU64>,
    state: std::sync::Mutex<State>,
    /// [`Closure::resident_bytes_for`] of the topology it was prepared on.
    resident_bytes: u64,
}

#[derive(Clone, Debug)]
struct State {
    k: Vec<f64>,
    omega: Vec<f64>,
    /// μ_t per cell at the current k, ω.
    eddy_viscosity: Vec<f64>,
    /// First-cell y⁺ of every wall face at the current velocity.
    y_plus: Vec<f64>,
    /// The flow's worst relative residual just after the last turbulence update; `None`
    /// until the first flow step after it reports one.
    flow_reference: Option<f64>,
}

/// Turbulence fields of a converged steady solve, in canonical cell order.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanonicalTurbulenceFields {
    /// Turbulent kinetic energy, m²/s².
    pub kinetic_energy_m2_per_s2: Vec<f64>,
    /// Specific dissipation rate, 1/s.
    pub specific_dissipation_per_s: Vec<f64>,
    /// Eddy viscosity, Pa·s.
    pub eddy_viscosity_pa_s: Vec<f64>,
    /// Wall distance of every cell, m.
    pub wall_distance_m: Vec<f64>,
    /// Smallest and largest first-cell y⁺ over the wall faces.
    pub wall_y_plus_range: [f64; 2],
    /// Relative residuals of the k and ω equations at the accepted state.
    pub residual_relative: [f64; 2],
}

/// What one turbulence update found and did.
#[derive(Clone, Copy, Debug)]
pub(super) struct TurbulenceStep {
    /// Relative residuals of the k and ω equations at the incoming state.
    pub residual_relative: [f64; 2],
    /// Largest relative difference between the eddy viscosity the flow used and the one the
    /// incoming k and ω imply.
    pub eddy_lag_relative: f64,
    /// The incoming state meets the tolerance and was kept unchanged.
    pub converged: bool,
    pub linear_iterations: usize,
    pub y_plus_range: [f64; 2],
    /// Largest cell eddy-to-molecular viscosity ratio.
    pub maximum_viscosity_ratio: f64,
}

impl TurbulenceStep {
    /// The largest of the errors that decide whether the incoming state is converged.
    pub(super) fn largest_relative(&self) -> f64 {
        let [k, omega] = self.residual_relative;
        super::recovery::largest([k, omega, self.eddy_lag_relative])
    }
}

/// Is a velocity face a wall (no flow through it)?
fn is_wall(boundary: &FaceBoundary<'_>, normal: [f64; 3]) -> bool {
    match boundary {
        FaceBoundary::Velocity {
            value, moving_wall, ..
        } => {
            let speed = value.iter().map(|v| v * v).sum::<f64>().sqrt();
            *moving_wall || dot(*value, normal).abs() <= 1e-12 * speed.max(f64::MIN_POSITIVE)
        }
        _ => false,
    }
}

impl Closure {
    pub(super) fn prepare(
        p: &CanonicalFluidProblem<'_>,
        settings: FluidTurbulence,
    ) -> Result<Self, Error> {
        if !settings.is_valid() {
            return Err(Error::Invalid("turbulence settings"));
        }
        let t = p.topology;
        let mut walls = Vec::new();
        for (i, f) in t.faces.iter().enumerate() {
            if f.neighbor.is_some() {
                continue;
            }
            let area = f.area_m2.canonical_value();
            let normal = scale(f.owner_area_vector_m2, 1.0 / area);
            if is_wall(&p.boundaries[i], normal) {
                let velocity = match p.boundaries[i] {
                    FaceBoundary::Velocity { value, .. } => value,
                    _ => [0.0; 3],
                };
                let distance = dot(sub(t.cells[f.owner].centroid_m, f.centroid_m), normal).abs();
                if distance <= 0.0 || distance.is_nan() {
                    return Err(Error::Invalid("wall cell at zero distance from its wall"));
                }
                walls.push(WallFace {
                    face: i,
                    cell: f.owner,
                    distance,
                    velocity,
                });
            }
        }
        if walls.is_empty() {
            return Err(Error::Unsupported(
                "turbulent flow requires a no-slip or moving wall",
            ));
        }
        let wall_faces = walls.iter().map(|w| w.face).collect::<Vec<_>>();
        let wall_distance = WallDistanceField::derive(p.source, t, &wall_faces)
            .map_err(|e| Error::InputRealization(e.to_string()))?
            .cell_m;
        let (inlet, backflow) = inlet_values(p, &settings)?;
        let floor = (backflow.0 * 1e-10, backflow.1 * 1e-10);
        let n = t.cells.len();
        let eddy = p.density * backflow.0 / backflow.1;
        let resident_bytes =
            Self::resident_bytes_for(t).ok_or(Error::Resource("turbulence closure byte count"))?;
        let closure = Self {
            resident_bytes,
            wall_distance,
            walls,
            inlet,
            backflow,
            floor,
            face_eddy_viscosity: (0..t.faces.len())
                .map(|_| AtomicU64::new(eddy.to_bits()))
                .collect(),
            state: std::sync::Mutex::new(State {
                k: vec![backflow.0; n],
                omega: vec![backflow.1; n],
                eddy_viscosity: vec![eddy; n],
                y_plus: Vec::new(),
                flow_reference: None,
            }),
        };
        Ok(closure)
    }

    /// Resident bytes of a closure and of one turbulence update on `topology`: the retained
    /// fields (wall distance, k, ω, μ_t per cell; μ_t and inlet values per face; the wall
    /// hierarchy), the update's coefficients and gradients, two assembled one-ring systems with
    /// an ILU(0) factor, and a GMRES(64) basis.
    pub(super) fn resident_bytes_for(
        topology: &crate::topology::FiniteVolumeTopology,
    ) -> Option<u64> {
        let cells = topology.cells.len() as u64;
        let faces = topology.faces.len() as u64;
        let entries = cells.checked_mul(5)?;
        let wall =
            WallDistanceField::resident_bytes(topology.cells.len(), topology.faces.len()).ok()?;
        let retained = cells
            .checked_mul(4 * 8)?
            .checked_add(faces.checked_mul(8 + 24)?)?;
        let update = cells
            .checked_mul(8 * 16 + 2 * 24)?
            .checked_add(faces.checked_mul(8 * 6)?)?
            .checked_add(entries.checked_mul(3 * 16)?)?
            .checked_add(cells.checked_mul(65 * 8)?)?;
        wall.checked_add(retained)?.checked_add(update)
    }

    pub(super) fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    pub(super) fn face_eddy_viscosity(&self, face: usize) -> f64 {
        f64::from_bits(self.face_eddy_viscosity[face].load(Ordering::Relaxed))
    }

    fn publish(&self, face_values: &[f64]) {
        for (slot, value) in self.face_eddy_viscosity.iter().zip(face_values) {
            slot.store(value.to_bits(), Ordering::Relaxed);
        }
    }

    pub(super) fn fields(&self, residual_relative: [f64; 2]) -> CanonicalTurbulenceFields {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        CanonicalTurbulenceFields {
            kinetic_energy_m2_per_s2: state.k.clone(),
            specific_dissipation_per_s: state.omega.clone(),
            eddy_viscosity_pa_s: state.eddy_viscosity.clone(),
            wall_distance_m: self.wall_distance.clone(),
            wall_y_plus_range: range(&state.y_plus),
            residual_relative,
        }
    }
}

/// Inlet (k, ω) per face from each inlet authority's area and mean normal speed, and their
/// area-weighted mean for outlet backflow.
fn inlet_values(
    p: &CanonicalFluidProblem<'_>,
    settings: &FluidTurbulence,
) -> Result<(FaceInletValues, (f64, f64)), Error> {
    let t = p.topology;
    // Authority id -> (area, volume flux in), in first-appearance order.
    let mut inlets: Vec<(&str, f64, f64)> = Vec::new();
    let mut face_inlet = vec![None; t.faces.len()];
    for (i, f) in t.faces.iter().enumerate() {
        let FaceBoundary::Velocity {
            authority_id,
            value,
            moving_wall: false,
        } = p.boundaries[i]
        else {
            continue;
        };
        let inflow = -dot(value, f.owner_area_vector_m2);
        if f.neighbor.is_some() || inflow <= 0.0 {
            continue;
        }
        let slot = match inlets.iter().position(|(id, _, _)| *id == authority_id) {
            Some(slot) => slot,
            None => {
                inlets.push((authority_id, 0.0, 0.0));
                inlets.len() - 1
            }
        };
        inlets[slot].1 += f.area_m2.canonical_value();
        inlets[slot].2 += inflow;
        face_inlet[i] = Some(slot);
    }
    if inlets.is_empty() {
        return Err(Error::Unsupported(
            "turbulent flow requires a velocity or mass-flow inlet",
        ));
    }
    const C_MU: f64 = 0.09;
    let values = inlets
        .iter()
        .map(|&(_, area, flux)| {
            let speed = flux / area;
            let k = 1.5 * (speed * settings.inlet_intensity).powi(2);
            let length = settings.length_scale_m(area);
            (k, k.sqrt() / (C_MU.powf(0.25) * length))
        })
        .collect::<Vec<_>>();
    let total = inlets.iter().map(|i| i.1).sum::<f64>();
    let backflow = inlets.iter().zip(&values).fold((0.0, 0.0), |sum, (i, v)| {
        (sum.0 + v.0 * i.1 / total, sum.1 + v.1 * i.1 / total)
    });
    if !(backflow.0 > 0.0 && backflow.1 > 0.0 && backflow.0.is_finite() && backflow.1.is_finite()) {
        return Err(Error::Invalid("inlet turbulence values"));
    }
    Ok((
        face_inlet
            .into_iter()
            .map(|s| s.map(|s| values[s]))
            .collect(),
        backflow,
    ))
}

impl CanonicalFluidProblem<'_> {
    /// Eddy viscosity of face `face`: zero for laminar flow.
    pub(super) fn eddy_viscosity(&self, face: usize) -> f64 {
        self.turbulence
            .as_ref()
            .map_or(0.0, |closure| closure.face_eddy_viscosity(face))
    }

    /// The turbulence coupling point after each flow step ([`sst::advance`]): `flow_worst` is
    /// the largest of the flow's relative acceptance residuals. `None` for laminar flow.
    pub(super) fn advance_turbulence(
        &self,
        u: &[[f64; 3]],
        q: &[f64],
        flow_accepted: bool,
        flow_worst: f64,
    ) -> Result<Option<TurbulenceStep>, Error> {
        let Some(closure) = self.turbulence.as_ref() else {
            return Ok(None);
        };
        sst::advance(self, closure, u, q, flow_accepted, flow_worst).map(Some)
    }

    /// Turbulence fields of the current state, for a converged result.
    pub(super) fn turbulence_fields(
        &self,
        step: Option<TurbulenceStep>,
    ) -> Option<CanonicalTurbulenceFields> {
        let closure = self.turbulence.as_ref()?;
        Some(closure.fields(step.map_or([0.0; 2], |s| s.residual_relative)))
    }
}

fn range(values: &[f64]) -> [f64; 2] {
    values
        .iter()
        .fold([f64::INFINITY, 0.0], |[lo, hi], v| [lo.min(*v), hi.max(*v)])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

impl CanonicalFluidProblem<'_> {
    /// Prepares the turbulence closure: the wall distance, wall faces and inlet values. The
    /// closure is solved inside the steady iteration, so a timed problem refuses it.
    pub(super) fn with_turbulence(
        mut self,
        settings: Option<runmat_analysis_core::FluidTurbulence>,
    ) -> Result<Self, Error> {
        let Some(settings) = settings else {
            return Ok(self);
        };
        if self.sample != crate::excitation::ProjectionSample::Static {
            return Err(Error::Unsupported(
                "turbulent flow is solved by the steady solve",
            ));
        }
        if self.rheology.is_some() || self.porous.iter().any(Option::is_some) {
            return Err(Error::Unsupported(
                "turbulent flow with a generalized-Newtonian or porous fluid",
            ));
        }
        self.numerical_input_identity = super::identity(
            "fea-fluid-turbulent-input/v1",
            &(self.numerical_input_identity, settings),
        )?;
        let bytes = Closure::resident_bytes_for(self.topology)
            .ok_or(Error::Resource("turbulence closure byte count"))?;
        if self
            .plan
            .reservation
            .resident_bytes_upper_bound
            .saturating_add(bytes)
            > self.policy.resident_byte_budget()
        {
            return Err(Error::Resource(
                "turbulence closure exceeds the resident budget",
            ));
        }
        self.turbulence = Some(Closure::prepare(&self, settings)?);
        Ok(self)
    }
}
