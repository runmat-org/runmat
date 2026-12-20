//! Pressure outlet law for re-entering flow.
//!
//! An outlet face carrying outflow (q ≥ 0) holds the authored static pressure p_b and a zero
//! normal velocity gradient. A face carrying inflow (q < 0) holds the authored value as a
//! total pressure: the face static pressure is p_b − ½ρ u_n², with u_n = q / A, and the
//! entering fluid moves along the face normal at u_n, so it brings no tangential momentum.
//! Both inflow terms are ½ρ min(u_n, 0)² and ρ min(q, 0)² / A, which vanish with zero slope at
//! q = 0: the law is continuously differentiable in the face flux, with no in/out switch in
//! its values, and a face without inflow sees exactly the static law.
//!
//! The kinetic energy that inflow brings in, ½ρ u_n² |q|, is balanced by the pressure work of
//! the ½ρ u_n² reduction, so the boundary adds energy only through p_b q, which is linear in
//! the flux. That bound is what keeps a growing recirculation at the outlet from feeding
//! itself (the total-pressure form of the energy-stable open boundary in Dong, Karniadakis
//! and Chryssostomidis, J. Comput. Phys. 261 (2014), here without the smoothing width).
//!
//! The face static pressure depends on the flux. The iteration binds it to its current flux
//! before each step and the physical recovery binds it to the retained flux, so solver and
//! acceptance residual evaluate one law.
use super::FaceBoundary;
use crate::physics::cfd::canonical::geometry_ops::{scale, V};
use crate::physics::cfd::canonical::CanonicalFluidProblem;
use std::sync::atomic::{AtomicU64, Ordering};

/// Inflow dynamic pressure ½ρ min(q/A, 0)² of each pressure-outlet face, bound to a flux.
pub(in crate::physics::cfd::canonical) struct OutletInflowPressure {
    /// Pressure-outlet faces in ascending face order.
    faces: Vec<usize>,
    /// ½ρ min(u_n, 0)² of each face in `faces`, as f64 bits.
    dynamic_pa: Vec<AtomicU64>,
}

impl OutletInflowPressure {
    pub(in crate::physics::cfd::canonical) fn derive(boundaries: &[FaceBoundary]) -> Self {
        let faces = boundaries
            .iter()
            .enumerate()
            .filter(|(_, b)| matches!(b, FaceBoundary::PressureOutlet { .. }))
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        let dynamic_pa = faces.iter().map(|_| AtomicU64::new(0)).collect();
        Self { faces, dynamic_pa }
    }

    /// Binds every outlet face to the inflow of the face flux `q`.
    pub(in crate::physics::cfd::canonical) fn bind(
        &self,
        p: &CanonicalFluidProblem<'_>,
        q: &[f64],
    ) {
        for (slot, &i) in self.dynamic_pa.iter().zip(&self.faces) {
            let value = inflow_dynamic_pressure(p, i, q[i]);
            slot.store(value.to_bits(), Ordering::Release);
        }
    }

    fn dynamic(&self, face: usize) -> f64 {
        self.faces.binary_search(&face).map_or(0.0, |k| {
            f64::from_bits(self.dynamic_pa[k].load(Ordering::Acquire))
        })
    }
}

/// ½ρ min(q/A, 0)² of an outlet face: zero for outflow.
pub(in crate::physics::cfd::canonical) fn inflow_dynamic_pressure(
    p: &CanonicalFluidProblem<'_>,
    face: usize,
    q: f64,
) -> f64 {
    let inflow = q.min(0.0) / p.topology.faces[face].area_m2.canonical_value();
    0.5 * p.density * inflow * inflow
}

/// Static pressure on a pressure-outlet face at the bound flux, relative to `reference_pa`
/// (the component pressure reference the caller solves against), or `None` for any other
/// face. The authored value is taken relative to the reference before the inflow dynamic
/// pressure is removed. Where the authored pressure is near the reference, a dynamic pressure
/// below the resolution of the absolute pressure is therefore kept. Where the two are far
/// apart, as with outlets held at very different pressures, the difference is itself a large
/// number and a dynamic pressure below its resolution still rounds away.
pub(in crate::physics::cfd::canonical) fn face_static_gauge_pressure(
    p: &CanonicalFluidProblem<'_>,
    face: usize,
    reference_pa: f64,
) -> Option<f64> {
    match p.boundaries[face] {
        FaceBoundary::PressureOutlet { pressure, .. } => {
            Some((pressure - reference_pa) - p.outlet_inflow_pressure.dynamic(face))
        }
        _ => None,
    }
}

/// Velocity that fluid entering through outlet face `face` with flux `q` < 0 carries in:
/// u_n n̂ = q a / A², along the face normal.
pub(in crate::physics::cfd::canonical) fn inflow_velocity(
    p: &CanonicalFluidProblem<'_>,
    face: usize,
    q: f64,
) -> V {
    let f = &p.topology.faces[face];
    let area = f.area_m2.canonical_value();
    scale(f.owner_area_vector_m2, q.min(0.0) / (area * area))
}

/// Flow entering the domain through one boundary authority, from the retained face flux. On
/// a pressure outlet this is backflow; [`CanonicalFluidBoundaryInflow::repair`] turns it into
/// a suggested model edit.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanonicalFluidBoundaryInflow {
    /// The authority is a pressure outlet.
    pub pressure_outlet: bool,
    /// Faces whose flux enters the domain.
    pub face_count: u64,
    /// Volume flow entering through those faces (nonnegative), m³/s.
    pub volume_flow_rate_m3_per_s: f64,
    /// Entering flow as a fraction of all flow through the authority, entering plus leaving
    /// (zero without flow).
    pub inflow_fraction: f64,
    /// Diameter of the circle with the authority's area, m.
    pub equivalent_diameter_m: f64,
    /// Reynolds number ρ |U| D / μ of the mean net flow U through the authority on that
    /// diameter.
    pub reynolds_number: f64,
}

/// A typed model edit that removes the cause of a finding.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", tag = "repair", deny_unknown_fields)]
pub enum FluidOutletRepair {
    /// Extend the passage of outlet `boundary_id` straight along its normal by `diameters`
    /// equivalent diameters (`length_m`), so the outlet sits where flow leaves across its whole
    /// area.
    ExtendOutlet {
        boundary_id: String,
        diameters: u32,
        length_m: f64,
    },
}

/// The fewest equivalent diameters suggested for an outlet extension.
pub const MINIMUM_OUTLET_EXTENSION_DIAMETERS: u32 = 5;

/// Suggested straight extension, in equivalent diameters, of an outlet with backflow at
/// outflow Reynolds number `reynolds`: the laminar development length 0.06 Re (the length over
/// which a disturbed laminar profile relaxes towards the developed one), and never fewer than
/// [`MINIMUM_OUTLET_EXTENSION_DIAMETERS`].
pub fn suggested_extension_diameters(reynolds: f64) -> u32 {
    let development = (0.06 * reynolds.max(0.0)).ceil();
    if development.is_finite() && development < f64::from(u32::MAX) {
        (development as u32).max(MINIMUM_OUTLET_EXTENSION_DIAMETERS)
    } else {
        MINIMUM_OUTLET_EXTENSION_DIAMETERS
    }
}

impl CanonicalFluidBoundaryInflow {
    /// The extension that moves pressure outlet `boundary_id` past its backflow; `None` for any
    /// other boundary and for an outlet without inflow.
    pub fn repair(&self, boundary_id: &str) -> Option<FluidOutletRepair> {
        (self.pressure_outlet && self.face_count > 0).then(|| {
            let diameters = suggested_extension_diameters(self.reynolds_number);
            FluidOutletRepair::ExtendOutlet {
                boundary_id: boundary_id.to_owned(),
                diameters,
                length_m: f64::from(diameters) * self.equivalent_diameter_m,
            }
        })
    }

    /// The entering flow over `faces` of one authority at face flux `q`.
    pub(in crate::physics::cfd::canonical) fn evaluate(
        p: &CanonicalFluidProblem<'_>,
        faces: &[usize],
        q: &[f64],
    ) -> Self {
        let (mut count, mut inflow, mut outflow, mut area) = (0u64, 0.0f64, 0.0f64, 0.0f64);
        for &i in faces {
            area += p.topology.faces[i].area_m2.canonical_value();
            if q[i] < 0.0 {
                count += 1;
                inflow -= q[i];
            } else {
                outflow += q[i];
            }
        }
        let diameter = (4.0 * area / std::f64::consts::PI).sqrt();
        let mean_velocity = if area > 0.0 {
            (outflow - inflow) / area
        } else {
            0.0
        };
        let exchanged = inflow + outflow;
        let inflow_fraction = if exchanged > 0.0 {
            inflow / exchanged
        } else {
            0.0
        };
        Self {
            pressure_outlet: faces
                .first()
                .is_some_and(|i| matches!(p.boundaries[*i], FaceBoundary::PressureOutlet { .. })),
            face_count: count,
            volume_flow_rate_m3_per_s: inflow,
            inflow_fraction,
            equivalent_diameter_m: diameter,
            reynolds_number: p.density * mean_velocity.abs() * diameter / p.viscosity,
        }
    }
}
