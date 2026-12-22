//! Recovery: port voltages and currents, S-parameters, input impedance, the power balance
//! and the Poynting flux check. Power values are for the modelled domain; with symmetry
//! planes they are the modelled fraction of the full structure's power, so ratios such as
//! efficiency and the balance error are unaffected.
use super::assemble::{
    absorbing_admittance, material_tensors, pml_stretch, port_constants, surface_rule,
    triangle_area_normal, volume_rule, PortConstants, Wave,
};
use super::linear::LinearSolution;
use super::space::{dot, lift_to_tet, WaveSpace, NOT_FREE};
use super::{
    c64, invalid, FullWaveError, FullWaveProblem, PortSupport, WaveBoundary, EPS0_F_PER_M,
    MU0_H_PER_M,
};
use crate::topology::nedelec::TET_FACES;
use std::collections::HashSet;

/// Terminal quantities of one port in one excitation (full-port values).
#[derive(Debug, Clone, PartialEq)]
pub struct PortResponse {
    pub port_id: String,
    pub voltage_v: c64,
    /// Current delivered into the structure at the positive terminal.
    pub current_a: c64,
}

/// Time-averaged powers of one excitation, in watts for the modelled domain.
#[derive(Debug, Clone, PartialEq)]
pub struct PowerBalance {
    /// Power delivered by the Norton source of the driven port, ½ Re(V I_s*).
    pub source_w: f64,
    /// Power accepted at the driven port's terminals, ½ Re(V I*).
    pub accepted_w: f64,
    /// Power absorbed in the PML.
    pub pml_absorbed_w: f64,
    /// Power leaving through absorbing boundaries.
    pub absorbing_boundary_w: f64,
    /// Conductor loss on surface-impedance boundaries.
    pub conductor_loss_w: f64,
    /// Dielectric, magnetic and conduction loss in the volume outside the PML.
    pub volume_loss_w: f64,
    /// Power delivered to the other ports' reference loads, ½ |V|²/Z0.
    pub port_load_w: f64,
    /// Field-integrated dissipation in the driven port's own reference resistor.
    pub driven_port_internal_w: f64,
    /// Outward Poynting flux through the boundary of `flux_region`, when one is given.
    pub poynting_flux_w: Option<f64>,
    /// |accepted − (radiated + dissipated)| / accepted, with radiated = PML + absorbing
    /// boundary and dissipated = conductor + volume + other port loads.
    pub relative_balance_error: f64,
    /// |source − all field-integrated sinks| / source: the discrete power identity.
    pub relative_discrete_identity_error: f64,
}

impl PowerBalance {
    pub fn radiated_w(&self) -> f64 {
        self.pml_absorbed_w + self.absorbing_boundary_w
    }
    pub fn dissipated_w(&self) -> f64 {
        self.conductor_loss_w + self.volume_loss_w + self.port_load_w
    }
    /// Radiation efficiency: radiated / (radiated + conductor + volume loss).
    pub fn radiation_efficiency(&self) -> f64 {
        let radiated = self.radiated_w();
        radiated / (radiated + self.conductor_loss_w + self.volume_loss_w)
    }
}

/// One driven port with all others terminated.
#[derive(Debug, Clone, PartialEq)]
pub struct FullWaveExcitation {
    pub driven_port: String,
    /// Coefficients of every global degree of freedom (zero where eliminated).
    pub coefficients: Vec<c64>,
    pub ports: Vec<PortResponse>,
    pub power: PowerBalance,
}

/// Timings and sizes of one frequency solve.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SolveDiagnostics {
    pub unknowns: usize,
    pub tetrahedra: usize,
    pub threads: usize,
    /// Ranks that shared the sweep this point belongs to (1 for a local solve).
    pub ranks: usize,
    pub assembly_s: f64,
    pub solve_s: f64,
    pub recovery_s: f64,
    pub worst_relative_residual: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FullWaveSolution {
    pub frequency_hz: f64,
    pub port_ids: Vec<String>,
    /// s[i][j]: wave out of port i when port j is driven.
    pub s: Vec<Vec<c64>>,
    /// Input impedance of each port with all other ports terminated (full-port, Ω).
    pub input_impedance_ohm: Vec<c64>,
    pub excitations: Vec<FullWaveExcitation>,
    pub diagnostics: SolveDiagnostics,
}

/// E and curl E of a coefficient vector at a barycentric point of tetrahedron t.
pub(super) fn field(
    space: &WaveSpace,
    coefficients: &[c64],
    t: usize,
    lambda: &[f64; 4],
) -> ([c64; 3], [c64; 3]) {
    let (values, curls) = space.basis(t, lambda);
    let mut e = [c64::new(0.0, 0.0); 3];
    let mut c = [c64::new(0.0, 0.0); 3];
    for i in 0..space.basis_count {
        let a = coefficients[space.tet_dofs[t][i]];
        if a == c64::new(0.0, 0.0) {
            continue;
        }
        for k in 0..3 {
            e[k] += a * values[i][k];
            c[k] += a * curls[i][k];
        }
    }
    (e, c)
}

fn port_voltage(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    port: &PortConstants,
    support: &PortSupport,
    coefficients: &[c64],
) -> Result<(c64, f64), FullWaveError> {
    // Returns V = −(L/M) ∫ E·û and ∫ |E·û|².
    let mut integral = c64::new(0.0, 0.0);
    let mut squared = 0.0;
    match support {
        PortSupport::Volume(tets) => {
            let rule = volume_rule(space.order);
            for &t in tets {
                for (lambda, weight) in &rule {
                    let w = weight * space.geometry[t].volume_m3;
                    let (e, _) = field(space, coefficients, t, lambda);
                    let eu = e[0] * port.direction[0]
                        + e[1] * port.direction[1]
                        + e[2] * port.direction[2];
                    integral += eu * w;
                    squared += eu.norm_sqr() * w;
                }
            }
        }
        PortSupport::Surface(tris) => {
            for tri in tris {
                let &(t, _) = space
                    .face_tets(*tri)?
                    .first()
                    .expect("face has a tetrahedron");
                let (area, _) = triangle_area_normal(&problem.mesh.nodes, tri);
                for (mu, weight) in &surface_rule() {
                    let lambda = lift_to_tet(&problem.mesh.tets[t], tri, mu);
                    let (e, _) = field(space, coefficients, t, &lambda);
                    let eu = e[0] * port.direction[0]
                        + e[1] * port.direction[1]
                        + e[2] * port.direction[2];
                    integral += eu * (weight * area);
                    squared += eu.norm_sqr() * weight * area;
                }
            }
        }
    }
    Ok((-integral * (port.length / port.measure), squared))
}

pub(super) fn recover(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    frequency_hz: f64,
    solved: LinearSolution,
) -> Result<FullWaveSolution, FullWaveError> {
    let wave = Wave::new(frequency_hz)?;
    let ports = port_constants(problem, space)?;
    let n_ports = ports.len();
    let mut s = vec![vec![c64::new(0.0, 0.0); n_ports]; n_ports];
    let mut input_impedance = Vec::with_capacity(n_ports);
    let mut excitations = Vec::with_capacity(n_ports);
    let losses_by_column =
        runmat_cpu_execution::ordered_map(&solved.columns.iter().collect::<Vec<_>>(), |column| {
            let mut coefficients = vec![c64::new(0.0, 0.0); space.dof_row.len()];
            for (dof, &row) in space.dof_row.iter().enumerate() {
                if row != NOT_FREE {
                    coefficients[dof] = column[row];
                }
            }
            let losses = field_losses(problem, space, wave, &coefficients);
            (coefficients, losses)
        });
    for (j, (coefficients, losses)) in losses_by_column.into_iter().enumerate() {
        let losses = losses?;
        let mut responses = Vec::with_capacity(n_ports);
        let mut port_load = 0.0;
        let mut driven_internal = 0.0;
        let mut accepted = 0.0;
        let mut source = 0.0;
        for (i, port) in ports.iter().enumerate() {
            let (v, squared) = port_voltage(
                problem,
                space,
                port,
                &problem.ports[i].support,
                &coefficients,
            )?;
            let i_source = if i == j { 2.0 / port.z0_model } else { 0.0 };
            let current = c64::new(i_source, 0.0) - v / port.z0_model;
            s[i][j] =
                (v - if i == j { 1.0 } else { 0.0 }) * (ports[j].z0_model / port.z0_model).sqrt();
            if i == j {
                accepted = 0.5 * (v * current.conj()).re;
                source = 0.5 * (v * i_source).re;
                driven_internal = 0.5 * port.conductance * squared;
                input_impedance.push(v / current / problem.ports[i].symmetry_impedance_factor);
            } else {
                port_load += 0.5 * v.norm_sqr() / port.z0_model;
            }
            let factor = problem.ports[i].symmetry_impedance_factor;
            responses.push(PortResponse {
                port_id: problem.ports[i].id.clone(),
                // Full-port terminal values: a magnetic-wall symmetry keeps V and scales I.
                voltage_v: v,
                current_a: current * factor,
            });
        }
        let radiated = losses.pml + losses.absorbing;
        let dissipated = losses.conductor + losses.volume + port_load;
        let sinks = radiated + losses.conductor + losses.volume + losses.port_field_internal(j);
        let power = PowerBalance {
            source_w: source,
            accepted_w: accepted,
            pml_absorbed_w: losses.pml,
            absorbing_boundary_w: losses.absorbing,
            conductor_loss_w: losses.conductor,
            volume_loss_w: losses.volume,
            port_load_w: port_load,
            driven_port_internal_w: driven_internal,
            poynting_flux_w: losses.poynting,
            relative_balance_error: (accepted - radiated - dissipated).abs() / accepted.abs(),
            relative_discrete_identity_error: (source - sinks - driven_internal).abs()
                / source.abs(),
        };
        excitations.push(FullWaveExcitation {
            driven_port: problem.ports[j].id.clone(),
            coefficients,
            ports: responses,
            power,
        });
    }
    Ok(FullWaveSolution {
        frequency_hz,
        port_ids: problem.ports.iter().map(|p| p.id.clone()).collect(),
        s,
        input_impedance_ohm: input_impedance,
        excitations,
        diagnostics: SolveDiagnostics {
            unknowns: space.free_count(),
            tetrahedra: problem.mesh.tets.len(),
            worst_relative_residual: solved.worst_relative_residual,
            ..SolveDiagnostics::default()
        },
    })
}

struct FieldLosses {
    pml: f64,
    absorbing: f64,
    conductor: f64,
    volume: f64,
    /// Field-integrated dissipation of each terminated port's resistor (by port).
    port_internal: Vec<f64>,
    poynting: Option<f64>,
}

impl FieldLosses {
    /// Field-integrated dissipation in every port resistor except the driven one.
    fn port_field_internal(&self, driven: usize) -> f64 {
        self.port_internal
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != driven)
            .map(|(_, p)| p)
            .sum()
    }
}

fn field_losses(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    wave: Wave,
    coefficients: &[c64],
) -> Result<FieldLosses, FullWaveError> {
    let rule = volume_rule(space.order);
    let (mut pml, mut volume) = (0.0, 0.0);
    for t in 0..problem.mesh.tets.len() {
        let geometry = &space.geometry[t];
        for (lambda, weight) in &rule {
            let w = weight * geometry.volume_m3;
            let x = geometry.position(lambda);
            let (eps, nu) = material_tensors(problem, wave, t, x);
            let (e, curl) = field(space, coefficients, t, lambda);
            let mut density = 0.0;
            for k in 0..3 {
                density += -0.5 * wave.omega * EPS0_F_PER_M * eps[k].im * e[k].norm_sqr();
                density += 0.5 / (wave.omega * MU0_H_PER_M) * nu[k].im * curl[k].norm_sqr();
            }
            let in_pml = problem
                .pml
                .as_ref()
                .is_some_and(|p| pml_stretch(p, wave.k0, x).iter().any(|s| s.im != 0.0));
            if in_pml {
                pml += density * w;
            } else {
                volume += density * w;
            }
        }
    }
    let (mut absorbing, mut conductor) = (0.0, 0.0);
    for surface in &problem.surfaces {
        for tri in &surface.triangles {
            let admittance = match surface.boundary {
                WaveBoundary::Pec => continue,
                WaveBoundary::Absorbing => absorbing_admittance(problem, space, tri)?,
                WaveBoundary::Impedance {
                    surface_impedance_ohm,
                } => c64::new(1.0, 0.0) / surface_impedance_ohm,
            };
            let tangential = surface_tangential_square(problem, space, coefficients, tri)?;
            let p = 0.5 * admittance.re * tangential;
            match surface.boundary {
                WaveBoundary::Absorbing => absorbing += p,
                _ => conductor += p,
            }
        }
    }
    let ports = port_constants(problem, space)?;
    let mut port_internal = Vec::with_capacity(ports.len());
    for (port, spec) in ports.iter().zip(&problem.ports) {
        let (_, squared) = port_voltage(problem, space, port, &spec.support, coefficients)?;
        port_internal.push(0.5 * port.conductance * squared);
    }
    let poynting = if problem.flux_region.is_empty() {
        None
    } else {
        Some(poynting_flux(problem, space, wave, coefficients)?)
    };
    Ok(FieldLosses {
        pml,
        absorbing,
        conductor,
        volume,
        port_internal,
        poynting,
    })
}

fn surface_tangential_square(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    coefficients: &[c64],
    tri: &[usize; 3],
) -> Result<f64, FullWaveError> {
    let &(t, _) = space
        .face_tets(*tri)?
        .first()
        .expect("face has a tetrahedron");
    let (area, normal) = triangle_area_normal(&problem.mesh.nodes, tri);
    let mut total = 0.0;
    for (mu, weight) in &surface_rule() {
        let lambda = lift_to_tet(&problem.mesh.tets[t], tri, mu);
        let (e, _) = field(space, coefficients, t, &lambda);
        let en = e[0] * normal[0] + e[1] * normal[1] + e[2] * normal[2];
        let tangential: f64 = (0..3).map(|k| (e[k] - en * normal[k]).norm_sqr()).sum();
        total += weight * area * tangential;
    }
    Ok(total)
}

/// One triangle of the flux-region boundary, with quadrature points lifted into the
/// region-side tetrahedron.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceFacet {
    pub tet: usize,
    pub triangle: [usize; 3],
    /// Unit normal pointing out of the flux region.
    pub outward_normal: [f64; 3],
    /// (tetrahedron barycentrics, weight in m²) per quadrature point.
    pub quadrature: Vec<([f64; 4], f64)>,
}

/// Evaluates E and H of a solved excitation anywhere in the mesh, and lists the closed
/// surface around `flux_region` (the Huygens surface for near-to-far-field transforms).
pub struct FieldEvaluator<'a> {
    problem: &'a FullWaveProblem,
    space: SpaceRef<'a>,
}

enum SpaceRef<'a> {
    Owned(Box<WaveSpace>),
    Borrowed(&'a WaveSpace),
}

impl std::ops::Deref for SpaceRef<'_> {
    type Target = WaveSpace;
    fn deref(&self) -> &WaveSpace {
        match self {
            Self::Owned(space) => space,
            Self::Borrowed(space) => space,
        }
    }
}

impl<'a> FieldEvaluator<'a> {
    pub fn new(problem: &'a FullWaveProblem) -> Result<Self, FullWaveError> {
        Ok(Self {
            problem,
            space: SpaceRef::Owned(Box::new(WaveSpace::build(problem)?)),
        })
    }

    /// Physical position of a barycentric point of tetrahedron `tet`.
    pub fn position(&self, tet: usize, lambda: &[f64; 4]) -> [f64; 3] {
        self.space.geometry[tet].position(lambda)
    }

    /// (E in V/m, H in A/m) of `coefficients` (a `FullWaveExcitation`) at a point.
    pub fn fields(
        &self,
        coefficients: &[c64],
        frequency_hz: f64,
        tet: usize,
        lambda: &[f64; 4],
    ) -> Result<([c64; 3], [c64; 3]), FullWaveError> {
        let wave = Wave::new(frequency_hz)?;
        let x = self.position(tet, lambda);
        let (_, nu) = material_tensors(self.problem, wave, tet, x);
        let (e, curl) = field(&self.space, coefficients, tet, lambda);
        // curl E = −iωμ0 μ H  ⇒  H = (i/(ωμ0)) ν curl E
        let h = std::array::from_fn(|k| {
            c64::new(0.0, 1.0 / (wave.omega * MU0_H_PER_M)) * nu[k] * curl[k]
        });
        Ok((e, h))
    }

    /// Boundary triangles of `flux_region` that do not face another region tetrahedron.
    pub fn flux_surface(&self) -> Result<Vec<SurfaceFacet>, FullWaveError> {
        let problem = self.problem;
        let region: HashSet<usize> = problem.flux_region.iter().copied().collect();
        let rule = surface_rule();
        let mut facets = Vec::new();
        for &t in &problem.flux_region {
            let tet = *problem
                .mesh
                .tets
                .get(t)
                .ok_or_else(|| invalid("flux region tetrahedron"))?;
            for (f, corners) in TET_FACES.iter().enumerate() {
                let tri = corners.map(|c| tet[c]);
                if self
                    .space
                    .face_tets(tri)?
                    .iter()
                    .any(|&(other, _)| other != t && region.contains(&other))
                {
                    continue;
                }
                let (area, mut normal) = triangle_area_normal(&problem.mesh.nodes, &tri);
                let opposite = problem.mesh.nodes[tet[f]];
                let to_opposite: [f64; 3] =
                    std::array::from_fn(|k| opposite[k] - problem.mesh.nodes[tri[0]][k]);
                if dot(normal, to_opposite) > 0.0 {
                    normal = normal.map(|v| -v);
                }
                facets.push(SurfaceFacet {
                    tet: t,
                    triangle: tri,
                    outward_normal: normal,
                    quadrature: rule
                        .iter()
                        .map(|(mu, weight)| (lift_to_tet(&tet, &tri, mu), weight * area))
                        .collect(),
                });
            }
        }
        Ok(facets)
    }
}

/// Outward ½ Re ∮ (E × H*)·n over the boundary of the flux region.
fn poynting_flux(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    wave: Wave,
    coefficients: &[c64],
) -> Result<f64, FullWaveError> {
    let evaluator = FieldEvaluator {
        problem,
        space: SpaceRef::Borrowed(space),
    };
    let frequency = wave.omega / (2.0 * std::f64::consts::PI);
    let mut flux = 0.0;
    for facet in evaluator.flux_surface()? {
        for (lambda, weight) in &facet.quadrature {
            let (e, h) = evaluator.fields(coefficients, frequency, facet.tet, lambda)?;
            let hc = h.map(|v| v.conj());
            let poynting = [
                e[1] * hc[2] - e[2] * hc[1],
                e[2] * hc[0] - e[0] * hc[2],
                e[0] * hc[1] - e[1] * hc[0],
            ];
            flux += weight
                * (0..3)
                    .map(|k| 0.5 * poynting[k].re * facet.outward_normal[k])
                    .sum::<f64>();
        }
    }
    Ok(flux)
}

/// Port-level summary of one frequency: what a sweep transports between ranks.
#[derive(Debug, Clone, PartialEq)]
pub struct FullWaveSweepPoint {
    pub frequency_hz: f64,
    pub port_ids: Vec<String>,
    pub s: Vec<Vec<c64>>,
    pub input_impedance_ohm: Vec<c64>,
    /// Power balance per driven port, in port order.
    pub power: Vec<PowerBalance>,
    pub diagnostics: SolveDiagnostics,
}

impl FullWaveSolution {
    pub fn summary(&self) -> FullWaveSweepPoint {
        FullWaveSweepPoint {
            frequency_hz: self.frequency_hz,
            port_ids: self.port_ids.clone(),
            s: self.s.clone(),
            input_impedance_ohm: self.input_impedance_ohm.clone(),
            power: self.excitations.iter().map(|e| e.power.clone()).collect(),
            diagnostics: self.diagnostics.clone(),
        }
    }
}

const POWER_FIELDS: usize = 12;
const DIAGNOSTIC_FIELDS: usize = 8;

impl FullWaveSweepPoint {
    /// Flat `f64` encoding for rank transport.
    pub fn pack(&self) -> Vec<f64> {
        let n = self.port_ids.len();
        let mut out = vec![self.frequency_hz, n as f64];
        for row in &self.s {
            for value in row {
                out.extend([value.re, value.im]);
            }
        }
        for z in &self.input_impedance_ohm {
            out.extend([z.re, z.im]);
        }
        for p in &self.power {
            out.extend([
                p.source_w,
                p.accepted_w,
                p.pml_absorbed_w,
                p.absorbing_boundary_w,
                p.conductor_loss_w,
                p.volume_loss_w,
                p.port_load_w,
                p.driven_port_internal_w,
                p.poynting_flux_w.unwrap_or(f64::NAN),
                p.relative_balance_error,
                p.relative_discrete_identity_error,
                f64::from(u8::from(p.poynting_flux_w.is_some())),
            ]);
        }
        let d = &self.diagnostics;
        out.extend([
            d.unknowns as f64,
            d.tetrahedra as f64,
            d.threads as f64,
            d.ranks as f64,
            d.assembly_s,
            d.solve_s,
            d.recovery_s,
            d.worst_relative_residual,
        ]);
        out
    }

    pub fn unpack(port_ids: &[String], values: &[f64]) -> Result<Self, FullWaveError> {
        let n = port_ids.len();
        let expected = 2 + 2 * n * n + 2 * n + POWER_FIELDS * n + DIAGNOSTIC_FIELDS;
        if values.len() != expected || values[1] as usize != n {
            return Err(invalid(
                "sweep point encoding does not match the port count",
            ));
        }
        let mut cursor = 2;
        let mut complex = || {
            let z = c64::new(values[cursor], values[cursor + 1]);
            cursor += 2;
            z
        };
        let s = (0..n)
            .map(|_| (0..n).map(|_| complex()).collect())
            .collect();
        let input_impedance_ohm = (0..n).map(|_| complex()).collect();
        let mut cursor = 2 + 2 * n * n + 2 * n;
        let power = (0..n)
            .map(|_| {
                let v = &values[cursor..cursor + POWER_FIELDS];
                cursor += POWER_FIELDS;
                PowerBalance {
                    source_w: v[0],
                    accepted_w: v[1],
                    pml_absorbed_w: v[2],
                    absorbing_boundary_w: v[3],
                    conductor_loss_w: v[4],
                    volume_loss_w: v[5],
                    port_load_w: v[6],
                    driven_port_internal_w: v[7],
                    poynting_flux_w: (v[11] != 0.0).then_some(v[8]),
                    relative_balance_error: v[9],
                    relative_discrete_identity_error: v[10],
                }
            })
            .collect();
        let d = &values[cursor..];
        Ok(Self {
            frequency_hz: values[0],
            port_ids: port_ids.to_vec(),
            s,
            input_impedance_ohm,
            power,
            diagnostics: SolveDiagnostics {
                unknowns: d[0] as usize,
                tetrahedra: d[1] as usize,
                threads: d[2] as usize,
                ranks: d[3] as usize,
                assembly_s: d[4],
                solve_s: d[5],
                recovery_s: d[6],
                worst_relative_residual: d[7],
            },
        })
    }
}
