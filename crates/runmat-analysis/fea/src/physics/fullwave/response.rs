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
use super::wave_port::{modal_power, PortModes};
use super::{
    c64, invalid, port_drives, problem_port_ids, FullWaveError, FullWaveProblem, PortSupport,
    WaveBoundary, WaveModeReport, EPS0_F_PER_M, MU0_H_PER_M,
};
use super::{FactorCounts, LinearSolver, MethodChoice};
use crate::solve::complex_symmetric::SINGLE_PRECISION_RESIDUAL;
use crate::topology::nedelec::{TET_EDGES, TET_FACES};
use std::collections::HashSet;

/// Terminal quantities of one port in one excitation (full-port values). For a wave-port
/// mode with characteristic impedance Z, V = √Z (a + b) and I = (a − b)/√Z at the
/// reference plane; without an impedance definition Z is taken as 1.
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
    /// Power of the wave incident on the driven port.
    pub incident_w: f64,
    /// Power delivered by the Norton source of the driven port, ½ Re(V I_s*). For a driven
    /// wave port, the net power that enters through its face.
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
    /// Power delivered to the other ports' reference loads, ½ |V|²/Z0, and power that
    /// leaves through the other wave ports.
    pub port_load_w: f64,
    /// Dissipation in the driven port's own reference resistor, ½ |V|²/Z0.
    pub driven_port_internal_w: f64,
    /// Outward Poynting flux through the boundary of `flux_region`, when one is given. It is
    /// an independent check on the other terms, and coarser than they are: they close on the
    /// discrete system to the solver's residual, while the flux takes H from the curl of E,
    /// whose error on first-order elements falls only in proportion to the cell size.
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
    /// Frequencies solved side by side on this machine while this one ran.
    pub lanes: usize,
    /// Ranks that shared the sweep this point belongs to (1 for a local solve).
    pub ranks: usize,
    pub assembly_s: f64,
    pub solve_s: f64,
    pub recovery_s: f64,
    pub worst_relative_residual: f64,
    /// The linear solver that ran and why. `MethodChoice::notice` gives a message for the user
    /// when the direct solver was tried first and given up.
    pub method: MethodChoice,
    /// Iterations of the slowest port; zero when the direct solver ran.
    pub iterations: usize,
    /// Refinement steps of the direct solver, for the port that took most.
    pub refinement_steps: usize,
    /// Factorizations by precision. A `rejected` one was computed twice.
    pub factors: FactorCounts,
}

impl SolveDiagnostics {
    /// The path of the linear solve in plain words: the solver and why it ran, the precision
    /// of its factors, any second factorization, replaced pivots, steps and residual.
    pub fn linear_summary(&self) -> String {
        let f = &self.factors;
        let residual = self.worst_relative_residual;
        let mut text = self.method.to_string();
        if self.method.solver == LinearSolver::Iterative {
            text += &format!(
                " It took {} iterations to a relative residual of {residual:.1e}; {} blocks were factored in single and {} in double precision.",
                self.iterations, f.single, f.double
            );
        } else {
            text += &format!(
                " The matrix was factored in {} precision and refined in {} steps to a relative residual of {residual:.1e}.",
                if f.single > 0 { "single" } else { "double" },
                self.refinement_steps
            );
            if residual > SINGLE_PRECISION_RESIDUAL {
                text += &format!(
                    " Rounding stopped refinement above {SINGLE_PRECISION_RESIDUAL:.0e}; up to {:.0e} is accepted.",
                    super::linear::RESIDUAL_TARGET
                );
            }
        }
        if f.rejected > 0 {
            text += &format!(
                " Factored twice, because single precision was not accurate enough: {}.",
                f.rejected
            );
        }
        if f.replaced_pivots + f.rejected_replaced_pivots > 0 {
            text += &format!(
                " Pivots replaced: {} in the factors used, {} in those discarded.",
                f.replaced_pivots, f.rejected_replaced_pivots
            );
        }
        text
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FullWaveSolution {
    pub frequency_hz: f64,
    pub port_ids: Vec<String>,
    /// s[i][j]: wave out of port i when port j is driven.
    pub s: Vec<Vec<c64>>,
    /// Input impedance of each port with all other ports terminated (full-port, Ω). For a
    /// wave port it is Z (1 + S)/(1 − S) with the mode's impedance, or normalized to it
    /// (Z = 1) when the port defines none.
    pub input_impedance_ohm: Vec<c64>,
    pub excitations: Vec<FullWaveExcitation>,
    /// Every matched wave-port mode at this frequency, in port and mode order.
    pub wave_modes: Vec<WaveModeReport>,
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

/// V = −(L/M) ∫ E·û of a lumped port.
fn port_voltage(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    port: &PortConstants,
    support: &PortSupport,
    coefficients: &[c64],
) -> Result<c64, FullWaveError> {
    let mut integral = c64::new(0.0, 0.0);
    let mut add = |t: usize, lambda: &[f64; 4], w: f64| {
        let (e, _) = field(space, coefficients, t, lambda);
        for k in 0..3 {
            integral += e[k] * (port.direction[k] * w);
        }
    };
    match support {
        PortSupport::Volume(tets) => {
            let rule = volume_rule(space.order);
            for &t in tets {
                for (lambda, weight) in &rule {
                    add(t, lambda, weight * space.geometry[t].volume_m3);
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
                    add(t, &lambda, weight * area);
                }
            }
        }
    }
    Ok(-integral * (port.length / port.measure))
}

/// One S-matrix port as recovery sees it.
struct PortTerminals {
    /// Incident power-wave amplitude when this port is driven.
    drive: f64,
    /// e^{γd}: moves an outgoing or incident wave to the port's reference plane.
    plane_shift: c64,
    /// Impedance that turns normalized waves into V, I and Z_in (modelled port).
    impedance: c64,
    symmetry_factor: f64,
}

fn port_terminals(
    problem: &FullWaveProblem,
    lumped: &[PortConstants],
    waves: &[PortModes],
) -> Vec<PortTerminals> {
    let one = c64::new(1.0, 0.0);
    let mut out: Vec<PortTerminals> = lumped
        .iter()
        .zip(&problem.ports)
        .map(|(port, spec)| PortTerminals {
            drive: port.z0_model.sqrt().recip(),
            plane_shift: one,
            impedance: c64::new(port.z0_model, 0.0),
            symmetry_factor: spec.symmetry_impedance_factor,
        })
        .collect();
    for (port, spec) in waves.iter().zip(&problem.wave_ports) {
        for mode in &port.modes[..spec.driven_modes] {
            out.push(PortTerminals {
                drive: 1.0,
                plane_shift: (mode.gamma * spec.deembed_m).exp(),
                impedance: mode
                    .impedance
                    .map_or(one, |z| z * spec.symmetry_impedance_factor),
                symmetry_factor: spec.symmetry_impedance_factor,
            });
        }
    }
    out
}

pub(super) fn recover(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    frequency_hz: f64,
    solved: LinearSolution,
    waves: &[PortModes],
) -> Result<FullWaveSolution, FullWaveError> {
    let wave = Wave::new(frequency_hz)?;
    let lumped = port_constants(problem, space)?;
    let terminals = port_terminals(problem, &lumped, waves);
    let drives = port_drives(problem);
    let port_ids = problem_port_ids(problem);
    let n_ports = terminals.len();
    let free = space.free_count();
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
        let driven = &terminals[j];
        let mut port_load = 0.0;
        let mut driven_internal = 0.0;
        let mut accepted = 0.0;
        let mut source = 0.0;
        // Total normalized wave a + b at each port, at its own face.
        let mut totals = Vec::with_capacity(n_ports);
        for (i, port) in lumped.iter().enumerate() {
            let v = port_voltage(
                problem,
                space,
                port,
                &problem.ports[i].support,
                &coefficients,
            )?;
            totals.push(v / port.z0_model.sqrt());
            if i == j {
                let i_source = 2.0 / port.z0_model;
                let current = c64::new(i_source, 0.0) - v / port.z0_model;
                accepted = 0.5 * (v * current.conj()).re;
                source = 0.5 * (v * i_source).re;
                driven_internal = 0.5 * v.norm_sqr() / port.z0_model;
            } else {
                port_load += 0.5 * v.norm_sqr() / port.z0_model;
            }
        }
        let mut wave_load = 0.0;
        let mut unknown = free + lumped.len();
        for (p, port) in waves.iter().enumerate() {
            let v = &solved.columns[j][unknown..unknown + port.modes.len()];
            unknown += port.modes.len();
            let mut a = vec![c64::new(0.0, 0.0); port.modes.len()];
            let entering = match drives[j] {
                Some((driven_port, mode)) if driven_port == p => {
                    a[mode] = c64::new(1.0, 0.0);
                    let entering = modal_power(port, v, &a);
                    accepted = entering;
                    source = entering;
                    0.0
                }
                _ => modal_power(port, v, &a),
            };
            wave_load -= entering;
            totals.extend(&v[..problem.wave_ports[p].driven_modes]);
        }
        port_load += wave_load;
        let mut responses = Vec::with_capacity(n_ports);
        for (i, port) in terminals.iter().enumerate() {
            let incident = if i == j { port.drive } else { 0.0 };
            let scattered = totals[i] - incident;
            s[i][j] = scattered / driven.drive * port.plane_shift * driven.plane_shift;
            // Waves at the reference plane, for the terminal quantities.
            let (a, b) = (incident / port.plane_shift, scattered * port.plane_shift);
            let root = port.impedance.sqrt();
            responses.push(PortResponse {
                port_id: port_ids[i].clone(),
                // Full-port terminal values: a magnetic-wall symmetry keeps V and scales I.
                voltage_v: root * (a + b),
                current_a: (a - b) / root * port.symmetry_factor,
            });
        }
        let one = c64::new(1.0, 0.0);
        input_impedance
            .push(driven.impedance * (one + s[j][j]) / (one - s[j][j]) / driven.symmetry_factor);
        let radiated = losses.pml + losses.absorbing;
        let dissipated = losses.conductor + losses.volume + port_load;
        let sinks = radiated + dissipated;
        let power = PowerBalance {
            incident_w: 0.5 * driven.drive * driven.drive,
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
            driven_port: port_ids[j].clone(),
            coefficients,
            ports: responses,
            power,
        });
    }
    Ok(FullWaveSolution {
        frequency_hz,
        port_ids,
        s,
        input_impedance_ohm: input_impedance,
        excitations,
        wave_modes: waves.iter().flat_map(|p| p.reports.clone()).collect(),
        diagnostics: SolveDiagnostics {
            unknowns: free,
            tetrahedra: problem.mesh.tets.len(),
            worst_relative_residual: solved.worst_relative_residual,
            method: solved.choice,
            iterations: solved.iterations,
            refinement_steps: solved.refinement_steps,
            factors: solved.factors,
            ..SolveDiagnostics::default()
        },
    })
}

struct FieldLosses {
    pml: f64,
    absorbing: f64,
    conductor: f64,
    volume: f64,
    poynting: Option<f64>,
}

/// Tetrahedra per task of the loss integrals.
const LOSS_BATCH: usize = 4096;

fn field_losses(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    wave: Wave,
    coefficients: &[c64],
) -> Result<FieldLosses, FullWaveError> {
    let rule = volume_rule(space.order);
    // Fixed batches, summed in order: the result does not depend on the thread count.
    let batches: Vec<usize> = (0..problem.mesh.tets.len()).step_by(LOSS_BATCH).collect();
    let losses = runmat_cpu_execution::ordered_map(&batches, |&first| {
        let (mut pml, mut volume) = (0.0, 0.0);
        let last = (first + LOSS_BATCH).min(problem.mesh.tets.len());
        for t in first..last {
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
        (pml, volume)
    });
    let (pml, volume) = losses
        .into_iter()
        .fold((0.0, 0.0), |sum, part| (sum.0 + part.0, sum.1 + part.1));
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

    /// Gradients of the four barycentric functions and the volume of a tetrahedron.
    pub(super) fn linear_gradients(&self, tet: usize) -> ([[f64; 3]; 4], f64) {
        let geometry = &self.space.geometry[tet];
        (geometry.gradients, geometry.volume_m3)
    }

    /// Node pairs of the edges of `tet` on which the tangential field is eliminated.
    pub(super) fn conducting_edges(&self, tet: usize) -> Vec<[usize; 2]> {
        TET_EDGES
            .iter()
            .enumerate()
            .filter(|&(e, _)| self.space.dof_row[self.space.tet_dofs[tet][e]] == NOT_FREE)
            .map(|(_, pair)| pair.map(|c| self.problem.mesh.tets[tet][c]))
            .collect()
    }

    /// Tetrahedra on either side of a mesh face (one on the mesh boundary).
    pub(super) fn adjacent_tets(&self, triangle: [usize; 3]) -> Result<Vec<usize>, FullWaveError> {
        Ok(self
            .space
            .face_tets(triangle)?
            .iter()
            .map(|&(tet, _)| tet)
            .collect())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_summary_names_the_exception_and_the_second_factorization() {
        let mut d = SolveDiagnostics {
            refinement_steps: 3,
            worst_relative_residual: 1.64e-12,
            factors: FactorCounts {
                single: 0,
                double: 1,
                rejected: 1,
                replaced_pivots: 0,
                rejected_replaced_pivots: 18,
            },
            ..SolveDiagnostics::default()
        };
        let text = d.linear_summary();
        for part in [
            "factored in double precision and refined in 3 steps to a relative residual of 1.6e-12",
            "Rounding stopped refinement above 1e-12; up to 1e-8 is accepted.",
            "Factored twice",
            "0 in the factors used, 18 in those discarded",
        ] {
            assert!(text.contains(part), "{text}");
        }
        d.worst_relative_residual = 5e-14;
        d.factors = FactorCounts {
            single: 1,
            ..FactorCounts::default()
        };
        let text = d.linear_summary();
        assert!(text.contains("single precision"));
        for part in ["Rounding", "twice", "Pivots"] {
            assert!(!text.contains(part), "{text}");
        }
    }
}
