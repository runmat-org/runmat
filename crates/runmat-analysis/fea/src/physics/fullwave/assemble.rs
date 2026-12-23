//! Assembly of the reduced complex system and one right-hand side per port.
//! Element matrices run on the shared CPU pool (`runmat_cpu_execution::ordered_map`), in
//! deterministic order.
use super::operator::{Accumulator, Pattern};
use super::space::{dot, lift_to_tet, tet_rule, triangle_rule, WaveSpace, NOT_FREE};
use super::{
    c64, invalid, CartesianPml, FullWaveError, FullWaveProblem, PortSupport, WaveBoundary,
    EPS0_F_PER_M, ETA0_OHM, SPEED_OF_LIGHT_M_PER_S,
};
use crate::solve::sparse_direct::ComplexEntry;
use std::sync::Arc;

pub(super) struct AssembledSystem {
    /// The volume terms. Unknowns are the fields, then one voltage per lumped port.
    pub volume: Accumulator,
    /// Boundary and port terms.
    pub entries: Vec<ComplexEntry>,
    /// One right-hand side per lumped port, driven with Norton source V_s = 2 V.
    pub columns: Vec<Vec<(f64, f64)>>,
}

/// Wavenumber and frequency constants of one solve.
#[derive(Debug, Clone, Copy)]
pub(super) struct Wave {
    pub omega: f64,
    pub k0: f64,
}

impl Wave {
    pub fn new(frequency_hz: f64) -> Result<Self, FullWaveError> {
        if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
            return Err(invalid("frequency must be positive and finite"));
        }
        let omega = 2.0 * std::f64::consts::PI * frequency_hz;
        Ok(Self {
            omega,
            k0: omega / SPEED_OF_LIGHT_M_PER_S,
        })
    }
    /// i k0 η0 = i ω μ0: scale of admittance and current terms in the μ0-scaled form.
    pub fn i_k0_eta0(&self) -> c64 {
        c64::new(0.0, self.k0 * ETA0_OHM)
    }
}

/// Coordinate stretch factors (s_x, s_y, s_z) of a PML at a point.
pub(super) fn pml_stretch(pml: &CartesianPml, k0: f64, x: [f64; 3]) -> [c64; 3] {
    std::array::from_fn(|axis| {
        let depth = (pml.inner_min_m[axis] - x[axis])
            .max(x[axis] - pml.inner_max_m[axis])
            .max(0.0);
        if depth == 0.0 {
            return c64::new(1.0, 0.0);
        }
        let t = pml.thickness_m[axis];
        let m = pml.grading_order;
        let s_max = -(m + 1.0) * pml.target_reflection.ln() / (2.0 * k0 * t);
        c64::new(1.0, -s_max * (depth / t).min(1.0).powf(m))
    })
}

/// Diagonal relative ε and ν = μ⁻¹ tensors of a tetrahedron at a point.
pub(super) fn material_tensors(
    problem: &FullWaveProblem,
    wave: Wave,
    t: usize,
    x: [f64; 3],
) -> ([c64; 3], [c64; 3]) {
    let material = problem.materials[problem.mesh.tet_material[t]];
    let eps = material.relative_permittivity
        - c64::new(
            0.0,
            material.conductivity_s_per_m / (wave.omega * EPS0_F_PER_M),
        );
    let mu = material.relative_permeability;
    match &problem.pml {
        Some(pml) => {
            let s = pml_stretch(pml, wave.k0, x);
            let lambda = [s[1] * s[2] / s[0], s[0] * s[2] / s[1], s[0] * s[1] / s[2]];
            (
                lambda.map(|l| eps * l),
                lambda.map(|l| c64::new(1.0, 0.0) / (mu * l)),
            )
        }
        None => ([eps; 3], [c64::new(1.0, 0.0) / mu; 3]),
    }
}

pub(super) fn volume_rule(order: usize) -> Vec<([f64; 4], f64)> {
    tet_rule(order + 2)
}

pub(super) fn surface_rule() -> Vec<([f64; 3], f64)> {
    triangle_rule(3)
}

/// Port constants: modelled reference impedance and the impressed density I_s L / M for
/// V_s = 2 V.
pub(super) struct PortConstants {
    pub z0_model: f64,
    pub impressed: f64,
    pub measure: f64,
    pub direction: [f64; 3],
    pub length: f64,
}

pub(super) fn port_constants(
    problem: &FullWaveProblem,
    space: &WaveSpace,
) -> Result<Vec<PortConstants>, FullWaveError> {
    problem
        .ports
        .iter()
        .map(|port| {
            let norm = dot(port.direction, port.direction).sqrt();
            if (norm - 1.0).abs() >= 1e-9
                || !positive(port.length_m)
                || !positive(port.reference_impedance_ohm)
                || !positive(port.symmetry_impedance_factor)
            {
                return Err(invalid(format!(
                    "port {} needs a unit direction and positive length, impedance and symmetry factor",
                    port.id
                )));
            }
            let measure = match &port.support {
                PortSupport::Volume(tets) => tets.iter().map(|&t| space.geometry[t].volume_m3).sum(),
                PortSupport::Surface(tris) => tris
                    .iter()
                    .map(|tri| triangle_area_normal(&problem.mesh.nodes, tri).0)
                    .sum::<f64>(),
            };
            if !positive(measure) {
                return Err(invalid(format!("port {} has an empty support", port.id)));
            }
            let z0_model = port.reference_impedance_ohm * port.symmetry_impedance_factor;
            Ok(PortConstants {
                z0_model,
                impressed: 2.0 / z0_model * port.length_m / measure,
                measure,
                direction: port.direction,
                length: port.length_m,
            })
        })
        .collect()
}

pub(super) fn triangle_area_normal(nodes: &[[f64; 3]], tri: &[usize; 3]) -> (f64, [f64; 3]) {
    let a = nodes[tri[0]];
    let e1: [f64; 3] = std::array::from_fn(|k| nodes[tri[1]][k] - a[k]);
    let e2: [f64; 3] = std::array::from_fn(|k| nodes[tri[2]][k] - a[k]);
    let n = super::space::cross(e1, e2);
    let twice = dot(n, n).sqrt();
    (0.5 * twice, n.map(|v| v / twice))
}

struct LocalSystem {
    /// Entries of the element matrices, by row block.
    entries: Vec<Vec<ComplexEntry>>,
    /// (port, row, value)
    loads: Vec<(usize, usize, c64)>,
}

fn scatter(
    space: &WaveSpace,
    t: usize,
    matrix: &[[c64; 20]; 20],
    mut out: impl FnMut(ComplexEntry),
) {
    let dofs = &space.tet_dofs[t];
    for i in 0..space.basis_count {
        let row = space.dof_row[dofs[i]];
        if row == NOT_FREE {
            continue;
        }
        for j in 0..space.basis_count {
            let column = space.dof_row[dofs[j]];
            if column == NOT_FREE || matrix[i][j] == c64::new(0.0, 0.0) {
                continue;
            }
            out(ComplexEntry {
                row,
                column,
                real: matrix[i][j].re,
                imaginary: matrix[i][j].im,
            });
        }
    }
}

pub(super) fn assemble(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    wave: Wave,
    pattern: Option<&Arc<Pattern>>,
) -> Result<AssembledSystem, FullWaveError> {
    if problem.ports.is_empty() && problem.wave_ports.is_empty() {
        return Err(invalid("a driven radiating study needs at least one port"));
    }
    let ports = port_constants(problem, space)?;
    let n_basis = space.basis_count;
    let mut volume_ports: Vec<Vec<usize>> = vec![Vec::new(); problem.mesh.tets.len()];
    for (p, port) in problem.ports.iter().enumerate() {
        if let PortSupport::Volume(tets) = &port.support {
            for &t in tets {
                volume_ports[t].push(p);
            }
        }
    }
    let rule = volume_rule(space.order);
    let k0_sq = wave.k0 * wave.k0;
    let ik = wave.i_k0_eta0();
    let mut sum = Accumulator::new(pattern);
    let blocks = sum.blocks();
    let chunk = 512;
    let ranges: Vec<(usize, usize)> = (0..problem.mesh.tets.len())
        .step_by(chunk)
        .map(|start| (start, (start + chunk).min(problem.mesh.tets.len())))
        .collect();
    let element_matrices = |&(start, end): &(usize, usize)| {
        let mut local = LocalSystem {
            entries: vec![Vec::new(); blocks.count],
            loads: Vec::new(),
        };
        for t in start..end {
            let geometry = &space.geometry[t];
            let mut matrix = [[c64::new(0.0, 0.0); 20]; 20];
            let mut port_load = [[c64::new(0.0, 0.0); 20]; 2];
            for (lambda, weight) in &rule {
                let w = weight * geometry.volume_m3;
                let x = geometry.position(lambda);
                let (eps, nu) = material_tensors(problem, wave, t, x);
                let (values, curls) = space.basis(t, lambda);
                for i in 0..n_basis {
                    let wc: [c64; 3] = std::array::from_fn(|k| nu[k] * curls[i][k] * w);
                    let wv: [c64; 3] = std::array::from_fn(|k| eps[k] * values[i][k] * (w * k0_sq));
                    for j in 0..n_basis {
                        matrix[i][j] += wc[0] * curls[j][0]
                            + wc[1] * curls[j][1]
                            + wc[2] * curls[j][2]
                            - (wv[0] * values[j][0] + wv[1] * values[j][1] + wv[2] * values[j][2]);
                    }
                }
                for (slot, &p) in volume_ports[t].iter().take(2).enumerate() {
                    let u = ports[p].direction;
                    for i in 0..n_basis {
                        port_load[slot][i] += c64::new(dot(values[i], u) * w, 0.0);
                    }
                }
            }
            scatter(space, t, &matrix, |entry| {
                local.entries[blocks.of(entry.row)].push(entry);
            });
            for (slot, &p) in volume_ports[t].iter().take(2).enumerate() {
                for i in 0..n_basis {
                    let row = space.dof_row[space.tet_dofs[t][i]];
                    if row != NOT_FREE {
                        // −i k0 η0 J_imp ∫ w·û
                        local
                            .loads
                            .push((p, row, -ik * ports[p].impressed * port_load[slot][i]));
                    }
                }
            }
        }
        local
    };
    if volume_ports.iter().any(|ports| ports.len() > 2) {
        return Err(invalid(
            "a tetrahedron belongs to more than two volume ports",
        ));
    }
    let free = space.free_count();
    let mut entries = Vec::new();
    let mut columns = vec![vec![(0.0, 0.0); free]; problem.ports.len()];
    // A few element batches per thread are alive at a time.
    for window in ranges.chunks(4 * runmat_cpu_execution::current_threads()) {
        let locals = runmat_cpu_execution::ordered_map(window, element_matrices);
        let mut batches = Vec::with_capacity(locals.len());
        for local in locals {
            batches.push(local.entries);
            for (p, row, value) in local.loads {
                columns[p][row].0 += value.re;
                columns[p][row].1 += value.im;
            }
        }
        sum.add(blocks, batches);
    }
    assemble_surfaces(problem, space, wave, &ports, &mut entries, &mut columns)?;
    append_port_resistors(&ports, ik, &mut entries, &mut columns);
    Ok(AssembledSystem {
        volume: sum,
        entries,
        columns,
    })
}

/// Couple each lumped port's reference resistor to its voltage, with one unknown
/// φ = (L/M) ∫ E·û = −V per port after the field unknowns:
///
/// rows K E + g φ = f and gᵀ E − (i k0 η0 / Z0) φ = 0, g = (i k0 η0 L / (Z0 M)) ∫ w·û.
///
/// The resistor current is then uniform over the support, like the impressed one. A block of
/// distributed conductivity would also damp the part of E that has no terminal voltage, and
/// a lossless antenna would appear to lose power.
fn append_port_resistors(
    ports: &[PortConstants],
    ik: c64,
    entries: &mut Vec<ComplexEntry>,
    columns: &mut [Vec<(f64, f64)>],
) {
    let free = columns.first().map_or(0, Vec::len);
    let mut push = |row: usize, column: usize, value: c64| {
        entries.push(ComplexEntry {
            row,
            column,
            real: value.re,
            imaginary: value.im,
        });
    };
    for (p, (port, column)) in ports.iter().zip(columns.iter_mut()).enumerate() {
        for (row, &(re, im)) in column.iter().enumerate() {
            // The load is −i k0 η0 (2 L / (Z0 M)) ∫ w·û = −2 g.
            let coupling = c64::new(-0.5 * re, -0.5 * im);
            if coupling != c64::new(0.0, 0.0) {
                push(row, free + p, coupling);
                push(free + p, row, coupling);
            }
        }
        push(free + p, free + p, -ik / port.z0_model);
        column.resize(free + ports.len(), (0.0, 0.0));
    }
}

/// Surface terms: absorbing and impedance boundaries, and sheet ports.
fn assemble_surfaces(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    wave: Wave,
    ports: &[PortConstants],
    entries: &mut Vec<ComplexEntry>,
    columns: &mut [Vec<(f64, f64)>],
) -> Result<(), FullWaveError> {
    let ik = wave.i_k0_eta0();
    let rule = surface_rule();
    let n_basis = space.basis_count;
    let mut visit = |tri: &[usize; 3],
                     admittance: Option<c64>,
                     port: Option<usize>|
     -> Result<(), FullWaveError> {
        let &(t, _) = space
            .face_tets(*tri)?
            .first()
            .ok_or_else(|| invalid("surface triangle has no tetrahedron"))?;
        let tet = problem.mesh.tets[t];
        let (area, normal) = triangle_area_normal(&problem.mesh.nodes, tri);
        let mut matrix = [[c64::new(0.0, 0.0); 20]; 20];
        let mut load = [0.0f64; 20];
        let y = admittance.map(|y| ik * y);
        for (mu, weight) in &rule {
            let w = weight * area;
            let lambda = lift_to_tet(&tet, tri, mu);
            let (values, _) = space.basis(t, &lambda);
            if let Some(y) = y {
                let tangential: Vec<[f64; 3]> = values[..n_basis]
                    .iter()
                    .map(|v| {
                        let vn = dot(*v, normal);
                        std::array::from_fn(|k| v[k] - vn * normal[k])
                    })
                    .collect();
                for i in 0..n_basis {
                    for j in 0..n_basis {
                        matrix[i][j] += y * (w * dot(tangential[i], tangential[j]));
                    }
                }
            }
            if let Some(p) = port {
                let u = ports[p].direction;
                for i in 0..n_basis {
                    load[i] += w * dot(values[i], u);
                }
            }
        }
        scatter(space, t, &matrix, |entry| entries.push(entry));
        if let Some(p) = port {
            for i in 0..n_basis {
                let row = space.dof_row[space.tet_dofs[t][i]];
                if row != NOT_FREE {
                    let value = -ik * ports[p].impressed * load[i];
                    columns[p][row].0 += value.re;
                    columns[p][row].1 += value.im;
                }
            }
        }
        Ok(())
    };
    for surface in &problem.surfaces {
        for tri in &surface.triangles {
            let admittance = match surface.boundary {
                WaveBoundary::Pec => continue,
                WaveBoundary::Absorbing => Some(absorbing_admittance(problem, space, tri)?),
                WaveBoundary::Impedance {
                    surface_impedance_ohm,
                } => {
                    if surface_impedance_ohm.re.is_nan()
                        || surface_impedance_ohm.re < 0.0
                        || surface_impedance_ohm.norm() == 0.0
                    {
                        return Err(invalid("surface impedance needs Re(Zs) >= 0 and Zs != 0"));
                    }
                    Some(c64::new(1.0, 0.0) / surface_impedance_ohm)
                }
            };
            visit(tri, admittance, None)?;
        }
    }
    for (p, port) in problem.ports.iter().enumerate() {
        if let PortSupport::Surface(tris) = &port.support {
            for tri in tris {
                visit(tri, None, Some(p))?;
            }
        }
    }
    Ok(())
}

/// 1/η of the medium adjacent to a boundary triangle, in siemens.
pub(super) fn absorbing_admittance(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    tri: &[usize; 3],
) -> Result<c64, FullWaveError> {
    let &(t, _) = space
        .face_tets(*tri)?
        .first()
        .ok_or_else(|| invalid("absorbing triangle has no tetrahedron"))?;
    let material = problem.materials[problem.mesh.tet_material[t]];
    Ok((material.relative_permittivity / material.relative_permeability).sqrt() / ETA0_OHM)
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}
