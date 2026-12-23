//! Guided modes of a port face.
//!
//! With E = (e_t + p̂ e_z) exp(−γz) and u = γ e_t, the transverse–longitudinal form (Lee,
//! Sun and Cendes, IEEE T-MTT 39(8), 1991; Jin §8.4) is the complex-symmetric pencil
//! A x = γ² B x, x = (u, e_z):
//!
//! A_tt = ∫ ν (∇×w)(∇×u) − k0² ε w·u,          A_tz = A_zz = 0,
//! B_tt = ∫ ν w·u,   B_tz = ∫ ν w·∇e_z,   B_zz = ∫ ν ∇w_z·∇e_z − k0² ε w_z e_z.
//!
//! Every pure-e_z vector has γ² = 0. Those vectors carry no transverse field and are
//! discarded. Shift-and-invert just beyond the largest possible phase constant finds the
//! modes in order of decreasing β².
use super::super::assemble::{material_tensors, Wave};
use super::super::space::{dot, triangle_rule, WaveSpace, NOT_FREE};
use super::super::{c64, invalid, FullWaveError, FullWaveProblem, WaveModeReport, MU0_H_PER_M};
use super::face::FaceSpace;
use super::impedance::{fix_polarity, impedance_of};
use super::operator::{Mode, PortModes};
use super::WavePort;
use crate::solve::sparse_direct::{ComplexEntry, ComplexFactorization};
use runmat_sparse_solvers::dense::general_eigen;
use runmat_sparse_solvers::direct::DirectWorkspacePolicy;
use runmat_sparse_solvers::{CsrMatrix, TripletBuilder};

const ZERO: c64 = c64::new(0.0, 0.0);
/// Accepted ‖A x − γ² B x‖ / (‖A x‖ + |γ²| ‖B x‖).
const MODE_RESIDUAL: f64 = 1e-8;
/// |γ²| below this fraction of k0² ε_max is a pure-e_z vector or a mode exactly at cutoff.
const CUTOFF_FRACTION: f64 = 1e-7;

struct Pencil {
    a: CsrMatrix<c64>,
    b: CsrMatrix<c64>,
    a_entries: Vec<ComplexEntry>,
    b_entries: Vec<ComplexEntry>,
    /// Rows of B for the trace functions on lossy walls (row = index into `wall_rows`).
    wall_entries: Vec<ComplexEntry>,
    dimension: usize,
    /// Largest Re(ε_r μ_r) on the face.
    index_squared: f64,
}

pub(crate) fn solve_port_modes(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    wave: Wave,
    port: &WavePort,
) -> Result<PortModes, FullWaveError> {
    let face = FaceSpace::build(problem, space, &port.id, &port.triangles)?;
    let pencil = assemble_pencil(problem, space, &face, wave, &port.id)?;
    let limit = wave.k0 * wave.k0 * pencil.index_squared;
    // One mode more than requested, to see whether a propagating mode is left out.
    let mut found = nearest_modes(&pencil, limit, face.trace_rows.len(), port.mode_count + 1)?;
    let next = (found.len() > port.mode_count).then(|| found[port.mode_count].0);
    found.truncate(port.mode_count);
    if found.len() < port.mode_count {
        return Err(FullWaveError::Solve(format!(
            "wave port {}: found {} of {} modes; refine the port mesh or keep fewer modes",
            port.id,
            found.len(),
            port.mode_count
        )));
    }
    if next.is_some_and(|gamma_squared| gamma_squared.re < -CUTOFF_FRACTION * limit) {
        return Err(invalid(format!(
            "wave port {}: mode {} also propagates; raise mode_count so that every propagating mode is kept",
            port.id,
            port.mode_count + 1
        )));
    }
    orthogonalize_degenerate(&pencil, &mut found);
    let trace = face.trace_rows.len();
    let mut modes = Vec::with_capacity(found.len());
    for (index, (gamma_squared, x)) in found.into_iter().enumerate() {
        let gamma = outgoing_root(gamma_squared);
        // ℓ(w) = (1/iωμ0) (B_tt u + B_tz e_z).
        let mut bx = vec![ZERO; pencil.dimension];
        pencil.b.as_ref().spmv(&x, &mut bx);
        let scale = c64::new(0.0, wave.omega * MU0_H_PER_M).inv();
        let mut on_walls = vec![ZERO; face.wall_rows.len()];
        for e in &pencil.wall_entries {
            on_walls[e.row] += c64::new(e.real, e.imaginary) * x[e.column];
        }
        let mut functional: Vec<c64> = bx[..trace]
            .iter()
            .chain(&on_walls)
            .map(|v| *v * scale)
            .collect();
        let mut transverse: Vec<c64> = x[..trace].iter().map(|v| *v / gamma).collect();
        transverse.resize(functional.len(), ZERO);
        let mut longitudinal = x[trace..].to_vec();
        let power: c64 = functional.iter().zip(&transverse).map(|(l, e)| l * e).sum();
        if power.norm() == 0.0 || !power.re.is_finite() || !power.im.is_finite() {
            return Err(FullWaveError::Solve(format!(
                "wave port {}: mode {} carries no power (at cutoff)",
                port.id,
                index + 1
            )));
        }
        let normalize = power.sqrt().inv();
        for value in functional
            .iter_mut()
            .chain(&mut transverse)
            .chain(&mut longitudinal)
        {
            *value *= normalize;
        }
        modes.push(Mode {
            gamma,
            functional,
            transverse,
            longitudinal,
            impedance: None,
        });
    }
    for mode in &mut modes {
        fix_polarity(problem, space, &face, wave, port, mode)?;
        mode.impedance = impedance_of(problem, space, &face, wave, port, mode)?;
    }
    let reports = modes
        .iter()
        .enumerate()
        .map(|(index, mode)| WaveModeReport {
            port_id: port.id.clone(),
            mode: index + 1,
            propagation_per_m: mode.gamma,
            effective_permittivity: -(mode.gamma / wave.k0) * (mode.gamma / wave.k0),
            impedance_ohm: mode.impedance,
        })
        .collect();
    Ok(PortModes {
        rows: [face.trace_rows, face.wall_rows].concat(),
        modes,
        reports,
    })
}

/// γ of the wave that travels or decays into the structure.
fn outgoing_root(gamma_squared: c64) -> c64 {
    let root = gamma_squared.sqrt();
    // Rounding can put a lossless propagating mode on either side of the branch cut.
    if root.im < 0.0 && root.re < 1e-6 * root.im.abs() {
        -root
    } else {
        root
    }
}

fn assemble_pencil(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    face: &FaceSpace,
    wave: Wave,
    id: &str,
) -> Result<Pencil, FullWaveError> {
    let trace = face.trace_rows.len();
    let dimension = trace + face.nodal_count;
    let rule = triangle_rule(4);
    let k0_sq = wave.k0 * wave.k0;
    let mut a_entries = Vec::new();
    let mut b_entries = Vec::new();
    let mut wall_entries = Vec::new();
    let mut index_squared = 0.0_f64;
    for triangle in &face.triangles {
        let center: [f64; 3] = std::array::from_fn(|k| {
            triangle
                .nodes
                .iter()
                .map(|&n| problem.mesh.nodes[n][k])
                .sum::<f64>()
                / 3.0
        });
        let (eps, nu) = material_tensors(problem, wave, triangle.tet, center);
        if eps[0] != eps[1] || eps[1] != eps[2] {
            return Err(FullWaveError::Unsupported(format!(
                "wave port {id} reaches into the PML; end the port face at the air box"
            )));
        }
        let (eps, nu) = (eps[0], nu[0]);
        index_squared = index_squared.max((eps / nu).re);
        let n_trace = triangle.trace.len();
        let n = n_trace + triangle.nodal.len();
        let mut a = [[ZERO; 14]; 14];
        let mut b = [[ZERO; 14]; 14];
        for (mu, weight) in &rule {
            let w = weight * triangle.area_m2;
            let basis = face.basis(space, triangle, mu);
            for i in 0..n {
                for j in 0..n {
                    match (i < n_trace, j < n_trace) {
                        (true, true) => {
                            let mass = dot(basis.trace[i], basis.trace[j]) * w;
                            a[i][j] += nu * (basis.trace_curl[i] * basis.trace_curl[j] * w)
                                - eps * (k0_sq * mass);
                            b[i][j] += nu * mass;
                        }
                        (true, false) => {
                            b[i][j] +=
                                nu * (w * dot(basis.trace[i], basis.nodal_gradient[j - n_trace]));
                        }
                        (false, true) => {
                            b[i][j] +=
                                nu * (w * dot(basis.trace[j], basis.nodal_gradient[i - n_trace]));
                        }
                        (false, false) => {
                            let (p, q) = (i - n_trace, j - n_trace);
                            b[i][j] += nu
                                * (w * dot(basis.nodal_gradient[p], basis.nodal_gradient[q]))
                                - eps * (k0_sq * w * basis.nodal[p] * basis.nodal[q]);
                        }
                    }
                }
            }
        }
        let index = |i: usize| {
            if i < n_trace {
                triangle.trace[i].1
            } else {
                match triangle.nodal[i - n_trace] {
                    NOT_FREE => NOT_FREE,
                    nodal => trace + nodal,
                }
            }
        };
        for (i, &row) in triangle.wall.iter().enumerate() {
            for j in (0..n).filter(|_| row != NOT_FREE) {
                if index(j) != NOT_FREE && b[i][j] != ZERO {
                    wall_entries.push(ComplexEntry {
                        row,
                        column: index(j),
                        real: b[i][j].re,
                        imaginary: b[i][j].im,
                    });
                }
            }
        }
        for i in 0..n {
            for j in 0..n {
                let (row, column) = (index(i), index(j));
                if row == NOT_FREE || column == NOT_FREE {
                    continue;
                }
                for (value, entries) in [(a[i][j], &mut a_entries), (b[i][j], &mut b_entries)] {
                    if value != ZERO {
                        entries.push(ComplexEntry {
                            row,
                            column,
                            real: value.re,
                            imaginary: value.im,
                        });
                    }
                }
            }
        }
    }
    let build = |entries: &[ComplexEntry]| {
        let mut builder = TripletBuilder::<c64>::with_capacity(dimension, dimension, entries.len());
        for e in entries {
            builder.push(e.row, e.column, c64::new(e.real, e.imaginary));
        }
        builder.build()
    };
    if index_squared <= 0.0 {
        return Err(FullWaveError::Unsupported(format!(
            "wave port {id} has no medium with a positive refractive index"
        )));
    }
    Ok(Pencil {
        a: build(&a_entries),
        b: build(&b_entries),
        a_entries,
        b_entries,
        wall_entries,
        dimension,
        index_squared,
    })
}

fn norm(v: &[c64]) -> f64 {
    v.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
}

/// Up to `wanted` modes with the smallest Re γ², by a two-vector block Krylov iteration
/// on (A − σB)⁻¹ B. The block start separates pairs of degenerate modes.
fn nearest_modes(
    pencil: &Pencil,
    limit: f64,
    trace: usize,
    wanted: usize,
) -> Result<Vec<(c64, Vec<c64>)>, FullWaveError> {
    let n = pencil.dimension;
    // β² cannot exceed k0² ε_max μ_max, and a TEM mode reaches it, so the shift lies beyond.
    let shift = -1.05 * limit;
    let mut shifted = pencil.a_entries.clone();
    shifted.extend(pencil.b_entries.iter().map(|e| ComplexEntry {
        real: -shift * e.real,
        imaginary: -shift * e.imaginary,
        ..*e
    }));
    let failed = |error: crate::solve::sparse_direct::SparseDirectError| {
        FullWaveError::Solve(format!("wave-port mode solve: {error}"))
    };
    let factor = ComplexFactorization::new(n, &shifted, DirectWorkspacePolicy::BackendManaged)
        .map_err(failed)?;
    let apply = |x: &[c64]| {
        let mut bx = vec![ZERO; n];
        pencil.b.as_ref().spmv(x, &mut bx);
        factor.solve(&bx).map_err(failed)
    };
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let mut basis: Vec<Vec<c64>> = Vec::new();
    for _ in 0..2.min(n) {
        let start: Vec<c64> = (0..n).map(|_| c64::new(random(), 0.0)).collect();
        let start = apply(&start)?;
        extend_basis(&mut basis, start);
    }
    let mut projected: Vec<Vec<c64>> = Vec::new(); // columns of V* Op V
    let mut target = (6 * wanted + 24).min(n);
    loop {
        while projected.len() < target && projected.len() < basis.len() {
            let image = apply(&basis[projected.len()])?;
            projected.push(extend_basis(&mut basis, image));
        }
        let m = projected.len();
        let mut h = vec![ZERO; m * m];
        for (j, column) in projected.iter().enumerate() {
            for (i, value) in column.iter().enumerate().take(m) {
                h[j * m + i] = *value;
            }
        }
        let (values, vectors) =
            general_eigen(&h, m).map_err(|error| FullWaveError::Solve(error.to_string()))?;
        let mut candidates: Vec<(c64, usize)> = values
            .iter()
            .enumerate()
            .filter(|(_, theta)| theta.norm() > 0.0)
            .map(|(k, theta)| (theta.inv() + shift, k))
            .filter(|(gamma_squared, _)| gamma_squared.norm() > CUTOFF_FRACTION * limit)
            .collect();
        candidates.sort_by(|a, b| a.0.re.total_cmp(&b.0.re));
        let exhausted = m >= n || m >= basis.len();
        let mut modes = Vec::new();
        let mut settled = true;
        for &(gamma_squared, k) in &candidates {
            if modes.len() == wanted {
                break;
            }
            let mut x = vec![ZERO; n];
            for (v, y) in basis.iter().zip(&vectors[k * m..(k + 1) * m]) {
                for (x, v) in x.iter_mut().zip(v) {
                    *x += y * v;
                }
            }
            if norm(&x[..trace]) < 1e-9 * norm(&x) {
                continue;
            }
            let defect = residual(pencil, gamma_squared, &x);
            if defect.is_nan() || defect > MODE_RESIDUAL {
                // Modes come in order of distance from the shift, so an unconverged one
                // means the subspace is still too small.
                settled = false;
                break;
            }
            modes.push((gamma_squared, x));
        }
        if modes.len() == wanted || (settled && exhausted) {
            return Ok(modes);
        }
        if exhausted || target >= 600.min(n) {
            return Ok(modes);
        }
        target = (2 * target).min(n);
    }
}

fn residual(pencil: &Pencil, gamma_squared: c64, x: &[c64]) -> f64 {
    let mut ax = vec![ZERO; x.len()];
    let mut bx = vec![ZERO; x.len()];
    pencil.a.as_ref().spmv(x, &mut ax);
    pencil.b.as_ref().spmv(x, &mut bx);
    let defect: Vec<c64> = ax
        .iter()
        .zip(&bx)
        .map(|(a, b)| a - gamma_squared * b)
        .collect();
    norm(&defect) / (norm(&ax) + gamma_squared.norm() * norm(&bx))
}

/// Orthogonalize `vector` against the basis twice and append it if anything is left.
/// Returns its coefficients, including the new vector's.
fn extend_basis(basis: &mut Vec<Vec<c64>>, mut vector: Vec<c64>) -> Vec<c64> {
    let before = norm(&vector);
    let mut coefficients = vec![ZERO; basis.len()];
    for _ in 0..2 {
        for (v, total) in basis.iter().zip(&mut coefficients) {
            let c: c64 = v.iter().zip(&vector).map(|(a, b)| a.conj() * b).sum();
            for (x, v) in vector.iter_mut().zip(v) {
                *x -= c * v;
            }
            *total += c;
        }
    }
    let left = norm(&vector);
    if left > 1e-13 * before && before > 0.0 {
        coefficients.push(c64::new(left, 0.0));
        basis.push(vector.into_iter().map(|v| v / left).collect());
    }
    coefficients
}

/// Modes with distinct γ² are orthogonal in the bilinear form of A; equal ones are made so.
fn orthogonalize_degenerate(pencil: &Pencil, modes: &mut [(c64, Vec<c64>)]) {
    let form = |x: &[c64], y: &[c64]| -> c64 {
        let mut ay = vec![ZERO; y.len()];
        pencil.a.as_ref().spmv(y, &mut ay);
        x.iter().zip(&ay).map(|(a, b)| a * b).sum()
    };
    for i in 1..modes.len() {
        let (done, rest) = modes.split_at_mut(i);
        let (gamma_squared, x) = &mut rest[0];
        for (other, y) in done {
            if (*gamma_squared - *other).norm() < 1e-6 * gamma_squared.norm() {
                let c = form(y, x) / form(y, y);
                for (x, y) in x.iter_mut().zip(y.iter()) {
                    *x -= c * y;
                }
            }
        }
    }
}
