//! Line integrals of a mode on the port face: voltage, current, impedance and sign.
use super::super::assemble::Wave;
use super::super::space::{cross, dot, WaveSpace, NOT_FREE};
use super::super::{c64, invalid, FullWaveError, FullWaveProblem, MU0_H_PER_M};
use super::face::FaceSpace;
use super::operator::Mode;
use super::{WaveImpedance, WavePort};

const ZERO: c64 = c64::new(0.0, 0.0);

/// Transverse E and H of a mode that travels into the structure.
fn transverse_fields(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    face: &FaceSpace,
    wave: Wave,
    mode: &Mode,
    triangle: usize,
    mu: &[f64; 3],
) -> ([c64; 3], [c64; 3]) {
    let t = &face.triangles[triangle];
    let basis = face.basis(space, t, mu);
    let (mut e, mut gradient) = ([ZERO; 3], [ZERO; 3]);
    for (slot, &(_, unknown)) in t.trace.iter().enumerate() {
        if unknown != NOT_FREE {
            for k in 0..3 {
                e[k] += mode.transverse[unknown] * basis.trace[slot][k];
            }
        }
    }
    for (slot, &unknown) in t.nodal.iter().enumerate() {
        if unknown != NOT_FREE {
            for k in 0..3 {
                gradient[k] += mode.longitudinal[unknown] * basis.nodal_gradient[slot][k];
            }
        }
    }
    // H_t = (1/iωμ) p̂ × (∇e_z + γ e_t).
    let mu_r = problem.materials[problem.mesh.tet_material[t.tet]].relative_permeability;
    let scale = (c64::new(0.0, wave.omega * MU0_H_PER_M) * mu_r).inv();
    let g: [c64; 3] = std::array::from_fn(|k| scale * (gradient[k] + mode.gamma * e[k]));
    let p = face.inward;
    let re = cross(p, g.map(|v| v.re));
    let im = cross(p, g.map(|v| v.im));
    (e, std::array::from_fn(|k| c64::new(re[k], im[k])))
}

/// ∫ F·dl over a straight segment in the port plane, F = E or H (transverse). The segment
/// is cut at every triangle edge, so each piece is a polynomial and Gauss points are exact.
#[allow(clippy::too_many_arguments)]
fn segment_integral(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    face: &FaceSpace,
    wave: Wave,
    mode: &Mode,
    from: [f64; 3],
    to: [f64; 3],
    magnetic: bool,
) -> Result<c64, FullWaveError> {
    let step: [f64; 3] = std::array::from_fn(|k| to[k] - from[k]);
    let barycentric = |triangle: usize, x: [f64; 3]| -> [f64; 3] {
        let t = &face.triangles[triangle];
        std::array::from_fn(|i| {
            // λ_i = ∇λ_i · (x − x_j) for any corner j ≠ i.
            let base = problem.mesh.nodes[t.nodes[(i + 1) % 3]];
            dot(t.gradients[i], std::array::from_fn(|k| x[k] - base[k]))
        })
    };
    let at = |s: f64| -> [f64; 3] { std::array::from_fn(|k| from[k] + s * step[k]) };
    let mut cuts = vec![0.0, 1.0];
    for triangle in 0..face.triangles.len() {
        let (a, b) = (barycentric(triangle, from), barycentric(triangle, to));
        for i in 0..3 {
            let change = b[i] - a[i];
            if change.abs() > 1e-12 {
                let s = -a[i] / change;
                if s > 0.0 && s < 1.0 {
                    cuts.push(s);
                }
            }
        }
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    let mut total = ZERO;
    for pair in cuts.windows(2) {
        let (start, width) = (pair[0], pair[1] - pair[0]);
        let middle = at(start + 0.5 * width);
        let triangle = (0..face.triangles.len())
            .find(|&t| barycentric(t, middle).iter().all(|&l| l > -1e-7))
            .ok_or_else(|| invalid("the impedance path of a wave port leaves the port face"))?;
        for (offset, weight) in [
            (-0.774_596_669_241_483_4, 5.0 / 18.0),
            (0.0, 8.0 / 18.0),
            (0.774_596_669_241_483_4, 5.0 / 18.0),
        ] {
            let mu = barycentric(triangle, at(start + 0.5 * width * (1.0 + offset)));
            let (e, h) = transverse_fields(problem, space, face, wave, mode, triangle, &mu);
            let f = if magnetic { h } else { e };
            total += (f[0] * step[0] + f[1] * step[1] + f[2] * step[2]) * (weight * width);
        }
    }
    Ok(total)
}

/// Voltage −∫ E·dl, or the loop current, along the port's impedance path.
fn terminal_quantity(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    face: &FaceSpace,
    wave: Wave,
    port: &WavePort,
    mode: &Mode,
) -> Result<Option<c64>, FullWaveError> {
    let Some(definition) = &port.impedance else {
        return Ok(None);
    };
    let (points, closed) = match definition {
        WaveImpedance::PowerVoltage(points) => (points, false),
        WaveImpedance::PowerCurrent(points) => (points, true),
    };
    if points.len() < if closed { 3 } else { 2 } {
        return Err(invalid(format!(
            "wave port {}: a voltage path needs two points and a current loop three",
            port.id
        )));
    }
    let mut total = ZERO;
    let mut legs: Vec<_> = points.windows(2).map(|p| (p[0], p[1])).collect();
    if closed {
        legs.push((points[points.len() - 1], points[0]));
    }
    for (from, to) in legs {
        total += segment_integral(problem, space, face, wave, mode, from, to, closed)?;
    }
    if closed {
        // Orient the loop counterclockwise about the inward normal.
        let mut area = [0.0; 3];
        for i in 1..points.len() - 1 {
            let a = std::array::from_fn(|k| points[i][k] - points[0][k]);
            let b = std::array::from_fn(|k| points[i + 1][k] - points[0][k]);
            let part = cross(a, b);
            for k in 0..3 {
                area[k] += part[k];
            }
        }
        Ok(Some(total * dot(area, face.inward).signum()))
    } else {
        Ok(Some(-total))
    }
}

/// An eigenvector's sign is arbitrary, and S21 inherits it. Fix it so that the voltage or
/// current of the impedance definition is positive. Without a definition, the largest
/// Cartesian component of ∫ e_t dS is made positive, or the largest unknown when the
/// integral vanishes by symmetry.
pub(super) fn fix_polarity(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    face: &FaceSpace,
    wave: Wave,
    port: &WavePort,
    mode: &mut Mode,
) -> Result<(), FullWaveError> {
    let reference = match terminal_quantity(problem, space, face, wave, port, mode)? {
        Some(value) if value.norm() > 0.0 => value,
        _ => {
            let mut mean = [ZERO; 3];
            let mut magnitude = 0.0;
            for (index, t) in face.triangles.iter().enumerate() {
                for (mu, weight) in &super::super::space::triangle_rule(2) {
                    let (e, _) = transverse_fields(problem, space, face, wave, mode, index, mu);
                    for k in 0..3 {
                        mean[k] += e[k] * (weight * t.area_m2);
                        magnitude += e[k].norm() * weight * t.area_m2;
                    }
                }
            }
            let largest = |values: &[c64]| {
                values.iter().copied().fold(ZERO, |m, v| {
                    if v.norm() > m.norm() * (1.0 + 1e-6) {
                        v
                    } else {
                        m
                    }
                })
            };
            let mean = largest(&mean);
            if mean.norm() > 1e-3 * magnitude {
                mean
            } else {
                largest(&mode.transverse)
            }
        }
    };
    if reference.re < 0.0 {
        for value in mode
            .functional
            .iter_mut()
            .chain(&mut mode.transverse)
            .chain(&mut mode.longitudinal)
        {
            *value = -*value;
        }
    }
    Ok(())
}

/// Full-port impedance of a mode with unit reciprocity power, by the port's definition.
pub(super) fn impedance_of(
    problem: &FullWaveProblem,
    space: &WaveSpace,
    face: &FaceSpace,
    wave: Wave,
    port: &WavePort,
    mode: &Mode,
) -> Result<Option<c64>, FullWaveError> {
    let Some(value) = terminal_quantity(problem, space, face, wave, port, mode)? else {
        return Ok(None);
    };
    let modelled = match port.impedance {
        Some(WaveImpedance::PowerVoltage(_)) => value * value,
        _ => (value * value).inv(),
    };
    Ok(Some(modelled / port.symmetry_impedance_factor))
}
