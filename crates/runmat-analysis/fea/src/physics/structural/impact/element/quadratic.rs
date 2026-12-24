//! Ten-node tetrahedron, four integration points, total deformation gradient.
//!
//! Node order: corners 0 to 3, then the midsides of edges 01, 12, 20, 03, 13 and 23. The same
//! interpolation maps geometry and displacement, so curved elements are exact in this rule.
use super::super::material::{
    elastic_deviator, isochoric_energy, mean_stress, plastic_deviator, volumetric_energy,
    ImpactMaterial, PlasticState,
};
use super::super::tensor::{
    add_outer, full, invert, largest_eigenvalue, largest_eigenvalue_bound, multiply,
    multiply_transposed, outer_gram, push_forward, Mat3, Sym3,
};
use super::{
    bulk_viscosity, green_lagrange, point_pressure_share, ElementCondition, ElementOutcome,
    ElementRecovery,
};

pub(in super::super) const NODES: usize = 10;
pub(in super::super) const POINTS: usize = 4;

/// Share of the element mass at a corner and at a midside node: the diagonal of the consistent
/// mass matrix scaled to the element mass (Hinton, Rock and Zienkiewicz 1976).
pub(in super::super) const CORNER_MASS: f64 = 1.0 / 36.0;
pub(in super::super) const MIDSIDE_MASS: f64 = 4.0 / 27.0;

const EDGES: [[usize; 2]; 6] = runmat_meshing_core::TETRAHEDRON_MIDSIDE_EDGE_CORNERS;
const NEAR: f64 = 0.585_410_196_624_968_5;
const FAR: f64 = 0.138_196_601_125_010_5;
const WEIGHT: f64 = 1.0 / 24.0;

/// Shape gradients in the reference coordinates at each integration point.
const GRADIENTS: [[[f64; 3]; NODES]; POINTS] = reference_gradients();

const fn reference_gradients() -> [[[f64; 3]; NODES]; POINTS] {
    let corner = [
        [-1.0, -1.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let mut out = [[[0.0; 3]; NODES]; POINTS];
    let mut point = 0;
    while point < POINTS {
        let mut l = [FAR; 4];
        l[point] = NEAR;
        let mut axis = 0;
        while axis < 3 {
            let mut node = 0;
            while node < 4 {
                out[point][node][axis] = (4.0 * l[node] - 1.0) * corner[node][axis];
                node += 1;
            }
            let mut edge = 0;
            while edge < 6 {
                let [a, b] = EDGES[edge];
                out[point][4 + edge][axis] =
                    4.0 * (l[a] * corner[b][axis] + l[b] * corner[a][axis]);
                edge += 1;
            }
            axis += 1;
        }
        point += 1;
    }
    out
}

/// Reference geometry of one element.
#[derive(Debug, Clone, Copy)]
pub(in super::super) struct Reference {
    inverse: [Mat3; POINTS],
    weight: [f64; POINTS],
}

#[inline(always)]
fn map(coordinates: &[[f64; 3]; NODES], point: usize) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for (x, g) in coordinates.iter().zip(&GRADIENTS[point]) {
        add_outer(&mut out, x, g);
    }
    out
}

impl Reference {
    /// `None` when an integration point has no positive volume.
    pub fn new(coordinates: &[[f64; 3]; NODES]) -> Option<Self> {
        let mut out = Self {
            inverse: [[[0.0; 3]; 3]; POINTS],
            weight: [0.0; POINTS],
        };
        for point in 0..POINTS {
            let (inverse, determinant) = invert(&map(coordinates, point));
            if !(determinant.is_finite() && determinant > 0.0) {
                return None;
            }
            out.inverse[point] = inverse;
            out.weight[point] = WEIGHT * determinant;
        }
        Some(out)
    }

    pub fn volume(&self) -> f64 {
        self.weight.iter().sum()
    }
}

/// Nodal share of an element mass.
pub(in super::super) fn nodal_masses(mass: f64) -> [f64; NODES] {
    let mut out = [mass * MIDSIDE_MASS; NODES];
    out[..4].fill(mass * CORNER_MASS);
    out
}

/// Largest natural frequency on the current shape with the element's own mass.
pub(in super::super) fn frequency(
    coordinates: &[[f64; 3]; NODES],
    mass: f64,
    material: &ImpactMaterial,
) -> f64 {
    let mut gradients = [[[0.0; 3]; NODES]; POINTS];
    let mut weights = [0.0; POINTS];
    for point in 0..POINTS {
        let (inverse, determinant) = invert(&map(coordinates, point));
        weights[point] = WEIGHT * determinant;
        for (out, g) in gradients[point].iter_mut().zip(&GRADIENTS[point]) {
            *out = std::array::from_fn(|axis| {
                g[0] * inverse[0][axis] + g[1] * inverse[1][axis] + g[2] * inverse[2][axis]
            });
        }
    }
    super::largest_frequency(
        &gradients,
        &weights,
        &nodal_masses(mass),
        material.bulk - 2.0 / 3.0 * material.shear,
        material.shear,
    )
}

struct Kinematics {
    deformation: [Mat3; POINTS],
    inverse: [Mat3; POINTS],
    ratio: [f64; POINTS],
    mean_ratio: f64,
    least_ratio: f64,
}

#[inline(always)]
fn kinematics(coordinates: &[[f64; 3]; NODES], reference: &Reference) -> Kinematics {
    let mut out = Kinematics {
        deformation: [[[0.0; 3]; 3]; POINTS],
        inverse: [[[0.0; 3]; 3]; POINTS],
        ratio: [0.0; POINTS],
        mean_ratio: 0.0,
        least_ratio: f64::INFINITY,
    };
    let mut volume = 0.0;
    for point in 0..POINTS {
        let f = multiply(&map(coordinates, point), &reference.inverse[point]);
        let (inverse, ratio) = invert(&f);
        out.deformation[point] = f;
        out.inverse[point] = inverse;
        out.ratio[point] = ratio;
        out.mean_ratio += reference.weight[point] * ratio;
        out.least_ratio = out.least_ratio.min(ratio);
        volume += reference.weight[point];
    }
    out.mean_ratio /= volume;
    out
}

/// Internal force of one element: `force` receives the resisting force, which the caller
/// subtracts from the external force. Advances the plastic states and the volume history.
#[inline]
pub(in super::super) fn internal_force(
    coordinates: &[[f64; 3]; NODES],
    velocities: impl FnOnce() -> [[f64; 3]; NODES],
    reference: &Reference,
    condition: ElementCondition<&mut [PlasticState]>,
    dt: f64,
    force: &mut [[f64; 3]; NODES],
) -> ElementOutcome {
    let ElementCondition {
        material,
        plastic: states,
        history,
    } = condition;
    *force = [[0.0; 3]; NODES];
    let motion = kinematics(coordinates, reference);
    let mut outcome = ElementOutcome {
        viscous_work: 0.0,
        damping_ratio: 0.0,
        stretch: 0.0,
        least_volume_ratio: motion.least_ratio,
    };
    if motion.least_ratio.is_nan() || motion.least_ratio <= 0.0 {
        return outcome;
    }
    let share = match material.flow {
        Some(_) => point_pressure_share(material.yield_strain(), states),
        None => 1.0,
    };
    let volume = reference.volume();
    if share < history.point_share {
        // Point volumes store more than their mean does; a falling share gives that up.
        let point: f64 = (0..POINTS)
            .map(|p| reference.weight[p] * volumetric_energy(material.bulk, motion.ratio[p]))
            .sum();
        let mean = volume * volumetric_energy(material.bulk, motion.mean_ratio);
        outcome.viscous_work += (history.point_share - share) * (point - mean);
        history.point_share = share;
    }
    let mean_part = (1.0 - share) * mean_stress(material.bulk, motion.mean_ratio);
    let (viscous, damping) = bulk_viscosity(material, history, motion.mean_ratio, dt);
    outcome.damping_ratio = damping;
    outcome.viscous_work += viscous * volume * (motion.mean_ratio - history.volume_ratio);
    history.volume_ratio = motion.mean_ratio;
    let element_pressure = mean_part + viscous;

    let damped = material.stiffness_damping > 0.0 && dt > 0.0;
    let velocities = if damped {
        outcome.damping_ratio += 0.5 * material.stiffness_damping * history.frequency;
        velocities()
    } else {
        [[0.0; 3]; NODES]
    };

    for point in 0..POINTS {
        let (f, inverse, ratio) = (
            &motion.deformation[point],
            &motion.inverse[point],
            motion.ratio[point],
        );
        let mut stress: Sym3 = match &material.flow {
            Some(flow) => plastic_deviator(
                material.shear,
                flow,
                &mut states[point],
                f,
                inverse,
                ratio,
                dt,
            ),
            None => {
                let root = ratio.cbrt();
                elastic_deviator(material.shear, (root * root).recip(), &outer_gram(f))
            }
        };
        let spherical = ratio * (share * mean_stress(material.bulk, ratio) + element_pressure);
        stress[0] += spherical;
        stress[1] += spherical;
        stress[2] += spherical;
        let weight = reference.weight[point];
        if damped {
            let (extra, power) = damping_stress(
                &multiply(&map(&velocities, point), &reference.inverse[point]),
                inverse,
                material,
                ratio,
            );
            for (value, extra) in stress.iter_mut().zip(extra) {
                *value += extra;
            }
            outcome.viscous_work += weight * power * dt;
        }
        outcome.stretch = outcome
            .stretch
            .max(largest_eigenvalue_bound(&outer_gram(inverse)));
        // tau F^-T Jinv^T, applied to the reference gradients.
        let pull = multiply(&reference.inverse[point], inverse);
        let q =
            multiply_transposed(&full(&stress), &pull).map(|row| row.map(|entry| weight * entry));
        for (out, g) in force.iter_mut().zip(&GRADIENTS[point]) {
            for i in 0..3 {
                out[i] += q[i][0] * g[0] + q[i][1] * g[1] + q[i][2] * g[2];
            }
        }
    }
    outcome
}

/// Largest squared inverse stretch over the points.
pub(in super::super) fn squared_inverse_stretch(
    coordinates: &[[f64; 3]; NODES],
    reference: &Reference,
) -> f64 {
    kinematics(coordinates, reference)
        .inverse
        .iter()
        .map(|inverse| largest_eigenvalue(&outer_gram(inverse)))
        .fold(0.0, f64::max)
}

/// Kirchhoff stress of stiffness-proportional damping and its power per reference volume.
#[inline]
pub(in super::super) fn damping_stress(
    material_velocity_gradient: &Mat3,
    inverse: &Mat3,
    material: &ImpactMaterial,
    ratio: f64,
) -> (Sym3, f64) {
    let l = multiply(material_velocity_gradient, inverse);
    let rate = [
        l[0][0],
        l[1][1],
        l[2][2],
        0.5 * (l[1][2] + l[2][1]),
        0.5 * (l[0][2] + l[2][0]),
        0.5 * (l[0][1] + l[1][0]),
    ];
    let dilation = rate[0] + rate[1] + rate[2];
    let scale = material.stiffness_damping * ratio;
    let volumetric = scale * (material.bulk - 2.0 / 3.0 * material.shear) * dilation;
    let mut stress = rate.map(|value| 2.0 * scale * material.shear * value);
    for value in &mut stress[..3] {
        *value += volumetric;
    }
    let power = stress[0] * rate[0]
        + stress[1] * rate[1]
        + stress[2] * rate[2]
        + 2.0 * (stress[3] * rate[3] + stress[4] * rate[4] + stress[5] * rate[5]);
    (stress, power)
}

/// Element-mean results on the current shape.
pub(in super::super) fn recover(
    coordinates: &[[f64; 3]; NODES],
    reference: &Reference,
    material: &ImpactMaterial,
    states: &[PlasticState],
) -> ElementRecovery {
    let motion = kinematics(coordinates, reference);
    let share = match material.flow {
        Some(_) => point_pressure_share(material.yield_strain(), states),
        None => 1.0,
    };
    let volume = reference.volume();
    let current = volume * motion.mean_ratio;
    let mut out = ElementRecovery {
        elastic_energy: (1.0 - share)
            * volume
            * volumetric_energy(material.bulk, motion.mean_ratio),
        ..Default::default()
    };
    let mean_part = (1.0 - share) * mean_stress(material.bulk, motion.mean_ratio);
    for point in 0..POINTS {
        let f = &motion.deformation[point];
        let ratio = motion.ratio[point];
        let weight = reference.weight[point];
        let mut b = match states.get(point) {
            Some(state) if material.flow.is_some() => push_forward(f, &state.inverse_metric),
            _ => outer_gram(f),
        };
        let root = ratio.cbrt();
        let isochoric = (root * root).recip();
        for value in &mut b {
            *value *= isochoric;
        }
        let mut stress = elastic_deviator(material.shear, 1.0, &b);
        let spherical = ratio * (share * mean_stress(material.bulk, ratio) + mean_part);
        for value in &mut stress[..3] {
            *value += spherical;
        }
        let strain = green_lagrange(f);
        for component in 0..6 {
            out.stress[component] += weight / current * stress[component];
            out.strain[component] += weight / volume * strain[component];
        }
        out.elastic_energy += weight
            * (isochoric_energy(material.shear, &b)
                + share * volumetric_energy(material.bulk, ratio));
        if let Some(state) = states.get(point) {
            out.plastic_strain += weight / volume * state.strain;
            out.plastic_work += weight * state.work;
        }
    }
    out
}
