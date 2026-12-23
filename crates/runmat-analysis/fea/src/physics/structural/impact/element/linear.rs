//! Four-node tetrahedron with nodally averaged volume change (Bonet and Burton 1998).
//!
//! The volumetric energy is `sum_a V_a U(J_a)` over nodal volumes, so its exact derivative puts
//! the mean of the four nodal pressures in each element. That removes volumetric locking. The
//! element still has constant strain and stays too stiff in bending.
use super::super::material::{
    elastic_deviator, isochoric_energy, plastic_deviator, ImpactMaterial, PlasticState,
};
use super::super::tensor::{
    full, invert, largest_eigenvalue, largest_eigenvalue_bound, multiply, multiply_transposed,
    outer_gram, push_forward, Mat3, Sym3,
};
use super::quadratic::damping_stress;
use super::{bulk_viscosity, green_lagrange, ElementCondition, ElementOutcome, ElementRecovery};

pub(in super::super) const NODES: usize = 4;

#[derive(Debug, Clone, Copy)]
pub(in super::super) struct Reference {
    inverse: Mat3,
    pub volume: f64,
}

/// Edge vectors from node 0 as columns: the gradient map of a linear field.
#[inline(always)]
fn map(values: &[[f64; 3]; NODES]) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| values[j + 1][i] - values[0][i]))
}

impl Reference {
    pub fn new(coordinates: &[[f64; 3]; NODES]) -> Option<Self> {
        let (inverse, determinant) = invert(&map(coordinates));
        (determinant.is_finite() && determinant > 0.0).then_some(Self {
            inverse,
            volume: determinant / 6.0,
        })
    }
}

pub(in super::super) fn nodal_masses(mass: f64) -> [f64; NODES] {
    [0.25 * mass; NODES]
}

pub(in super::super) fn current_volume(coordinates: &[[f64; 3]; NODES]) -> f64 {
    invert(&map(coordinates)).1 / 6.0
}

pub(in super::super) fn frequency(
    coordinates: &[[f64; 3]; NODES],
    mass: f64,
    material: &ImpactMaterial,
) -> f64 {
    let (inverse, determinant) = invert(&map(coordinates));
    let first: [f64; 3] = std::array::from_fn(|j| -(0..3).map(|i| inverse[i][j]).sum::<f64>());
    super::largest_frequency(
        &[[first, inverse[0], inverse[1], inverse[2]]],
        &[determinant / 6.0],
        &nodal_masses(mass),
        material.bulk - 2.0 / 3.0 * material.shear,
        material.shear,
    )
}

/// Resisting force of one element. `pressure` is the mean Cauchy stress from the nodal volumes.
#[inline]
pub(in super::super) fn internal_force(
    coordinates: &[[f64; 3]; NODES],
    velocities: impl FnOnce() -> [[f64; 3]; NODES],
    reference: &Reference,
    condition: ElementCondition<Option<&mut PlasticState>>,
    pressure: f64,
    dt: f64,
    force: &mut [[f64; 3]; NODES],
) -> ElementOutcome {
    let ElementCondition {
        material,
        plastic: state,
        history,
    } = condition;
    *force = [[0.0; 3]; NODES];
    let f = multiply(&map(coordinates), &reference.inverse);
    let (inverse, ratio) = invert(&f);
    let mut outcome = ElementOutcome {
        viscous_work: 0.0,
        damping_ratio: 0.0,
        stretch: 0.0,
        least_volume_ratio: ratio,
    };
    if ratio.is_nan() || ratio <= 0.0 {
        return outcome;
    }
    let (viscous, damping) = bulk_viscosity(material, history, ratio, dt);
    outcome.damping_ratio = damping;
    outcome.viscous_work = viscous * reference.volume * (ratio - history.volume_ratio);
    history.volume_ratio = ratio;
    let mut stress: Sym3 = match (&material.flow, state) {
        (Some(flow), Some(state)) => {
            plastic_deviator(material.shear, flow, state, &f, &inverse, ratio, dt)
        }
        _ => {
            let root = ratio.cbrt();
            elastic_deviator(material.shear, (root * root).recip(), &outer_gram(&f))
        }
    };
    for value in &mut stress[..3] {
        *value += ratio * (pressure + viscous);
    }
    if material.stiffness_damping > 0.0 && dt > 0.0 {
        outcome.damping_ratio += 0.5 * material.stiffness_damping * history.frequency;
        let gradient = multiply(&map(&velocities()), &reference.inverse);
        let (extra, power) = damping_stress(&gradient, &inverse, material, ratio);
        for (value, extra) in stress.iter_mut().zip(extra) {
            *value += extra;
        }
        outcome.viscous_work += reference.volume * power * dt;
    }
    outcome.stretch = largest_eigenvalue_bound(&outer_gram(&inverse));
    let pull = multiply(&reference.inverse, &inverse);
    let traction = multiply_transposed(&full(&stress), &pull);
    for (i, row) in traction.iter().enumerate() {
        for (j, entry) in row.iter().enumerate() {
            let value = reference.volume * entry;
            force[j + 1][i] = value;
            force[0][i] -= value;
        }
    }
    outcome
}

pub(in super::super) fn squared_inverse_stretch(
    coordinates: &[[f64; 3]; NODES],
    reference: &Reference,
) -> f64 {
    let f = multiply(&map(coordinates), &reference.inverse);
    largest_eigenvalue(&outer_gram(&invert(&f).0))
}

/// Element results on the current shape. The volumetric energy belongs to the nodes and is
/// not included.
pub(in super::super) fn recover(
    coordinates: &[[f64; 3]; NODES],
    reference: &Reference,
    material: &ImpactMaterial,
    state: Option<&PlasticState>,
    pressure: f64,
) -> ElementRecovery {
    let f = multiply(&map(coordinates), &reference.inverse);
    let ratio = invert(&f).1;
    let root = ratio.cbrt();
    let mut b = match state {
        Some(state) => push_forward(&f, &state.inverse_metric),
        None => outer_gram(&f),
    };
    for value in &mut b {
        *value /= root * root;
    }
    let mut stress = elastic_deviator(material.shear, 1.0, &b);
    for value in &mut stress {
        *value /= ratio;
    }
    for value in &mut stress[..3] {
        *value += pressure;
    }
    ElementRecovery {
        stress,
        strain: green_lagrange(&f),
        plastic_strain: state.map_or(0.0, |state| state.strain),
        elastic_energy: reference.volume * isochoric_energy(material.shear, &b),
        plastic_work: reference.volume * state.map_or(0.0, |state| state.work),
    }
}
