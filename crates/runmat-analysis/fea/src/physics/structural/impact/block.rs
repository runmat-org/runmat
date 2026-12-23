//! Elements grouped in fixed blocks, the unit of parallel work.
//!
//! A block owns everything its elements write (forces, plastic state, volume history), so
//! blocks run on any thread without locks. The block size does not depend on the thread
//! count, which keeps every sum identical for any number of threads.
use super::element::{linear, quadratic, ElementCondition, ElementHistory, ElementRecovery};
use super::material::{ImpactMaterial, PlasticState};
use super::model::ImpactElements;

/// Elements per block.
pub(super) const BLOCK_ELEMENTS: usize = 64;
/// Bits of a slot address that select the entry inside a block.
const SLOT_BITS: u32 = 11;

/// Growth of the squared inverse stretch after which an element's frequency is evaluated
/// again. The frequency can rise by the square root of this, inside the 0.9 step factor.
const STRETCH_TRIGGER: f64 = 1.08;

/// Fraction of the theoretical stability limit used for the step.
pub(super) const STEP_FACTOR: f64 = 0.9;

enum References {
    Linear(Vec<linear::Reference>),
    Quadratic(Vec<quadratic::Reference>),
}

/// Address of an element-node force entry.
pub(super) fn slot(element: usize, stride: usize, node: usize) -> u32 {
    let block = (element / BLOCK_ELEMENTS) as u32;
    (block << SLOT_BITS) | ((element % BLOCK_ELEMENTS) * stride + node) as u32
}

#[inline(always)]
pub(super) fn slot_force(blocks: &[ElementBlock], slot: u32) -> [f64; 3] {
    blocks[(slot >> SLOT_BITS) as usize].forces[(slot & ((1 << SLOT_BITS) - 1)) as usize]
}

/// What a force pass returns for one block.
#[derive(Debug, Clone, Copy)]
pub(super) struct BlockOutcome {
    pub viscous_work: f64,
    pub stable_step: f64,
    /// First inverted element, as an internal index.
    pub inverted: Option<usize>,
}

pub(super) struct ElementBlock {
    first: usize,
    stride: usize,
    nodes: Vec<u32>,
    material: Vec<u32>,
    pub body: Vec<u32>,
    pub mass: Vec<f64>,
    references: References,
    states: Vec<PlasticState>,
    /// Start of each element's states, or `u32::MAX` for an elastic element.
    state_start: Vec<u32>,
    history: Vec<ElementHistory>,
    pub forces: Vec<[f64; 3]>,
}

#[inline(always)]
fn read<const N: usize>(values: &[[f64; 3]], nodes: &[u32]) -> [[f64; 3]; N] {
    std::array::from_fn(|i| values[nodes[i] as usize])
}

/// Largest stable step of an oscillator with circular frequency `frequency` and damping ratio
/// `damping`, times the step factor.
#[inline(always)]
fn stable_step(frequency: f64, damping: f64) -> f64 {
    STEP_FACTOR * 2.0 / frequency * ((1.0 + damping * damping).sqrt() - damping)
}

impl ElementBlock {
    /// Fails with the first element that has no positive volume.
    pub fn new(
        first: usize,
        elements: &ImpactElements,
        range: std::ops::Range<usize>,
        element_material: &[u32],
        element_body: &[u32],
        materials: &[ImpactMaterial],
        coordinates: &[[f64; 3]],
    ) -> Result<Self, usize> {
        let mut nodes = Vec::new();
        let mut mass = Vec::with_capacity(range.len());
        let density = |element: usize| materials[element_material[element] as usize].density;
        let (stride, points, references) = match elements {
            ImpactElements::Linear(list) => {
                let mut out = Vec::with_capacity(range.len());
                for element in range.clone() {
                    let reference = linear::Reference::new(&read(coordinates, &list[element]))
                        .ok_or(element)?;
                    mass.push(density(element) * reference.volume);
                    nodes.extend_from_slice(&list[element]);
                    out.push(reference);
                }
                (linear::NODES, 1, References::Linear(out))
            }
            ImpactElements::Quadratic(list) => {
                let mut out = Vec::with_capacity(range.len());
                for element in range.clone() {
                    let reference = quadratic::Reference::new(&read(coordinates, &list[element]))
                        .ok_or(element)?;
                    mass.push(density(element) * reference.volume());
                    nodes.extend_from_slice(&list[element]);
                    out.push(reference);
                }
                (
                    quadratic::NODES,
                    quadratic::POINTS,
                    References::Quadratic(out),
                )
            }
        };
        let mut states = Vec::new();
        let state_start = range
            .clone()
            .map(|element| {
                if materials[element_material[element] as usize].flow.is_none() {
                    return u32::MAX;
                }
                let start = states.len() as u32;
                states.extend(
                    [PlasticState::default(); quadratic::POINTS]
                        .iter()
                        .take(points),
                );
                start
            })
            .collect();
        let count = range.len();
        let mut block = Self {
            first,
            stride,
            forces: vec![[0.0; 3]; nodes.len()],
            nodes,
            material: element_material[range.clone()].to_vec(),
            body: element_body[range].to_vec(),
            mass,
            references,
            states,
            state_start,
            history: vec![
                ElementHistory {
                    volume_ratio: 1.0,
                    frequency: 0.0,
                    stretch: 1.0,
                    point_share: 1.0,
                };
                count
            ],
        };
        block.evaluate_frequencies(coordinates, materials);
        Ok(block)
    }

    pub fn len(&self) -> usize {
        self.mass.len()
    }

    fn frequency(&self, local: usize, x: &[[f64; 3]], materials: &[ImpactMaterial]) -> f64 {
        let nodes = &self.nodes[local * self.stride..][..self.stride];
        let material = &materials[self.material[local] as usize];
        match self.references {
            References::Linear(_) => linear::frequency(&read(x, nodes), self.mass[local], material),
            References::Quadratic(_) => {
                quadratic::frequency(&read(x, nodes), self.mass[local], material)
            }
        }
    }

    pub fn evaluate_frequencies(&mut self, x: &[[f64; 3]], materials: &[ImpactMaterial]) {
        for local in 0..self.len() {
            self.history[local].frequency = self.frequency(local, x, materials);
        }
    }

    /// Undamped-limit step of each element with its linear viscosity and stiffness damping.
    pub fn element_step(&self, local: usize, materials: &[ImpactMaterial]) -> f64 {
        let frequency = self.history[local].frequency;
        let damping = materials[self.material[local] as usize].stiffness_damping;
        stable_step(
            frequency,
            super::element::LINEAR_VISCOSITY + 0.5 * damping * frequency,
        )
    }

    /// Multiplies an element's mass and lowers its frequency to match.
    pub fn scale_mass(&mut self, local: usize, factor: f64) {
        self.mass[local] *= factor;
        self.history[local].frequency /= factor.sqrt();
    }

    /// Nodal share of an element's mass.
    #[inline(always)]
    pub fn nodal_mass(&self, local: usize, node: usize) -> f64 {
        self.mass[local]
            * match self.references {
                References::Linear(_) => 0.25,
                References::Quadratic(_) if node < 4 => quadratic::CORNER_MASS,
                References::Quadratic(_) => quadratic::MIDSIDE_MASS,
            }
    }

    pub fn element_nodes(&self, local: usize) -> &[u32] {
        &self.nodes[local * self.stride..][..self.stride]
    }

    /// Reference and current volume of a linear element.
    pub fn linear_volume(&self, local: usize, x: &[[f64; 3]]) -> (f64, f64) {
        match &self.references {
            References::Linear(references) => (
                references[local].volume,
                linear::current_volume(&read(x, self.element_nodes(local))),
            ),
            References::Quadratic(_) => (0.0, 0.0),
        }
    }

    /// Evaluates internal forces. `pressure` gives a linear element its mean nodal pressure.
    pub fn internal_forces(
        &mut self,
        x: &[[f64; 3]],
        v: &[[f64; 3]],
        materials: &[ImpactMaterial],
        pressure: impl Fn(usize) -> f64,
        dt: f64,
    ) -> BlockOutcome {
        let mut out = BlockOutcome {
            viscous_work: 0.0,
            stable_step: f64::INFINITY,
            inverted: None,
        };
        for local in 0..self.len() {
            let entries = local * self.stride..(local + 1) * self.stride;
            let nodes = &self.nodes[entries.clone()];
            let material = &materials[self.material[local] as usize];
            let start = self.state_start[local];
            let history = &mut self.history[local];
            let forces = &mut self.forces[entries];
            let outcome = match &self.references {
                References::Linear(references) => linear::internal_force(
                    &read(x, nodes),
                    || read(v, nodes),
                    &references[local],
                    ElementCondition {
                        material,
                        plastic: (start != u32::MAX).then(|| &mut self.states[start as usize]),
                        history,
                    },
                    pressure(self.first + local),
                    dt,
                    forces.try_into().expect("four force entries"),
                ),
                References::Quadratic(references) => {
                    let states = if start == u32::MAX {
                        &mut [][..]
                    } else {
                        &mut self.states[start as usize..][..quadratic::POINTS]
                    };
                    quadratic::internal_force(
                        &read(x, nodes),
                        || read(v, nodes),
                        &references[local],
                        ElementCondition {
                            material,
                            plastic: states,
                            history,
                        },
                        dt,
                        forces.try_into().expect("ten force entries"),
                    )
                }
            };
            if outcome.least_volume_ratio.is_nan() || outcome.least_volume_ratio <= 0.0 {
                out.inverted.get_or_insert(self.first + local);
                continue;
            }
            if outcome.stretch > STRETCH_TRIGGER * self.history[local].stretch {
                self.follow_stretch(local, x, materials);
            }
            out.viscous_work += outcome.viscous_work;
            out.stable_step = out.stable_step.min(stable_step(
                self.history[local].frequency,
                outcome.damping_ratio,
            ));
        }
        out
    }

    /// Re-evaluates an element's frequency when its true stretch has grown past the trigger.
    #[cold]
    fn follow_stretch(&mut self, local: usize, x: &[[f64; 3]], materials: &[ImpactMaterial]) {
        let nodes = self.element_nodes(local);
        let stretch = match &self.references {
            References::Linear(references) => {
                linear::squared_inverse_stretch(&read(x, nodes), &references[local])
            }
            References::Quadratic(references) => {
                quadratic::squared_inverse_stretch(&read(x, nodes), &references[local])
            }
        };
        if stretch > STRETCH_TRIGGER * self.history[local].stretch {
            let frequency = self.frequency(local, x, materials);
            self.history[local].stretch = stretch;
            self.history[local].frequency = frequency;
        }
    }

    pub fn recover(
        &self,
        local: usize,
        x: &[[f64; 3]],
        materials: &[ImpactMaterial],
        pressure: f64,
    ) -> ElementRecovery {
        let nodes = self.element_nodes(local);
        let material = &materials[self.material[local] as usize];
        let start = self.state_start[local];
        match &self.references {
            References::Linear(references) => linear::recover(
                &read(x, nodes),
                &references[local],
                material,
                self.states.get(start as usize),
                pressure,
            ),
            References::Quadratic(references) => quadratic::recover(
                &read(x, nodes),
                &references[local],
                material,
                self.states
                    .get(start as usize..)
                    .map_or(&[][..], |states| &states[..quadratic::POINTS]),
            ),
        }
    }
}
